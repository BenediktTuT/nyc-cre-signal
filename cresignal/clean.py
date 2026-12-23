"""Typing, normalization and data quality checks for DOF sales and PLUTO."""
import pandas as pd

SALES_NUM = ["sale_price", "gross_square_feet", "land_square_feet", "residential_units",
             "commercial_units", "total_units", "year_built", "latitude", "longitude"]
PLUTO_NUM = ["lotarea", "bldgarea", "comarea", "officearea", "retailarea", "resarea", "unitsres",
             "unitstotal", "numfloors", "yearbuilt", "yearalter1", "latitude", "longitude", "assesstot"]

BORO_CODE = {"MN": "1", "BX": "2", "BK": "3", "QN": "4", "SI": "5"}

# checked in order, so "CONDO OFFICE BUILDINGS" lands in office
ASSET_CLASSES = [("OFFICE", "office"), ("LOFT", "office"), ("STORE", "retail"), ("HOTEL", "hotel"),
                 ("WAREHOUSE", "industrial"), ("FACTOR", "industrial"), ("GARAGE", "industrial"),
                 ("RENTALS", "multifamily"), ("FAMILY", "small_residential"),
                 ("CONDO", "condo_coop"), ("COOP", "condo_coop")]

NOMINAL_PRICE = 10_000  # below this it's a deed transfer, not a market sale
MIN_PPSF = 100  # no Manhattan building trades this low at market; these are partial interests or bad sqft


def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype("string").str.replace(",", "", regex=False).str.strip(), errors="coerce")


def norm_bbl(s: pd.Series) -> pd.Series:
    # PLUTO ships bbl as '1001727504.00000000'
    out = s.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    return out.where(out.str.fullmatch(r"[1-5]\d{9}", na=False))


def asset_class(category: str) -> str:
    c = str(category).upper()
    for key, label in ASSET_CLASSES:
        if key in c:
            return label
    return "other"


def clean_sales(raw: pd.DataFrame, fit_before: str | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """fit_before: only sales before this date set the outlier cutoffs (keeps the test period unseen)."""
    log = []

    def note(check, mask, action):
        log.append({"check": check, "rows": int(mask.sum()), "action": action})

    df = raw.copy()
    log.append({"check": "raw rows", "rows": len(df), "action": ""})

    dup = df.duplicated()
    note("exact duplicates", dup, "dropped")
    df = df[~dup].copy()

    for c in SALES_NUM:
        if c in df:
            df[c] = to_num(df[c])
    df["sale_date"] = pd.to_datetime(df["sale_date"], errors="coerce")
    bad_date = df["sale_date"].isna()
    note("bad sale_date", bad_date, "dropped")
    df = df[~bad_date].copy()

    df["bbl"] = norm_bbl(df["bbl"]) if "bbl" in df else pd.NA
    rebuilt = (df["borough"].astype("string") + df["block"].astype("string").str.zfill(5)
               + df["lot"].astype("string").str.zfill(4))
    note("missing/malformed bbl", df["bbl"].isna(), "rebuilt from borough+block+lot")
    df["bbl"] = df["bbl"].fillna(rebuilt)

    df["asset_class"] = df["building_class_category"].map(asset_class)
    df["neighborhood"] = df["neighborhood"].astype("string").str.strip().str.upper()

    nominal = df["sale_price"].fillna(0) <= NOMINAL_PRICE
    note(f"price <= ${NOMINAL_PRICE:,}", nominal, "excluded")
    df["flag_nominal"] = nominal

    # condo/coop units mostly have no sqft
    no_sqft = df["gross_square_feet"].fillna(0) <= 0
    note("no gross sqft", no_sqft, "no $/sqft")
    df["flag_no_sqft"] = no_sqft

    # same date + same price on several lots = one portfolio price booked per building
    key = df["sale_date"].astype("string") + "|" + df["sale_price"].astype("string")
    portfolio = (df.groupby(key)["bbl"].transform("nunique") > 1) & ~nominal
    note("portfolio sale", portfolio, "excluded")
    df["flag_portfolio"] = portfolio

    df["ppsf"] = (df["sale_price"] / df["gross_square_feet"]).where(~no_sqft & ~nominal)

    # a unit isn't a building. nearly all with sqft are from 2018, other years leave it blank
    unit = (to_num(df["lot"]) >= 1001) | df["building_class_category"].str.contains("CONDO", case=False, na=False)
    note("condo unit with sqft", unit & df["ppsf"].notna() & ~portfolio, "excluded")
    df["flag_condo_unit"] = unit

    too_cheap = df["ppsf"] < MIN_PPSF
    note(f"under ${MIN_PPSF}/sqft", too_cheap & ~portfolio & ~unit, "excluded")
    df["flag_too_cheap"] = too_cheap

    valid = df["ppsf"].notna() & ~portfolio & ~unit & ~too_cheap
    ref = valid if fit_before is None else valid & (df["sale_date"] < pd.Timestamp(fit_before))
    q = df[ref].groupby("asset_class")["ppsf"].quantile([0.01, 0.99]).unstack()
    lo = df["asset_class"].map(q[0.01]) if len(q) else pd.Series(float("nan"), index=df.index)
    hi = df["asset_class"].map(q[0.99]) if len(q) else pd.Series(float("nan"), index=df.index)
    outlier = valid & ((df["ppsf"] < lo) | (df["ppsf"] > hi))
    note("$/sqft outside p1-p99 of asset class", outlier, "excluded")
    df["flag_outlier"] = outlier

    df["valuation_ok"] = valid & ~outlier
    log.append({"check": "usable for $/sqft", "rows": int(df["valuation_ok"].sum()),
                "action": f"{df['valuation_ok'].mean():.1%} of rows"})
    return df, log


def clean_pluto(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    df = raw.copy()
    log = [{"check": "PLUTO lots", "rows": len(df), "action": ""}]
    for c in PLUTO_NUM:
        if c in df:
            df[c] = to_num(df[c])
    df["bbl"] = norm_bbl(df["bbl"])
    df["borough"] = df["borough"].map(BORO_CODE).fillna(df["borough"])
    bad = df["bbl"].isna()
    log.append({"check": "PLUTO bad bbl", "rows": int(bad.sum()), "action": "dropped"})
    return df[~bad].drop_duplicates("bbl"), log


def join_pluto(sales: pd.DataFrame, pluto: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    # condo unit lots (>= 1001) aren't in PLUTO, only the billing lot is
    cols = ["bbl", "bldgclass", "landuse", "lotarea", "bldgarea", "officearea", "retailarea", "resarea",
            "numfloors", "yearalter1", "assesstot", "cd"]
    out = sales.merge(pluto[[c for c in cols if c in pluto]], on="bbl", how="left", indicator=True)
    miss = out["_merge"] == "left_only"
    condo_unit = miss & (to_num(out["lot"]) >= 1001)
    ok = out["valuation_ok"]
    log = [
        {"check": "not in PLUTO", "rows": int(miss.sum()), "action": "kept"},
        {"check": "  condo unit lots", "rows": int(condo_unit.sum()), "action": ""},
        {"check": "usable rows matched to PLUTO", "rows": int((~miss & ok).sum()),
         "action": f"{(~miss[ok]).mean():.1%}" if ok.any() else ""},
    ]
    return out.drop(columns="_merge"), log
