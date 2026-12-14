"""Model features. Everything here is known at or before the sale date, except the PLUTO
snapshot columns (current year), which are flagged in SNAPSHOT."""
import numpy as np
import pandas as pd

WINDOW = np.timedelta64(365, "D")
MIN_COMPS = 5

CATEGORICAL = ["neighborhood", "asset_class", "building_class_at_time_of", "tax_class_at_time_of_sale", "zip_code"]
NUMERIC = ["log_sqft", "log_land_sqft", "log_lotarea", "numfloors", "residential_units", "commercial_units",
           "age", "years_since_alter", "office_share", "retail_share", "res_share", "latitude", "longitude",
           "t", "log_comps_ppsf", "n_comps"]
ASSESSMENT = ["log_assess_psf"]
SNAPSHOT = ["log_lotarea", "numfloors", "years_since_alter", "office_share", "retail_share", "res_share",
            "log_assess_psf"]

# feature groups for grouped Shapley
GROUPS = {
    "location": ["neighborhood", "zip_code", "latitude", "longitude"],
    "size": ["log_sqft", "log_land_sqft", "log_lotarea", "numfloors", "residential_units", "commercial_units"],
    "use": ["asset_class", "building_class_at_time_of", "tax_class_at_time_of_sale",
            "office_share", "retail_share", "res_share"],
    "age": ["age", "years_since_alter"],
    "recent comps": ["log_comps_ppsf", "n_comps"],
    "time": ["t"],
    "assessment": ["log_assess_psf"],
}


def trailing_comps(df: pd.DataFrame) -> pd.DataFrame:
    """Median $/sqft of valid sales in the same neighborhood + asset class over the prior 365 days.
    Only strictly earlier sales count."""
    med = pd.Series(np.nan, index=df.index)
    cnt = pd.Series(0, index=df.index)
    ok = df[df["valuation_ok"]]
    for _, g in df.groupby(["neighborhood", "asset_class"]):
        ref = ok.loc[ok.index.intersection(g.index)]
        if ref.empty:
            continue
        rd, rp = ref["sale_date"].to_numpy(), ref["ppsf"].to_numpy()
        for i, t in zip(g.index, g["sale_date"].to_numpy()):
            m = (rd < t) & (rd >= t - WINDOW)
            k = int(m.sum())
            cnt[i] = k
            if k >= MIN_COMPS:
                med[i] = float(np.median(rp[m]))
    return pd.DataFrame({"comps_ppsf": med, "n_comps": cnt})


def build(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame(index=df.index)
    for c in CATEGORICAL:
        x[c] = df[c].astype("string")
    sqft = df["gross_square_feet"]
    x["log_sqft"] = np.log(sqft.where(sqft > 0))
    x["log_land_sqft"] = np.log(df["land_square_feet"].where(df["land_square_feet"] > 0))
    x["log_lotarea"] = np.log(df["lotarea"].where(df["lotarea"] > 0))
    x["numfloors"] = df["numfloors"]
    x["residential_units"] = df["residential_units"]
    x["commercial_units"] = df["commercial_units"]
    year = df["sale_date"].dt.year
    built = df["year_built"].where(df["year_built"] > 1800)
    x["age"] = year - built
    alt = df["yearalter1"].where(df["yearalter1"] > 1800)
    x["years_since_alter"] = (year - alt).where(alt <= year)  # alterations after the sale are unknown at sale time
    area = df["bldgarea"].where(df["bldgarea"] > 0)
    for c, name in [("officearea", "office_share"), ("retailarea", "retail_share"), ("resarea", "res_share")]:
        x[name] = (df[c] / area).clip(0, 1)
    x["latitude"] = df["latitude"]
    x["longitude"] = df["longitude"]
    x["t"] = (df["sale_date"] - pd.Timestamp("2016-01-01")).dt.days / 365.25
    comps = trailing_comps(df)
    x["log_comps_ppsf"] = np.log(comps["comps_ppsf"])
    x["n_comps"] = comps["n_comps"]
    x["log_assess_psf"] = np.log((df["assesstot"] / area).where(df["assesstot"] > 0))
    return x
