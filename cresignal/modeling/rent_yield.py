"""Gross rent yield of Manhattan rental buildings against the 10-year Treasury.

Asking rents (StreetEasy) over sale prices per apartment (DOF). Asking rents cover listed apartments
only. Rent-stabilized tenants pay less, so this is the upper end of what a buyer collects, before
any costs.
"""
import numpy as np
import pandas as pd

from cresignal.config import INTERIM, PROCESSED, RAW, REPORTS, TEST_FROM
from cresignal.modeling import baseline

# DOF name -> StreetEasy name, only where the areas line up
AREAS = {
    "ALPHABET CITY": "East Village", "CHELSEA": "Chelsea", "CHINATOWN": "Chinatown", "CIVIC CENTER": "Civic Center",
    "CLINTON": "Midtown West", "EAST VILLAGE": "East Village", "FASHION": "Midtown South",
    "FINANCIAL": "Financial District", "FLATIRON": "Flatiron", "GRAMERCY": "Gramercy Park",
    "GREENWICH VILLAGE-CENTRAL": "Greenwich Village", "GREENWICH VILLAGE-WEST": "West Village",
    "HARLEM-CENTRAL": "Central Harlem", "HARLEM-EAST": "East Harlem", "HARLEM-UPPER": "Hamilton Heights",
    "HARLEM-WEST": "West Harlem", "INWOOD": "Inwood", "LITTLE ITALY": "Little Italy",
    "LOWER EAST SIDE": "Lower East Side", "MANHATTAN VALLEY": "Upper West Side", "MIDTOWN CBD": "Midtown",
    "MIDTOWN EAST": "Midtown East", "MIDTOWN WEST": "Midtown West", "MORNINGSIDE HEIGHTS": "Morningside Heights",
    "SOHO": "Soho", "TRIBECA": "Tribeca", "UPPER EAST SIDE (59-79)": "Upper East Side",
    "UPPER EAST SIDE (79-96)": "Upper East Side", "UPPER WEST SIDE (59-79)": "Upper West Side",
    "UPPER WEST SIDE (79-96)": "Upper West Side", "UPPER WEST SIDE (96-116)": "Upper West Side",
    "WASHINGTON HEIGHTS LOWER": "Washington Heights", "WASHINGTON HEIGHTS UPPER": "Washington Heights",
}
MIN_SALES = 5
MIN_UNITS = 4
YEARS = range(2016, 2025)
SPLITS = 50


def load_rents(path=RAW / "streeteasy_rent.csv") -> pd.DataFrame:
    """Months x areas, 3-month median because single months jump around."""
    r = pd.read_csv(path)
    r = r[r["Borough"] == "Manhattan"].set_index("areaName").drop(columns=["Borough", "areaType"]).T
    r.index = pd.PeriodIndex(r.index, freq="M")
    return r.astype(float).rolling(3, min_periods=2).median()


def treasury(month: str, path=RAW / "treasury_10y.csv") -> float:
    t = pd.read_csv(path, parse_dates=["observation_date"], na_values=".").set_index("observation_date")["DGS10"]
    return round(float(t.loc[month].mean()), 2)


def forecast_errors(rents: pd.DataFrame, start: str, end: str) -> dict:
    """Median error of a 12-month rent forecast, for every area and starting month in the window."""
    log = np.log(rents)
    past, future = log - log.shift(12), log.shift(-12) - log
    areas = [c for c in rents if c != "Manhattan"]
    city = pd.DataFrame({a: past["Manhattan"] for a in areas})
    rules = {"no change": past[areas] * 0, "last year again": past[areas], "Manhattan trend": city,
             "half of last year": past[areas] / 2}
    known = future[areas].notna() & past[areas].notna() & city.notna()   # same cases for every rule
    out = {}
    for name, guess in rules.items():
        miss = np.expm1(guess - future[areas]).where(known).loc[start:end].stack().dropna()
        out[name] = {"median_error": round(float(miss.abs().median()), 4),
                     "p10": round(float(miss.quantile(0.1)), 3), "p90": round(float(miss.quantile(0.9)), 3), "n": len(miss)}
    return out


def rentals(df: pd.DataFrame) -> pd.DataFrame:
    """Sales of buildings with only apartments. A shop on the ground floor would distort price per unit."""
    s = df[df["valuation_ok"] & (df["asset_class"] == "multifamily") & (df["residential_units"] >= MIN_UNITS)
           & (df["commercial_units"].fillna(0) == 0)].copy()
    s["area"] = s["neighborhood"].map(AREAS)
    s["per_unit"] = s["sale_price"] / s["residential_units"]
    return s.dropna(subset=["area"])


def yields(sales: pd.DataFrame, rents: pd.DataFrame, as_of: str, months: int = 24, rate: float = 0.0) -> list[dict]:
    end = pd.Timestamp(as_of)
    recent = sales[(sales["sale_date"] > end - pd.DateOffset(months=months)) & (sales["sale_date"] <= end)]
    rent = rents.loc[end.to_period("M")]
    out = []
    for area, g in recent.groupby("area"):
        if len(g) < MIN_SALES:
            continue
        y = 12 * rent[area] / g["per_unit"]
        out.append({"area": area, "n_sales": len(g),
                    "gross_yield": round(float(y.median()), 3),
                    "low": round(float(y.quantile(0.25)), 3), "high": round(float(y.quantile(0.75)), 3),
                    "spread": round(float(y.median()) - rate / 100, 3)})
    return sorted(out, key=lambda r: -r["gross_yield"])


def regulation_gap(sales: pd.DataFrame, rents: pd.DataFrame) -> dict:
    """Paper yield of buildings of the type that is usually rent-stabilized (6+ units, built before 1974)
    against 4-5 unit buildings, holding area, year and apartment size fixed."""
    s = sales[sales["year_built"] > 1800].copy()
    s["y"] = [12 * rents.loc[d.to_period("M"), a] / p for d, a, p in zip(s["sale_date"], s["area"], s["per_unit"])]
    s["old_large"] = ((s["residential_units"] >= 6) & (s["year_built"] < 1974)).astype(float)
    s = s[(s["old_large"] == 1) | (s["residential_units"] < 6)].dropna(subset=["y"])
    X = pd.concat([s["old_large"], np.log(s["gross_square_feet"] / s["residential_units"]), pd.get_dummies(s["area"], dtype=float),
                   pd.get_dummies(s["sale_date"].dt.year, dtype=float).iloc[:, 1:]], axis=1).to_numpy(float)
    t = np.log(s["y"]).to_numpy()
    six_to_ten = s["y"][s["residential_units"].between(6, 10)]
    fit = lambda i: np.expm1(np.linalg.lstsq(X[i], t[i], rcond=None)[0][0])
    rng = np.random.default_rng(0)
    draws = [fit(rng.integers(0, len(t), len(t))) for _ in range(500)]
    big = s["old_large"] == 1
    return {"n_old_large": int(big.sum()), "n_small": int((~big).sum()),
            "yield_old_large": round(float(s["y"][big].median()), 4), "yield_small": round(float(s["y"][~big].median()), 4),
            "yield_6_to_10": round(float(six_to_ten.median()), 4), "n_6_to_10": len(six_to_ten),
            "extra": round(float(fit(slice(None))), 3), "ci95": [round(float(v), 3) for v in np.percentile(draws, [2.5, 97.5])]}


def backtest(sales: pd.DataFrame, rents: pd.DataFrame, min_sales: int = 3) -> dict:
    """Do high-yield areas see prices rise faster next year? One half of a year's sales sets the yield,
    the other half is the starting price, see backtest.py."""
    year, frames = sales["sale_date"].dt.year, []
    for s in range(SPLITS):
        rng, rows = np.random.default_rng(s), []
        for y in YEARS:
            this, nxt = sales[year == y], sales[year == y + 1]
            pick = rng.random(len(this)) < 0.5
            a, b = (this[m].groupby("area")["per_unit"].agg(["median", "size"]) for m in (pick, ~pick))
            c = nxt.groupby("area")["per_unit"].agg(["median", "size"])
            ok = [k for k in a.index if k in b.index and k in c.index
                  and min(a["size"][k], b["size"][k], c["size"][k]) >= min_sales]
            rent = rents.loc[f"{y}-12"]
            for k in ok:
                rows.append((k, y, 12 * rent[k] / a["median"][k], np.log(c["median"][k] / b["median"][k]),
                             np.log(c["median"][k] / a["median"][k])))
        f = pd.DataFrame(rows, columns=["area", "year", "yield", "change", "naive"])
        # rank inside each year, so a good year for everything doesn't count as skill
        frames.append(f.assign(**{c: f.groupby("year")[c].rank(pct=True) for c in ("yield", "change", "naive")}))
    corr = lambda fs, col: float(np.mean([f["yield"].corr(f[col]) for f in fs]))
    rng, names = np.random.default_rng(0), sorted(set(sales["area"]))
    groups = [dict(list(f.groupby("area"))) for f in frames]
    draws = []
    for _ in range(300):
        take = rng.choice(names, len(names))
        draws.append(corr([pd.concat([g[k] for k in take if k in g]) for g in groups], "change"))
    return {"years": [min(YEARS), max(YEARS)], "areas_per_split": int(np.mean([len(f) for f in frames])),
            "rank_corr": round(corr(frames, "change"), 3), "ci95": [round(float(v), 3) for v in np.percentile(draws, [2.5, 97.5])],
            "rank_corr_naive": round(corr(frames, "naive"), 3)}


def main() -> None:
    df = pd.read_csv(INTERIM / "sales.csv", dtype={"bbl": str}, low_memory=False)
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    sales, rents = rentals(df), load_rents()
    as_of = str(df["sale_date"].max().date())
    rate = treasury(as_of[:7])
    out = {"as_of": as_of, "treasury_10y": rate, "sales_used": len(sales),
           "areas": yields(sales, rents, as_of, rate=rate),
           "rent_forecast": {"2012-2021": forecast_errors(rents, "2012-01", "2021-12"),
                             "2022-2025": forecast_errors(rents, "2022-01", "2025-11")},
           "regulation_gap": regulation_gap(sales, rents), "backtest": backtest(sales, rents)}
    baseline.write_json(out, REPORTS / "rent_yield.json")
    print(f"10-year Treasury {rate:.2f}% in {as_of[:7]}")
    for r in out["areas"]:
        print(f"  {r['area']:<20} {r['gross_yield']:.1%}  ({r['low']:.1%} to {r['high']:.1%})  spread {100 * r['spread']:+.1f} pts, {r['n_sales']} sales")
    for period, rules in out["rent_forecast"].items():
        print(f"12-month rent forecast, median error {period}: " + ", ".join(f"{k} {v['median_error']:.1%}" for k, v in rules.items()))
    g = out["regulation_gap"]
    print(f"paper yield {g['yield_old_large']:.1%} for 6+ units built before 1974, {g['yield_small']:.1%} for 4-5 units, "
          f"{g['extra']:+.0%} at the same area, year and size ({g['ci95'][0]:+.0%} to {g['ci95'][1]:+.0%})")
    b = out["backtest"]
    print(f"yield vs next-year price change: {b['rank_corr']:+.2f} ({b['ci95'][0]:+.2f} to {b['ci95'][1]:+.2f}), "
          f"{b['areas_per_split']} area-years per split, same sales on both sides {b['rank_corr_naive']:+.2f}")


if __name__ == "__main__":
    main()
