"""Comps baseline: median $/sqft of the last 12 months of sales in the same
neighborhood + asset class (min 5), else same asset class across Manhattan."""
import json

import numpy as np
import pandas as pd

MIN_COMPS = 5
WINDOW = pd.Timedelta(days=365)


def _trailing_median(dates: np.ndarray, ppsf: np.ndarray, t):
    m = (dates < t) & (dates >= t - WINDOW)
    return (float(np.median(ppsf[m])), int(m.sum())) if m.sum() >= MIN_COMPS else (np.nan, int(m.sum()))


def comps_predict(df: pd.DataFrame, test_from: str) -> pd.DataFrame:
    v = df[df["valuation_ok"]].sort_values("sale_date")
    test = v[v["sale_date"] >= pd.Timestamp(test_from)].copy()
    test["comp_ppsf"], test["n_comps"], test["comp_level"] = np.nan, 0, ""

    by_class = {k: (g["sale_date"].values, g["ppsf"].values) for k, g in v.groupby("asset_class")}
    by_nbhd = {k: (g["sale_date"].values, g["ppsf"].values) for k, g in v.groupby(["neighborhood", "asset_class"])}

    for i, r in test.iterrows():
        t = np.datetime64(r["sale_date"])
        d, p = by_nbhd[(r["neighborhood"], r["asset_class"])]
        med, n = _trailing_median(d, p, t)
        level = "neighborhood"
        if np.isnan(med):
            d, p = by_class[r["asset_class"]]
            med, n = _trailing_median(d, p, t)
            level = "manhattan_class"
        if not np.isnan(med):
            test.at[i, "comp_ppsf"], test.at[i, "n_comps"], test.at[i, "comp_level"] = med, n, level

    test["pred_price"] = test["comp_ppsf"] * test["gross_square_feet"]
    test["ape"] = (test["pred_price"] - test["sale_price"]).abs() / test["sale_price"]
    test["premium"] = test["ppsf"] / test["comp_ppsf"] - 1  # >0 = sold above its comps
    return test


def naive_floor(df: pd.DataFrame, test_from: str) -> pd.Series:
    """All-history median $/sqft per asset class, no time or location."""
    v = df[df["valuation_ok"]]
    train, test = v[v["sale_date"] < test_from], v[v["sale_date"] >= test_from]
    med = train.groupby("asset_class")["ppsf"].median()
    pred = test["asset_class"].map(med) * test["gross_square_feet"]
    return (pred - test["sale_price"]).abs() / test["sale_price"]


def metrics(ape: pd.Series, n_total: int) -> dict:
    a = ape.dropna()
    return {"coverage": round(len(a) / n_total, 3) if n_total else 0, "n_scored": int(len(a)),
            "median_ape": round(float(a.median()), 4) if len(a) else None,
            "within_10pct": round(float((a <= 0.10).mean()), 3) if len(a) else None,
            "within_20pct": round(float((a <= 0.20).mean()), 3) if len(a) else None}


def build_signal(pred: pd.DataFrame, as_of: str, min_sales: int = 5) -> list[dict]:
    """Neighborhood x asset class premium vs trailing comps, shrunk toward zero by how noisy it is
    (empirical Bayes). score > 0: trades clearing below comps, < 0: above."""
    p = pred.dropna(subset=["premium"]).copy()
    p["log_prem"] = np.log1p(p["premium"])
    g = p.groupby(["neighborhood", "asset_class"])["log_prem"].agg(["mean", "var", "size"])
    g = g[g["size"] >= min_sales]
    if g.empty:
        return []
    within = float((g["var"].fillna(0) * (g["size"] - 1)).sum() / (g["size"] - 1).sum())  # pooled sale-level noise
    se2 = within / g["size"]                                  # noise in each group's mean
    tau2 = max(float(g["mean"].var() - se2.mean()), 1e-4)   # real spread between groups
    g["weight"] = tau2 / (tau2 + se2)
    g["shrunk"] = g["weight"] * g["mean"]

    out = []
    for (nb, ac), r in g.iterrows():
        sub = p[(p["neighborhood"] == nb) & (p["asset_class"] == ac)]
        prem = float(np.expm1(r["shrunk"]))
        out.append({
            "submarket": nb, "asset_class": ac,
            "score": round(float(np.clip(-prem / 0.25, -1, 1)), 3),
            "confidence": round(float(r["weight"]), 2),
            "drivers": {"n_sales": int(r["size"]), "raw_premium_vs_comps": round(float(np.expm1(r["mean"])), 4),
                        "shrunk_premium": round(prem, 4),
                        "median_ppsf": round(float(sub["ppsf"].median()), 0),
                        "median_comp_ppsf": round(float(sub["comp_ppsf"].median()), 0)},
            "as_of": as_of, "model": "comps_v1",
        })
    return sorted(out, key=lambda s: -abs(s["score"]) * s["confidence"])


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
