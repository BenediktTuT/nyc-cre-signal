"""Valuation accuracy: absolute % error plus IAAO-style ratio statistics.

ratio = predicted price / sale price
COD   = average absolute deviation from the median ratio, as % of the median
PRD   = mean ratio / price-weighted mean ratio (1.00 = no bias by price level)
PRB   = % change in ratio when value doubles (0 = no bias by price level)
"""
import numpy as np
import pandas as pd


def ratio_stats(pred: pd.Series, actual: pd.Series) -> dict:
    m = pred.notna() & actual.notna() & (actual > 0) & (pred > 0)
    p, a = pred[m].to_numpy(float), actual[m].to_numpy(float)
    n = len(a)
    if n < 2:
        return {"n": n}
    r = p / a
    med = float(np.median(r))
    ape = np.abs(p - a) / a
    # PRB: regress (r - med) / med on log2 of a value proxy that mixes predicted and actual
    proxy = 0.5 * (p / med + a)
    prb = float(np.polyfit(np.log2(proxy), (r - med) / med, 1)[0])
    return {
        "n": n,
        "median_ape": round(float(np.median(ape)), 4),
        "ppe10": round(float((ape <= 0.10).mean()), 3),
        "ppe20": round(float((ape <= 0.20).mean()), 3),
        "median_ratio": round(med, 3),
        "cod": round(float(np.mean(np.abs(r - med)) / med * 100), 1),
        "prd": round(float(r.mean() / (p.sum() / a.sum())), 3),
        "prb": round(prb, 3),
    }


def by_group(df: pd.DataFrame, pred_col: str, actual_col: str, group_col: str, min_n: int = 10) -> dict:
    out = {"all": ratio_stats(df[pred_col], df[actual_col])}
    for g, sub in df.groupby(group_col):
        if len(sub) >= min_n:
            out[g] = ratio_stats(sub[pred_col], sub[actual_col])
    return out
