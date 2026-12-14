"""Grouped Shapley values: how much each feature group (location, size, ...) moves a sale's
predicted log $/sqft away from the average prediction.

Exact over groups (2^k coalitions), interventional: features outside the coalition are taken
from a background sample of training sales. With 6-7 groups this is cheap and easy to read.
"""
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd

def _value(model, x_rows: pd.DataFrame, background: pd.DataFrame, cols_in: list[str]) -> np.ndarray:
    """Mean prediction per row with cols_in from the row and everything else from the background."""
    n, b = len(x_rows), len(background)
    rep = pd.concat([background] * n, ignore_index=True)
    if cols_in:
        src = x_rows[cols_in].loc[x_rows.index.repeat(b)].reset_index(drop=True)
        rep[cols_in] = src.to_numpy()
    return model.predict(rep).reshape(n, b).mean(axis=1)


def grouped_shapley(model, x: pd.DataFrame, background: pd.DataFrame, groups: dict[str, list[str]],
                    batch: int = 64) -> pd.DataFrame:
    groups = {g: [c for c in cols if c in model.cols] for g, cols in groups.items()}
    groups = {g: cols for g, cols in groups.items() if cols}
    names = list(groups)
    k = len(names)
    out = []
    for start in range(0, len(x), batch):
        xb = x.iloc[start:start + batch]
        v = {}
        for size in range(k + 1):
            for s in combinations(range(k), size):
                cols = [c for i in s for c in groups[names[i]]]
                v[s] = _value(model, xb, background, cols)
        phi = np.zeros((len(xb), k))
        for i in range(k):
            others = [j for j in range(k) if j != i]
            for size in range(k):
                w = factorial(size) * factorial(k - size - 1) / factorial(k)
                for s in combinations(others, size):
                    with_i = tuple(sorted(s + (i,)))
                    phi[:, i] += w * (v[with_i] - v[s])
        out.append(pd.DataFrame(phi, columns=names, index=xb.index))
    return pd.concat(out)


def summary(phi: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute contribution per group, in log points and as an approximate % move."""
    m = phi.abs().mean().sort_values(ascending=False)
    return pd.DataFrame({"mean_abs_log": m.round(3), "approx_pct": ((np.exp(m) - 1) * 100).round(1)})


def plot(summ: pd.DataFrame, path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = summ.sort_values("approx_pct")
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.barh(s.index, s["approx_pct"], color="#3b6ea5")
    for y, v in enumerate(s["approx_pct"]):
        ax.text(v + 0.5, y, f"{v:.0f}%", va="center", fontsize=9)
    ax.set_xlabel("average move in predicted $/sqft (%)")
    ax.set_title(title, fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

