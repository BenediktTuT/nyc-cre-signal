"""Does a neighborhood trading below its comps this year catch up next year?

A year with unlucky low sales scores as "below comps" and also makes the next year look like a
rebound. To keep that out, each year's sales are split in two: one half sets the score, the other
half is the starting point for next year's price change and is kept out of the comps as well.
Averaged over many random splits.
"""
import numpy as np
import pandas as pd

from cresignal.config import INTERIM, REPORTS
from cresignal.modeling import baseline

GROUP = ["neighborhood", "asset_class"]
YEARS = range(2017, 2025)
MIN_SALES = 4   # per half and in the following year
SPLITS = 20


def one_split(sales: pd.DataFrame, years, rng) -> pd.DataFrame:
    """Score and next-year change per group and year: independent halves, plus the naive version."""
    rows = []
    year = sales["sale_date"].dt.year
    for y in years:
        this = sales[year == y]
        pick = rng.random(len(this)) < 0.5
        half, rest = this[pick], this[~pick]
        before = sales[sales["sale_date"].between(f"{y - 1}-01-01", f"{y - 1}-12-31")]
        scored = baseline.comps_predict(pd.concat([before, half]), f"{y}-01-01")
        now = half.groupby(GROUP)["ppsf"].median()
        base = rest.groupby(GROUP)["ppsf"].agg(["median", "size"])
        nxt = sales[year == y + 1].groupby(GROUP)["ppsf"].agg(["median", "size"])
        market = (sales[year == y + 1].groupby("asset_class")["ppsf"].median()
                  / this.groupby("asset_class")["ppsf"].median())
        for s in baseline.build_signal(scored, str(y), min_sales=MIN_SALES):
            k = (s["submarket"], s["asset_class"])
            if k not in base.index or k not in nxt.index or min(base["size"][k], nxt["size"][k]) < MIN_SALES:
                continue
            after = nxt["median"][k] / market[k[1]]   # net of the citywide move in that class
            rows.append((k[0], s["score"], np.log(after / base["median"][k]), np.log(after / now[k])))
    return pd.DataFrame(rows, columns=["neighborhood", "score", "independent", "naive"])


def rank_corr(frames: list[pd.DataFrame], col: str) -> float:
    return float(np.mean([f["score"].corr(f[col], method="spearman") for f in frames]))


def interval(frames: list[pd.DataFrame], n=300, seed=0) -> list[float]:
    """95% interval, resampling whole neighborhoods since their years aren't independent."""
    rng = np.random.default_rng(seed)
    names = sorted(set().union(*(f["neighborhood"] for f in frames)))
    by_name = [dict(list(f.groupby("neighborhood"))) for f in frames]
    out = []
    for _ in range(n):
        draw = rng.choice(names, len(names))
        out.append(rank_corr([pd.concat([d[k] for k in draw if k in d]) for d in by_name], "independent"))
    return [round(float(v), 3) for v in np.percentile(out, [2.5, 97.5])]


def run(df: pd.DataFrame, years=YEARS, splits=SPLITS) -> dict:
    sales = df[df["valuation_ok"]]
    frames = [one_split(sales, years, np.random.default_rng(s)) for s in range(splits)]
    return {"years": [min(years), max(years)], "splits": splits,
            "groups_per_split": int(np.mean([len(f) for f in frames])),
            "rank_corr": round(rank_corr(frames, "independent"), 3), "ci95": interval(frames),
            "rank_corr_naive": round(rank_corr(frames, "naive"), 3)}


def main() -> None:
    df = pd.read_csv(INTERIM / "sales.csv", dtype={"bbl": str}, low_memory=False)
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    out = run(df)
    baseline.write_json(out, REPORTS / "backtest.json")
    print(f"score vs next-year price change, {out['years'][0]}-{out['years'][1]}, "
          f"about {out['groups_per_split']} neighborhood groups")
    lo, hi = out["ci95"]
    print(f"  same sales on both sides   {out['rank_corr_naive']:+.2f}")
    print(f"  independent halves         {out['rank_corr']:+.2f}  ({lo:+.2f} to {hi:+.2f} 95% interval)")


if __name__ == "__main__":
    main()
