"""Files for the web page: lot geometry plus aggregates, no addresses, no single sales."""
import json

import numpy as np
import pandas as pd

from cresignal import city
from cresignal.config import INTERIM, PROCESSED, RAW, REPORTS
from cresignal.modeling.baseline import write_json

# first match wins, so the counts add up to all records
REASONS = [("flag_no_sqft", "No square footage on record"),
           ("flag_nominal", "Price of $10,000 or less"),
           ("flag_portfolio", "Several lots sold at one price"),
           ("flag_condo_unit", "Single condo unit"),
           ("flag_too_cheap", "Under $100 per sqft"),
           ("flag_outlier", "Extreme price per sqft")]


def breakdown(df: pd.DataFrame) -> dict:
    left = pd.Series(True, index=df.index)
    out = []
    for col, label in REASONS:
        hit = left & df[col]
        out.append({"label": label, "rows": int(hit.sum())})
        left &= ~hit
    return {"records": len(df), "usable": int(left.sum()), "excluded": out}


def model_scores(report: dict, base: dict, pred: pd.DataFrame) -> dict:
    gbm = (pred["pred_price"] / pred["sale_price"] - 1).abs()
    comps = (pred["comps_price"] / pred["sale_price"] - 1).abs()
    return {
        "n_test": report["n_test"],
        "median_error": {"naive": base["naive"]["median_ape"], "comps": report["comps"]["all"]["median_ape"],
                         "model": report["gbm"]["all"]["median_ape"]},
        "within_20": report["gbm"]["all"]["ppe20"],
        "off_by_half": round(float((gbm > 0.5).mean()), 3),
        "closer_than_comps": round(float((gbm < comps).mean()), 3),
        "by_class": [{"asset_class": k, "n": v["n"], "model": v["median_ape"], "comps": report["comps"][k]["median_ape"]}
                     for k, v in report["gbm"].items() if k != "all" and v["n"] >= 40],
    }


def groups(signal: list[dict]) -> list[dict]:
    keep = [{"neighborhood": s["submarket"].title(), "asset_class": s["asset_class"], "n": s["drivers"]["n_sales"],
             "vs_comps": s["drivers"]["shrunk_premium"], "median_ppsf": s["drivers"]["median_ppsf"]} for s in signal]
    return sorted(keep, key=lambda g: g["vs_comps"])


def build(df, signal, report, base, drivers, backtest, pred) -> dict:
    return {
        "as_of": str(pd.to_datetime(df["sale_date"]).max().date()),
        "records": breakdown(df),
        "scores": model_scores(report, base, pred),
        "drivers": [{"label": k, "move": round(v["approx_pct"] / 100, 3)} for k, v in drivers.items()],
        "groups": groups(signal),
        "backtest": backtest,
    }


def main() -> None:
    df = pd.read_csv(INTERIM / "sales.csv", low_memory=False)
    pred = pd.read_csv(INTERIM / "test_predictions.csv")
    r = {n: json.loads((REPORTS / f"{n}.json").read_text()) for n in ("model", "baseline", "drivers", "backtest")}
    signal = json.loads((PROCESSED / "valuation_signal.json").read_text())
    out = build(df, signal, r["model"], r["baseline"], r["drivers"], r["backtest"], pred)

    if len(pred) != out["scores"]["n_test"] or not np.isclose(
            (pred["pred_price"] / pred["sale_price"] - 1).abs().median(), out["scores"]["median_error"]["model"], atol=1e-3):
        raise SystemExit("reports/model.json and test_predictions.csv are from different runs, run make model first")
    packed, out["city"] = city.build(pd.read_csv(RAW / "pluto.csv", dtype=str), df)
    city.write(packed)
    write_json(out, PROCESSED / "dashboard.json")
    rec = out["records"]
    print(f"{rec['usable']:,} of {rec['records']:,} records usable, {len(out['groups'])} groups, "
          f"{len(packed):,} lots -> data/processed/dashboard.json, city.bin")


if __name__ == "__main__":
    main()
