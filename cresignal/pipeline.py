"""Sales + PLUTO -> clean -> comps baseline -> reports and signal."""
import json
import os

import pandas as pd

from cresignal import clean, dataset
from cresignal.config import INTERIM, PROCESSED, RAW, REPORTS, TEST_FROM, load_env
from cresignal.modeling import baseline


def md_table(rows: list[dict]) -> str:
    lines = ["| check | rows | action |", "|---|---:|---|"]
    lines += [f"| {r['check']} | {r['rows']:,} | {r['action']} |" for r in rows]
    return "\n".join(lines)


def main(refresh: bool = False) -> None:
    load_env()
    if refresh or not (RAW / "dof_sales.csv").exists() or not (RAW / "pluto.csv").exists():
        dataset.fetch_all(os.environ.get("NYC_APP_TOKEN"))

    sales, slog = clean.clean_sales(pd.read_csv(RAW / "dof_sales.csv", dtype=str), fit_before=TEST_FROM)
    pluto, plog = clean.clean_pluto(pd.read_csv(RAW / "pluto.csv", dtype=str))
    df, jlog = clean.join_pluto(sales, pluto)
    INTERIM.mkdir(parents=True, exist_ok=True)
    df.to_csv(INTERIM / "sales.csv", index=False)

    pred = baseline.comps_predict(df, TEST_FROM)
    n = len(pred)
    result = {
        "as_of": str(df["sale_date"].max().date()),
        "test_from": TEST_FROM,
        "comps": baseline.metrics(pred["ape"], n),
        "naive": baseline.metrics(baseline.naive_floor(df, TEST_FROM), n),
        "by_asset_class": {ac: baseline.metrics(g["ape"], len(g)) for ac, g in pred.groupby("asset_class")},
    }
    signal = baseline.build_signal(pred, result["as_of"])

    baseline.write_json(signal, PROCESSED / "valuation_signal.json")
    baseline.write_json(result, REPORTS / "baseline.json")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "data_quality.md").write_text(
        f"# Data quality, Manhattan sales (as of {result['as_of']})\n\n"
        f"{md_table(slog)}\n\n## PLUTO\n\n{md_table(plog + jlog)}\n")

    print(md_table(slog + plog + jlog))
    print(json.dumps({k: result[k] for k in ("comps", "naive")}, indent=2))


if __name__ == "__main__":
    main()
