"""Gradient boosted model on log $/sqft.

Split by time: fit on 2016-2023, pick the number of trees on 2024, refit on 2016-2024,
score 2025 once. Compared against the comps baseline on the same 2025 sales.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder

from cresignal.config import INTERIM, REPORTS, TEST_FROM
from cresignal.modeling import baseline, explain, features, metrics

VAL_FROM = "2024-01-01"
PARAMS = dict(learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0,
              max_iter=1500, early_stopping=False, random_state=0)


class Model:
    def __init__(self, cols: list[str], n_iter: int | None = None):
        self.cols = cols
        self.cat = [c for c in cols if c in features.CATEGORICAL]
        self.enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                  encoded_missing_value=np.nan, max_categories=250)
        params = dict(PARAMS)
        if n_iter:
            params["max_iter"] = n_iter
        self.params = params
        self.reg = None

    def _x(self, x: pd.DataFrame, fit=False) -> pd.DataFrame:
        x = x[self.cols].copy()
        if self.cat:
            raw = x[self.cat].astype(object).where(x[self.cat].notna(), np.nan)
            x[self.cat] = self.enc.fit_transform(raw) if fit else self.enc.transform(raw)
        return x.astype(float)

    def fit(self, x, y):
        self.cols = [c for c in self.cols if x[c].notna().any()]  # an all-empty column can't be binned
        self.cat = [c for c in self.cat if c in self.cols]
        xx = self._x(x, fit=True)
        self.reg = HistGradientBoostingRegressor(categorical_features=[c in self.cat for c in self.cols],
                                                 **self.params)
        self.reg.fit(xx, y)
        return self

    def predict(self, x):
        return self.reg.predict(self._x(x))

    def staged(self, x):
        return self.reg.staged_predict(self._x(x))


def best_iterations(cols, x_tr, y_tr, x_va, y_va) -> tuple[int, list[float]]:
    m = Model(cols).fit(x_tr, y_tr)
    curve = [float(np.median(np.abs(np.exp(p - y_va) - 1))) for p in m.staged(x_va)]
    return int(np.argmin(curve)) + 1, curve


def run(df: pd.DataFrame, cols: list[str]) -> dict:
    ok = df[df["valuation_ok"]].copy()
    x = features.build(ok)
    y = np.log(ok["ppsf"])
    tr = ok["sale_date"] < VAL_FROM
    va = (ok["sale_date"] >= VAL_FROM) & (ok["sale_date"] < TEST_FROM)
    te = ok["sale_date"] >= TEST_FROM

    n_iter, curve = best_iterations(cols, x[tr], y[tr], x[va], y[va])
    final = Model(cols, n_iter).fit(x[tr | va], y[tr | va])

    test = ok[te].copy()
    test["pred_price"] = np.exp(final.predict(x[te])) * test["gross_square_feet"]
    return {"model": final, "x": x, "test": test, "n_iter": n_iter, "val_curve": curve,
            "n_train": int((tr | va).sum()), "n_test": int(te.sum())}


def main() -> None:
    df = pd.read_csv(INTERIM / "sales.csv", dtype={"bbl": str, "zip_code": str}, low_memory=False)
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    for c in ("flag_nominal", "flag_portfolio", "flag_no_sqft", "flag_outlier", "valuation_ok"):
        df[c] = df[c].astype(str).str.lower().eq("true")

    base_cols = features.CATEGORICAL + features.NUMERIC
    results = {}
    for name, cols in [("gbm", base_cols), ("gbm_with_assessment", base_cols + features.ASSESSMENT)]:
        r = run(df, cols)
        results[name] = r
        print(f"{name}: {r['n_iter']} trees, train {r['n_train']}, test {r['n_test']}")

    test = results["gbm"]["test"]
    test["comps_price"] = baseline.comps_predict(df, TEST_FROM)["pred_price"].reindex(test.index)
    test["gbm_assess_price"] = results["gbm_with_assessment"]["test"]["pred_price"].to_numpy()

    report = {"test_from": TEST_FROM, "val_from": VAL_FROM, "n_test": len(test),
              "trees": {k: v["n_iter"] for k, v in results.items()}}
    for label, col in [("comps", "comps_price"), ("gbm", "pred_price"), ("gbm_with_assessment", "gbm_assess_price")]:
        report[label] = metrics.by_group(test, col, "sale_price", "asset_class")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "model.json").write_text(json.dumps(report, indent=2))
    test[["bbl", "sale_date", "neighborhood", "asset_class", "sale_price", "comps_price", "pred_price",
          "gbm_assess_price"]].to_csv(INTERIM / "test_predictions.csv", index=False)

    main_run = results["gbm"]
    ok = main_run["x"]
    train_idx = ok.index.difference(test.index)
    background = ok.loc[train_idx].sample(50, random_state=0)
    phi = explain.grouped_shapley(main_run["model"], ok.loc[test.index], background, features.GROUPS)
    drivers = explain.summary(phi)
    (REPORTS / "drivers.json").write_text(drivers.to_json(orient="index", indent=2))
    (REPORTS / "figures").mkdir(exist_ok=True)
    explain.plot(drivers, REPORTS / "figures" / "drivers.png", "What moves predicted $/sqft (2025 test sales)")

    for label in ("comps", "gbm", "gbm_with_assessment"):
        a = report[label]["all"]
        print(f"{label:<22} MdAPE {a['median_ape']:.1%}  PPE10 {a['ppe10']:.0%}  PPE20 {a['ppe20']:.0%}  "
              f"ratio {a['median_ratio']}  COD {a['cod']}  PRD {a['prd']}  PRB {a['prb']}  n {a['n']}")
    print(drivers.to_string())


if __name__ == "__main__":
    main()
