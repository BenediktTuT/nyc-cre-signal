import unittest

import numpy as np
import pandas as pd

from cresignal.modeling import baseline, explain, features, gbm, metrics


def synthetic(n_per_month=12, seed=1) -> pd.DataFrame:
    """Cleaned-table-shaped sales with a known price structure."""
    rng = np.random.default_rng(seed)
    rows = []
    nbhd = {"CHELSEA": 1400, "HARLEM-CENTRAL": 700, "MIDTOWN EAST": 1100}
    for d in pd.date_range("2016-01-15", "2025-12-15", freq="MS"):
        for _ in range(n_per_month):
            nb = rng.choice(list(nbhd))
            ac = rng.choice(["multifamily", "office"])
            sqft = float(rng.integers(5_000, 80_000))
            built = int(rng.integers(1900, 2015))
            ppsf = nbhd[nb] * (1.2 if ac == "office" else 1.0) * (1 + 0.004 * (d.year - 2016)) \
                * (1 + (built - 1950) / 400) * rng.lognormal(0, 0.1)
            rows.append({"bbl": f"1{rng.integers(0, 10**9):09d}", "sale_date": d, "neighborhood": nb,
                         "asset_class": ac, "building_class_at_time_of": "D7" if ac == "multifamily" else "O4",
                         "tax_class_at_time_of_sale": "2" if ac == "multifamily" else "4", "zip_code": "10001",
                         "gross_square_feet": sqft, "land_square_feet": sqft / 5, "lotarea": sqft / 5,
                         "numfloors": float(rng.integers(3, 20)), "residential_units": 10.0, "commercial_units": 1.0,
                         "year_built": float(built), "yearalter1": 0.0, "bldgarea": sqft,
                         "officearea": sqft if ac == "office" else 0.0, "retailarea": 0.0,
                         "resarea": 0.0 if ac == "office" else sqft, "latitude": 40.75, "longitude": -73.99,
                         "assesstot": sqft * ppsf * 0.4, "sale_price": sqft * ppsf, "ppsf": ppsf,
                         "valuation_ok": True})
    return pd.DataFrame(rows)


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self):
        a = pd.Series([1e6, 2e6, 5e6, 1e7])
        s = metrics.ratio_stats(a, a)
        self.assertEqual((s["median_ratio"], s["cod"], s["prd"], s["median_ape"], s["ppe10"]), (1.0, 0.0, 1.0, 0.0, 1.0))

    def test_cod_and_regressivity(self):
        a = pd.Series([1e6, 2e6, 4e6, 8e6])
        p = a * pd.Series([1.4, 1.2, 1.0, 0.8])  # cheap ones overvalued
        s = metrics.ratio_stats(p, a)
        self.assertAlmostEqual(s["median_ratio"], 1.1)
        self.assertAlmostEqual(s["cod"], 100 * np.mean(np.abs([0.3, 0.1, -0.1, -0.3])) / 1.1, places=1)
        self.assertGreater(s["prd"], 1.0)
        self.assertLess(s["prb"], 0)


class TestFeatures(unittest.TestCase):
    def test_comps_only_use_earlier_sales(self):
        df = synthetic(4)
        c = features.trailing_comps(df)
        i = df.index[200]
        r = df.loc[i]
        prior = df[(df["neighborhood"] == r["neighborhood"]) & (df["asset_class"] == r["asset_class"])
                   & (df["sale_date"] < r["sale_date"]) & (df["sale_date"] >= r["sale_date"] - pd.Timedelta(days=365))]
        self.assertEqual(c.loc[i, "n_comps"], len(prior))
        if len(prior) >= features.MIN_COMPS:
            self.assertAlmostEqual(c.loc[i, "comps_ppsf"], prior["ppsf"].median())

    def test_alterations_after_sale_are_dropped(self):
        df = synthetic(1).head(5).copy()
        df["yearalter1"] = 2030.0
        self.assertTrue(features.build(df)["years_since_alter"].isna().all())


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = synthetic(6)
        cls.cols = features.CATEGORICAL + features.NUMERIC
        cls.r = gbm.run(cls.df, cls.cols)

    def test_beats_comps_on_structured_data(self):
        t = self.r["test"]
        t["comps_price"] = baseline.comps_predict(self.df, "2025-01-01")["pred_price"].reindex(t.index)
        g = metrics.ratio_stats(t["pred_price"], t["sale_price"])
        c = metrics.ratio_stats(t["comps_price"], t["sale_price"])
        self.assertLess(g["median_ape"], c["median_ape"])
        self.assertTrue(all(self.r["test"]["sale_date"] >= "2025-01-01"))

    def test_shapley_adds_up(self):
        m, x = self.r["model"], self.r["x"]
        test_idx = self.r["test"].index[:5]
        bg = x.drop(self.r["test"].index).sample(20, random_state=0)
        phi = explain.grouped_shapley(m, x.loc[test_idx], bg, features.GROUPS)
        base = m.predict(bg).mean()
        np.testing.assert_allclose(phi.sum(axis=1) + base, m.predict(x.loc[test_idx]), atol=1e-9)


class TestSignal(unittest.TestCase):
    def test_shrinkage_pulls_small_groups_in(self):
        rng = np.random.default_rng(0)
        rows = []
        for nb, n, prem in [("A", 6, 0.6), ("B", 60, 0.2), ("C", 40, -0.1), ("D", 30, 0.0)]:
            for _ in range(n):
                rows.append({"neighborhood": nb, "asset_class": "office", "ppsf": 1000.0, "comp_ppsf": 1000.0,
                             "premium": max(prem + rng.normal(0, 0.8), -0.9)})
        sig = {s["submarket"]: s for s in baseline.build_signal(pd.DataFrame(rows), "2025-12-31")}
        for s in sig.values():
            self.assertLessEqual(abs(s["drivers"]["shrunk_premium"]), abs(s["drivers"]["raw_premium_vs_comps"]) + 1e-9)
        self.assertLess(sig["A"]["confidence"], sig["B"]["confidence"])


if __name__ == "__main__":
    unittest.main()
