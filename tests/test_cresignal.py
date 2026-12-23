"""Tests on synthetic rows shaped like the API output."""
import unittest

import numpy as np
import pandas as pd

from cresignal import clean
from cresignal.modeling import baseline


def fake_sales(n_per_month=3, seed=0):
    # 24 months of office + multifamily sales in two neighborhoods, plus known bad rows
    rng = np.random.default_rng(seed)
    rows, lot = [], 10
    for m in pd.date_range("2024-01-15", periods=24, freq="MS"):
        for nb, cat, ppsf in [("MIDTOWN EAST", "21 OFFICE BUILDINGS", 900), ("CHELSEA", "08 RENTALS - ELEVATOR APARTMENTS", 1200)]:
            for _ in range(n_per_month):
                lot += 1
                sqft = int(rng.integers(20_000, 80_000))
                price = int(sqft * ppsf * rng.normal(1, 0.08))
                rows.append({"borough": "1", "neighborhood": nb, "building_class_category": cat, "block": "1300",
                             "lot": str(lot), "bbl": f"1013000{lot:03d}", "gross_square_feet": f"{sqft}",
                             "sale_price": str(price), "sale_date": m.strftime("%Y-%m-%dT00:00:00.000")})
    df = pd.DataFrame(rows)
    defects = [
        # nominal price
        {**rows[0], "lot": "901", "bbl": "1013000901", "sale_price": "10"},
        # condo unit, no sqft, bbl as float string
        {**rows[1], "lot": "1205", "bbl": "1013001205.00000000", "gross_square_feet": "0", "sale_price": "1850000",
         "building_class_category": "13 CONDOS - ELEVATOR APARTMENTS"},
        # portfolio: same date + price on 2 lots
        {**rows[2], "lot": "950", "bbl": "1013000950", "sale_price": "77777777"},
        {**rows[2], "lot": "951", "bbl": "1013000951", "sale_price": "77777777"},
        # missing bbl
        {**rows[3], "lot": "960", "bbl": "", "sale_price": "31234567"},
    ]
    df = pd.concat([df, pd.DataFrame(defects), df.iloc[[5]]], ignore_index=True)  # last row = duplicate
    return df.astype(str).replace("nan", "")


def fake_pluto(sales):
    lots = sales[sales["lot"].astype(int) < 1001]["lot"].unique()
    return pd.DataFrame({"bbl": [f"1013000{int(l):03d}.00000000" for l in lots], "borough": "MN",
                         "bldgclass": "O4", "bldgarea": "50000", "numfloors": "20.0000000"})


class TestClean(unittest.TestCase):
    def setUp(self):
        self.raw = fake_sales()
        self.df, self.log = clean.clean_sales(self.raw)
        self.checks = {r["check"]: r["rows"] for r in self.log}

    def test_bad_rows_counted(self):
        self.assertEqual(self.checks["exact duplicates"], 1)
        self.assertEqual(self.checks["price <= $10,000"], 1)
        self.assertGreaterEqual(self.checks["no gross sqft"], 1)
        self.assertEqual(self.checks["portfolio sale"], 2)
        self.assertEqual(self.checks["missing/malformed bbl"], 1)

    def test_bbl_normalized_and_rebuilt(self):
        self.assertIn("1013001205", set(self.df["bbl"]))
        self.assertIn("1013000960", set(self.df["bbl"]))
        self.assertTrue(self.df["bbl"].str.fullmatch(r"\d{10}").all())

    def test_bad_rows_excluded_from_valuation(self):
        bad = self.df[self.df["bbl"].isin(["1013000901", "1013001205", "1013000950", "1013000951"])]
        self.assertFalse(bad["valuation_ok"].any())

    def test_condo_units_with_sqft_excluded(self):
        # same building sales, plus one apartment (unit lot) and one store condo on a normal lot number
        row = self.raw.iloc[0].to_dict()
        extra = pd.DataFrame([
            {**row, "lot": "1301", "bbl": "1013001301", "gross_square_feet": "800", "sale_price": "1200000",
             "building_class_category": "13 CONDOS - ELEVATOR APARTMENTS"},
            {**row, "lot": "802", "bbl": "1013000802", "gross_square_feet": "2500", "sale_price": "4000000",
             "building_class_category": "46 CONDO STORE BUILDINGS"}])
        df, _ = clean.clean_sales(pd.concat([self.raw, extra], ignore_index=True))
        units = df[df["bbl"].isin(["1013001301", "1013000802"])]
        self.assertEqual(len(units), 2)
        self.assertFalse(units["valuation_ok"].any())
        self.assertEqual(df["valuation_ok"].sum(), self.df["valuation_ok"].sum())

    def test_asset_class_order(self):
        self.assertEqual(clean.asset_class("43 CONDO OFFICE BUILDINGS"), "office")
        self.assertEqual(clean.asset_class("13 CONDOS - ELEVATOR APARTMENTS"), "condo_coop")
        self.assertEqual(clean.asset_class("08 RENTALS - ELEVATOR APARTMENTS"), "multifamily")

    def test_join_explains_condo_misses(self):
        pluto, _ = clean.clean_pluto(fake_pluto(self.raw))
        self.assertTrue((pluto["borough"] == "1").all())
        joined, jlog = clean.join_pluto(self.df, pluto)
        j = {r["check"]: r["rows"] for r in jlog}
        self.assertEqual(len(joined), len(self.df))
        self.assertGreaterEqual(j["  condo unit lots"], 1)


class TestBaseline(unittest.TestCase):
    def setUp(self):
        df, _ = clean.clean_sales(fake_sales())
        self.df = df
        self.pred = baseline.comps_predict(df, "2025-01-01")

    def test_comps_accuracy_on_clean_data(self):
        m = baseline.metrics(self.pred["ape"], len(self.pred))
        self.assertGreater(m["coverage"], 0.9)
        self.assertLess(m["median_ape"], 0.15)  # noise is 8%

    def test_no_lookahead(self):
        r = self.pred.iloc[0]
        prior = self.df[self.df["valuation_ok"] & (self.df["sale_date"] < r["sale_date"]) &
                        (self.df["sale_date"] >= r["sale_date"] - pd.Timedelta(days=365)) &
                        (self.df["neighborhood"] == r["neighborhood"]) & (self.df["asset_class"] == r["asset_class"])]
        self.assertAlmostEqual(r["comp_ppsf"], prior["ppsf"].median())

    def test_signal_schema(self):
        sig = baseline.build_signal(self.pred, "2025-12-31")
        self.assertTrue(sig)
        for s in sig:
            self.assertTrue(-1 <= s["score"] <= 1 and 0 <= s["confidence"] <= 1)
            self.assertEqual(set(s), {"submarket", "asset_class", "score", "confidence", "drivers", "as_of", "model"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
