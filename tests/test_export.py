import unittest

import numpy as np
import pandas as pd

from cresignal import city, export
from cresignal.modeling import backtest


def sales(years, premium_carries: bool, seed=0, n=12):
    """Prices per neighborhood and year. Either pure noise around a fixed level, or a dip that recovers next year."""
    rng = np.random.default_rng(seed)
    rows = []
    for nb in range(n):
        level = 1000 * np.exp(rng.normal(0, 0.3))
        for y in years:
            dip = 0.5 if premium_carries and (nb + y) % 2 else 1.0
            for d in pd.date_range(f"{y}-01-03", periods=24, freq="15D"):
                rows.append({"neighborhood": f"N{nb}", "asset_class": "office", "sale_date": d, "gross_square_feet": 1e4,
                             "ppsf": level * dip * np.exp(rng.normal(0, 0.4)), "valuation_ok": True})
    df = pd.DataFrame(rows)
    df["sale_price"] = df["ppsf"] * df["gross_square_feet"]
    return df


class TestBacktest(unittest.TestCase):
    def test_noise_scores_near_zero(self):
        out = backtest.run(sales(range(2017, 2023), False, n=40), years=range(2018, 2022), splits=10)
        self.assertLess(abs(out["rank_corr"]), 0.15)
        self.assertGreater(out["rank_corr_naive"], 0.3)   # the trap the split avoids

    def test_real_recovery_is_found(self):
        out = backtest.run(sales(range(2017, 2023), True), years=range(2018, 2022), splits=10)
        self.assertGreater(out["rank_corr"], 0.5)


class TestCity(unittest.TestCase):
    def test_lots_get_a_neighborhood_and_only_group_prices(self):
        rng = np.random.default_rng(0)
        block = np.repeat([1, 2, 3], 30)
        pluto = pd.DataFrame({"block": block, "latitude": 40.7 + block * 0.01 + rng.normal(0, 1e-4, 90),
                              "longitude": -74 + rng.normal(0, 1e-4, 90), "numfloors": 6}).astype(str)
        sales = pd.DataFrame({"block": [1] * 12 + [3] * 4, "neighborhood": ["SOUTH"] * 12 + ["NORTH"] * 4,
                              "ppsf": 900.0, "valuation_ok": True})
        packed, meta = city.build(pluto, sales)
        self.assertEqual(packed.shape, (90, 4))
        names = [n["name"] for n in meta["neighborhoods"]]
        self.assertEqual(set(packed[:30, 3]), {names.index("South")})
        price = {n["name"]: n["median_ppsf"] for n in meta["neighborhoods"]}
        self.assertEqual(price, {"South": 900, "North": None})   # 4 sales are too few to show


class TestExport(unittest.TestCase):
    def test_breakdown_adds_up(self):
        cols = [c for c, _ in export.REASONS]
        rng = np.random.default_rng(0)
        df = pd.DataFrame(rng.random((500, len(cols))) < 0.3, columns=cols)
        b = export.breakdown(df)
        self.assertEqual(b["usable"] + sum(e["rows"] for e in b["excluded"]), 500)
        self.assertEqual(b["usable"], int((~df.any(axis=1)).sum()))


if __name__ == "__main__":
    unittest.main()
