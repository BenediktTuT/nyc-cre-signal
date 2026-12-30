import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from cresignal.config import REPORTS, ROOT
from cresignal.modeling import rent_yield as ry


def fake_sales(n=400, seed=0):
    rng = np.random.default_rng(seed)
    area = rng.choice(["CHELSEA", "INWOOD", "SOHO", "TRIBECA"], n)
    units = rng.choice([4, 5, 10, 20], n)
    price = 500_000 * units * np.where(units >= 6, 0.5, 1.0) * rng.lognormal(0, 0.05, n)
    return pd.DataFrame({"neighborhood": area, "asset_class": "multifamily", "valuation_ok": True, "residential_units": units,
                         "commercial_units": 0, "sale_price": price, "gross_square_feet": 800.0 * units, "year_built": 1920,
                         "sale_date": pd.to_datetime("2016-01-01") + pd.to_timedelta(rng.integers(0, 3650, n), unit="D")})


def fake_rents(growth=0.05):
    months = pd.period_range("2010-01", "2026-06", freq="M")
    level = 3000 * np.exp(growth * np.arange(len(months)) / 12)
    return pd.DataFrame({a: level for a in ["Manhattan", "Chelsea", "Inwood", "Soho", "Tribeca"]}, index=months)


class TestRentYield(unittest.TestCase):
    def test_load_rents(self):
        p = Path(tempfile.mkdtemp()) / "r.csv"
        p.write_text("areaName,Borough,areaType,2020-01,2020-02,2020-03\nSoho,Manhattan,neighborhood,100,900,120\n"
                     "Astoria,Queens,neighborhood,1,2,3\n")
        r = ry.load_rents(p)
        self.assertEqual(list(r.columns), ["Soho"])
        self.assertEqual(r["Soho"].iloc[-1], 120)   # the spike in the middle is gone

    def test_mixed_use_and_unmapped_areas_are_left_out(self):
        s = fake_sales(20)
        s.loc[0, "commercial_units"] = 1
        s.loc[1, "neighborhood"] = "KIPS BAY"
        s.loc[2, "residential_units"] = 2
        self.assertEqual(len(ry.rentals(s)), 17)

    def test_yield(self):
        s = ry.rentals(fake_sales(40).assign(residential_units=10, sale_price=6_000_000.0, sale_date=pd.Timestamp("2025-06-01")))
        out = ry.yields(s, fake_rents(0), "2025-12-31", rate=4.0)
        self.assertAlmostEqual(out[0]["gross_yield"], 0.06)
        self.assertAlmostEqual(out[0]["spread"], 0.02)

    def test_forecast_rules(self):
        e = ry.forecast_errors(fake_rents(0.05), "2015-01", "2020-12")
        self.assertAlmostEqual(e["last year again"]["median_error"], 0, places=6)
        self.assertGreater(e["no change"]["median_error"], 0.04)

    def test_finds_planted_discount(self):
        g = ry.regulation_gap(ry.rentals(fake_sales()), fake_rents(0))
        self.assertAlmostEqual(g["extra"], 1.0, delta=0.05)   # half the price is twice the yield

    def test_no_skill_on_noise(self):
        b = ry.backtest(ry.rentals(fake_sales(3000)), fake_rents(0))
        self.assertLess(abs(b["rank_corr"]), 0.25)
        self.assertGreater(b["rank_corr_naive"], b["rank_corr"] + 0.2)

    def test_readme_matches_report(self):
        text, r = (ROOT / "README.md").read_text(), json.loads((REPORTS / "rent_yield.json").read_text())
        g, b = r["regulation_gap"], r["backtest"]
        self.assertIn(f"{g['yield_old_large']:.1%}", text)
        self.assertIn(f"6 to 10 units show {g['yield_6_to_10']:.1%}", text)
        self.assertIn("Data Provided by Zillow Group", text)
        self.assertNotIn("price_per_unit", json.dumps(r))   # with it the raw rents could be worked back
        self.assertIn(f"{100 * g['extra']:.0f}% higher (95% interval {100 * g['ci95'][0]:.0f}% to {100 * g['ci95'][1]:.0f}%)", text)
        self.assertIn(f"{abs(b['rank_corr']):.2f} (95% interval {b['ci95'][0]:.2f} to {b['ci95'][1]:.2f})", text)
        for period, rules in r["rent_forecast"].items():
            for name, v in rules.items():
                self.assertIn(f"{v['median_error']:.1%}", text, (period, name))


if __name__ == "__main__":
    unittest.main()
