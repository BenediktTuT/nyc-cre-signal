"""The committed reports and the README have to tell the same story."""
import json
import re
import unittest

from cresignal.config import PROCESSED, REPORTS, ROOT


def table_row(text: str, label: str) -> list[str]:
    line = next(x for x in text.splitlines() if x.startswith(f"| {label} |"))
    return [c.strip(" *") for c in line.strip("|").split("|")][1:]


class TestReports(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.readme = (ROOT / "README.md").read_text()
        cls.model = json.loads((REPORTS / "model.json").read_text())
        cls.backtest = json.loads((REPORTS / "backtest.json").read_text())
        cls.dashboard = json.loads((PROCESSED / "dashboard.json").read_text())

    def test_model_beats_comps(self):
        self.assertLess(self.model["gbm"]["all"]["median_ape"], self.model["comps"]["all"]["median_ape"])

    def test_readme_matches_model_report(self):
        rows = {"gbm": "gradient boosting", "comps": "comps (12-month neighborhood median)",
                "gbm_with_assessment": "gradient boosting + assessed value"}
        for key, label in rows.items():
            r = self.model[key]["all"]
            self.assertEqual(table_row(self.readme, label)[:3],
                             [f"{100 * r[k]:.1f}%" for k in ("median_ape", "ppe10", "ppe20")], label)
        self.assertIn(f"scored on {self.model['n_test']} building sales", self.readme)

    def test_readme_matches_backtest(self):
        lo, hi = self.backtest["ci95"]
        self.assertIn(f"{self.backtest['rank_corr']:.2f} (95% interval {lo:.2f} to {hi:.2f})", self.readme)

    def test_dashboard_is_from_the_same_run(self):
        d = self.dashboard
        self.assertEqual(d["scores"]["median_error"]["model"], self.model["gbm"]["all"]["median_ape"])
        self.assertEqual(d["backtest"], self.backtest)
        usable = re.search(r"usable for \$/sqft \| ([\d,]+)", (REPORTS / "data_quality.md").read_text())
        self.assertEqual(d["records"]["usable"], int(usable.group(1).replace(",", "")))


if __name__ == "__main__":
    unittest.main()
