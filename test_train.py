"""Synthetic checks plus a separate audit of historical counts."""
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import historical
import train as t


def fixture():
    rng = np.random.default_rng(23)
    n = 1500
    data = pd.DataFrame(rng.normal(size=(n, len(t.NUM))), columns=t.NUM)
    for col in t.CATS:
        data[col] = rng.choice(["a", "b"], n)
    data.loc[::5, "C1"] = np.nan
    data.loc[::8, "card4"] = np.nan
    data.loc[1200:, "ProductCD"] = "unseen"
    data[t.KEY] = np.arange(n)
    data[t.TIME] = np.arange(n) // 2
    data[t.TARGET] = (data[t.KEY] % 9 == 0).astype(int)
    return data.sample(frac=1, random_state=42)


class Checks(unittest.TestCase):
    def test_saved_counts(self):
        a, b = historical.compare()
        self.assertEqual((a[5], b[5]), (3058, 2913))
        self.assertEqual(historical.chart(), Path(__file__).with_name("historical.svg").read_text())

    def test_order_labels_and_budget(self):
        parts = t.split(fixture(), False)
        for frame in parts:
            x, y = t.xy(frame)
            self.assertTrue(np.array_equal(x.index % 9 == 0, y))
        self.assertLess(parts[0][t.TIME].max(), parts[1][t.TIME].min())
        self.assertLess(parts[1][t.TIME].max(), parts[2][t.TIME].min())
        with threadpool_limits(limits=2):
            report = t.evaluate(parts)
        self.assertEqual({v["alerts"] for v in report["test"].values()}, {3})
        self.assertIn(report["selected_by_validation_ap"], report["validation"])

    def test_invalid_input(self):
        for key, value in [(t.KEY, 1), (t.TARGET, -1), (t.TIME, 0), ("D1", np.inf)]:
            with self.assertRaises(ValueError):
                t.split(fixture().assign(**{key: value}), False)
        with self.assertRaises(ValueError):
            t.split(fixture())

    def test_ranking(self):
        r = t.ranked([0, 1, 1, 0], [.7, .9, .7, .2], 2)
        self.assertEqual((r["caught"], r["false_alerts"], r["recall"]), (1, 1, .5))
