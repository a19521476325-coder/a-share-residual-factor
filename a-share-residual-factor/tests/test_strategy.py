"""使用小型合成样本检验算法，使用周度汇总检查已知结果。"""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from residual_factor.factors import trend, neutralize, residuals
from residual_factor.portfolio import Accounts, prediction, select
from residual_factor.metrics import performance, evaluate, validate


class FactorTests(unittest.TestCase):
    def test_constant_trend_and_cutoff(self):
        prices = np.full(30, 8.0)
        np.testing.assert_allclose(trend(prices, 5)[4:], 8)
        prices[20:] = 30
        np.testing.assert_allclose(trend(prices, 5)[:20], trend(prices[:20], 5), equal_nan=True)

    def test_lagged_features(self):
        x = np.array([[[1], [2], [3], [4]], [[1], [1], [1], [1]]], float)
        close = np.array([[10, 10, 10, 10], [11, 12, 13, 14]], float)
        r = residuals(close, x, np.ones_like(close, dtype=bool))
        self.assertTrue(np.isnan(r[0]).all())
        np.testing.assert_allclose(r[1], 0, atol=1e-12)

    def test_industry_and_size(self):
        sector = np.arange(60) % 3
        size = np.exp(np.linspace(1, 5, 60))
        f = neutralize(np.random.default_rng(42).normal(size=60), size, sector)
        self.assertAlmostEqual(f.std(), 1)
        self.assertAlmostEqual(np.corrcoef(f, np.log(size))[0, 1], 0)
        for j in range(3):
            self.assertAlmostEqual(f[sector == j].mean(), 0)

    def test_prediction_units(self):
        result = prediction(np.array([0.0, 1.0, 2.0, 5.0]), np.array([0.02, 0.01, 0, np.nan]))
        self.assertEqual(result["pairs"], 3)
        self.assertAlmostEqual(result["rank_ic"], -1)
        self.assertAlmostEqual(result["slope_bp"], -100)

    def test_ties_and_direction(self):
        base, extended = select(np.array([1, 2, 3, 4, -1, -2, np.nan]), np.ones(7), np.ones(7))
        np.testing.assert_array_equal(base, [0, 1])
        np.testing.assert_array_equal(extended, [5, 4])


class AccountTests(unittest.TestCase):
    def setUp(self):
        self.market = SimpleNamespace(
            days=np.array(["20200103", "20200106"]),
            buy=np.array([[10.0], [10.0]]),
            sell=np.array([[10.0], [12.0]]),
            close=np.array([[10.0], [12.0]]),
            delist=np.array(["99999999"]),
        )
        self.baskets = [np.array([0])]

    def test_roundtrip_fees(self):
        account = Accounts(1, [0.0005])
        ret, _ = account.trade(self.market, 0, 0, self.baskets)
        self.assertAlmostEqual(ret[0], (1 - 0.0005) / (1 + 0.0005) - 1)

    def test_unfilled_cash(self):
        self.market.buy[0, 0] = np.nan
        ret, ratio = Accounts(1, [0.0005]).trade(self.market, 0, 0, self.baskets)
        self.assertEqual((ret[0], ratio[0]), (0.0, 0.0))

    def test_delayed_sale(self):
        self.market.sell[0, 0] = np.nan
        account = Accounts(1, [0.0])
        account.trade(self.market, 0, 0, self.baskets)
        self.assertAlmostEqual(account.cash[0], 0)
        ret, ratio = account.trade(self.market, 1, 1, self.baskets)
        self.assertAlmostEqual(ret[0], 0.20)
        self.assertAlmostEqual(ratio[0], 1.2)

    def test_drawdown_from_initial_nav(self):
        self.assertAlmostEqual(performance([-0.25, 0.1])["max_drawdown"], -0.25)


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weekly = pd.read_csv(ROOT / "examples" / "weekly.csv")

    def test_duplicate_signal_rejected(self):
        copy = self.weekly.copy()
        copy.loc[1, "signal_date"] = copy.loc[0, "signal_date"]
        with self.assertRaises(ValueError):
            validate(copy)

    def test_weekly_results(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            stats = evaluate(self.weekly, out)
            tests = pd.read_csv(out / "inference.csv", index_col=0)
            excess = pd.read_csv(out / "excess.csv", index_col=0)
            self.assertEqual(self.weekly.pairs.sum(), 1843815)
            self.assertAlmostEqual(tests.loc["rank_ic", "mean"], -0.04843678, places=7)
            self.assertAlmostEqual(tests.loc["slope_bp", "mean"], -16.65027, places=4)
            self.assertAlmostEqual(tests.loc["slope_bp", "ci_low"], -21.06199, places=4)
            self.assertAlmostEqual(stats.loc["g1", "annual_return"], 0.20704391, places=7)
            self.assertAlmostEqual(
                stats.loc["long_short", "annual_return"], 0.23383481, places=7
            )
            self.assertAlmostEqual(
                excess.loc["gross_extended_minus_gross_base", "annual_diff_pp"],
                4.517064,
                places=5,
            )
            self.assertAlmostEqual(
                excess.loc["net_extended_minus_net_base", "annual_diff_pp"], 4.294831, places=5
            )


if __name__ == "__main__":
    unittest.main()
