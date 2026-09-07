"""Offline checks of paired resampling, covariance, reports, and restartability."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from simple_portfolio import bootstrap as b


class TestBootstrap(unittest.TestCase):
    def inputs(self):
        dates = pd.bdate_range("2005-01-03", periods=30)
        rng = np.random.default_rng(123)
        closes = pd.DataFrame(
            100 * np.cumprod(1 + rng.normal(0, 0.01, (30, 3)), axis=0),
            index=dates,
            columns=b.ASSETS,
        )
        marker = pd.DataFrame({"marker": np.arange(30)}, index=dates)
        return b.BootstrapInputs(
            closes,
            marker,
            marker * 2,
            marker * 3,
            marker["marker"] * 0.00001,
            closes.pct_change().dropna(),
        )

    def test_joint_draw_and_continuous_prices(self):
        inputs = self.inputs()
        indices = b.stationary_bootstrap_index(29, 29, 3, np.random.default_rng(42))
        closes, volumes, macro, factors, rf = b.bootstrap_inputs(
            inputs, 3, np.random.default_rng(42)
        )
        sampled_dates = inputs.source_returns.iloc[indices].index
        np.testing.assert_allclose(
            closes.pct_change().iloc[1:],
            inputs.source_returns.iloc[indices],
            atol=1e-14,
        )
        np.testing.assert_array_equal(
            volumes.iloc[1:], inputs.volumes.loc[sampled_dates]
        )
        np.testing.assert_array_equal(macro, volumes * 2)
        np.testing.assert_array_equal(factors, volumes * 3)
        np.testing.assert_allclose(rf, volumes["marker"] * 0.00001)
        self.assertTrue(closes.index.equals(inputs.closes.index))
        np.testing.assert_array_equal(closes.iloc[0], 100)

    def test_covariance_matches_trailing_sample(self):
        returns = self.inputs().source_returns
        model = b.covariance_risk_model(returns, 11)
        for date, factor in model["Fs"].items():
            np.testing.assert_allclose(
                factor @ factor.T, returns.loc[:date].tail(11).cov(), atol=1e-12
            )

    def test_resume_preserves_draws_and_reruns_incomplete_replications(self):
        inputs = self.inputs()

        def strategies(closes, volumes, macro, factors, rf):
            returns = closes.pct_change().dropna()
            return pd.DataFrame(
                {
                    label: returns.iloc[:, i % 3]
                    for i, label in enumerate(b.PORTFOLIOS.values())
                }
            ), rf.iloc[1:]

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(b, "run_strategies", side_effect=strategies) as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            checkpoint = Path(directory) / "draws.csv"
            full = b.run_bootstrap(inputs, 3, 3, 42, checkpoint, False)
            full.iloc[:-1].to_csv(checkpoint, index=False)
            run.reset_mock()
            resumed = b.run_bootstrap(inputs, 3, 3, 42, checkpoint, True)
            self.assertEqual(run.call_count, 1)

            def sort(frame):
                return frame.sort_values(["replication", "portfolio"]).reset_index(
                    drop=True
                )

            pd.testing.assert_frame_equal(sort(full), sort(resumed))
            with self.assertRaises(ValueError):
                b.run_bootstrap(inputs, 3, 4, 42, checkpoint, True)

    def test_synthetic_history_runs_all_six_strategies(self):
        dates = pd.bdate_range("2004-01-01", "2006-03-01")
        rng = np.random.default_rng(9)
        closes = pd.DataFrame(
            100 * np.cumprod(1 + rng.normal(0.0002, 0.01, (len(dates), 3)), axis=0),
            index=dates,
            columns=b.ASSETS,
        )
        volumes = pd.DataFrame(1e6, index=dates, columns=b.ASSETS)
        macro = pd.DataFrame(
            2.0,
            index=dates,
            columns=[
                "y_3m",
                "y_2y",
                "y_5y",
                "y_10y",
                "y_30y",
                "real_y_10y",
                "breakeven_10y",
                "vix",
                "dollar_index",
            ],
        )
        factors = pd.DataFrame(
            rng.normal(0, 0.01, (len(dates), 3)),
            index=dates,
            columns=["Mkt-RF", "SMB", "HML"],
        )
        rf = pd.Series(0.0001, index=dates)
        with patch.object(b, "END", dates[-1]):
            returns, sampled_rf = b.run_strategies(closes, volumes, macro, factors, rf)
        self.assertEqual(set(returns), set(b.PORTFOLIOS.values()))
        self.assertTrue(np.isfinite(returns.to_numpy()).all())
        self.assertGreater(len(returns), 30)
        self.assertTrue(returns.index.equals(sampled_rf.index))

    def test_report_uses_paired_bootstrap_mean(self):
        dates = pd.bdate_range("2006-01-02", periods=30)
        observed = pd.DataFrame(
            {label: np.linspace(-0.01, 0.02, 30) for label in b.PORTFOLIOS.values()},
            index=dates,
        )
        records = []
        for replication in range(3):
            for label in b.PORTFOLIOS.values():
                value = [1.0, 3.0, 2.0][replication] if label == "Markowitz" else 2.0
                records.append(
                    {"replication": replication, "portfolio": label}
                    | {key: value for key in b.METRIC_KEYS}
                )
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(b, "SUBPERIODS", {"test": (dates[0], dates[-1])}),
            patch.object(b, "report_deflated_sharpe"),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            b.report_results(
                observed,
                pd.Series(0.0, index=dates),
                pd.DataFrame(records),
                Path(directory),
                300,
            )
            table = pd.read_csv(Path(directory) / "sharpe_differences.csv")
            np.testing.assert_allclose(table["mean_difference"], 0)
            np.testing.assert_allclose(table["p_le_0"], 2 / 3)
            np.testing.assert_allclose(table["lo"], -0.95)
            np.testing.assert_allclose(table["hi"], 0.95)


if __name__ == "__main__":
    unittest.main()
