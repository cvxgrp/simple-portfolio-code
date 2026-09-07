"""End-to-end bootstrap inference for the six headline allocation strategies.

Unlike ``scripts/9_statistical_inference.py``, which resamples already-realized
portfolio returns, this script applies one stationary-bootstrap draw jointly to
the asset returns, volumes, federal funds rate, raw macro series, and raw
Fama--French factors.  It then reconstructs a synthetic price history, rebuilds
the ETF and external features, re-estimates the covariance and alpha models,
and reruns all six strategies for every replication.

The same draw is used for every input and strategy within a replication.  This
preserves the contemporaneous relations among inputs and makes the reported
Markowitz-minus-benchmark Sharpe comparisons paired.

Outputs are written to ``output/tables/end_to_end_inference/``.  The default run uses
100 computationally costly end-to-end replications.  Raw replication metrics
are checkpointed and can be continued with ``--resume``.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from simple_portfolio.alpha.geo_alpha import get_ridge_alpha_over_time
from simple_portfolio.optimizer import (
    AnchoredVolControlPortfolioConstructor,
    FixedWeightPortfolioConstructor,
    FixedWeightVolControlPortfolioConstructor,
)
from simple_portfolio.simulator import BacktestData, BacktestResults, run_backtest

BACKTEST_START = pd.Timestamp("2005-01-01")
EVAL_START = pd.Timestamp("2006-01-01")
END = pd.Timestamp("2026-01-01")
ASSETS = ["SPY", "AGG", "GLD"]
RESULTS_DIR = Path("results")
OUT_DIR = Path("output/tables/end_to_end_inference")
N_BOOT = 100
MEAN_BLOCK = 300
SEED = 0
CHECKPOINT_EVERY = 10
METHOD_VERSION = "raw-input-features-v2"
EULER = 0.5772156649015329

RISK_WINDOW = 11
ALPHA_HORIZON = 100
ALPHA_MIN_HISTORY = 512
ALPHA_HALFLIFE = 252
ALPHA_RIDGE = 10.0
ALPHA_MIN_WINDOW = 63
SIMPLE_HALFLIFE = 252
SIMPLE_MIN_PERIODS = 63

VOL_TARGET = 0.07 / np.sqrt(252.0)
LEVERAGE = 1.0
REBALANCE_HORIZON_DAYS = 21
RIDGE_ALPHA_MONTHLY_SCALE = REBALANCE_HORIZON_DAYS / 252.0
SIMPLE_ALPHA_MONTHLY_SCALE = REBALANCE_HORIZON_DAYS
BID_ASK_SPREAD = 5e-4

PORTFOLIOS = {
    "sbg_alpha_vc": "Markowitz",
    "sbg_simple_alpha_vc": "Simple Markowitz",
    "sbg_503020_vc": "50/30/20 VC",
    "sbg_6040_vc": "60/40 VC",
    "sbg_503020": "50/30/20",
    "sbg_6040": "60/40",
}
SUBPERIODS = {
    "2006--2026": ("2006-01-01", "2026-01-01"),
    "2006--2011": ("2006-01-01", "2011-01-01"),
    "2011--2016": ("2011-01-01", "2016-01-01"),
    "2016--2021": ("2016-01-01", "2021-01-01"),
    "2021--2026": ("2021-01-01", "2026-01-01"),
    "2006--2016": ("2006-01-01", "2016-01-01"),
    "2016--2026": ("2016-01-01", "2026-01-01"),
    "2011--2026": ("2011-01-01", "2026-01-01"),
}
METRIC_KEYS = ("cagr", "vol", "geo", "arith", "maxdd")


@dataclass(frozen=True)
class BootstrapInputs:
    """Aligned raw inputs and the return observations eligible for resampling."""

    closes: pd.DataFrame
    volumes: pd.DataFrame
    macro_raw: pd.DataFrame
    fama_french_raw: pd.DataFrame
    ffr: pd.Series
    source_returns: pd.DataFrame


def geometric_sharpe(returns: np.ndarray, rf: np.ndarray) -> float:
    """Return the paper's excess-CAGR-over-volatility Sharpe ratio."""
    n = len(returns)
    growth = np.prod(1.0 + returns)
    growth_rf = np.prod(1.0 + rf)
    annualized_vol = returns.std(ddof=1) * np.sqrt(252.0)
    return ((growth / growth_rf) ** (252.0 / n) - 1.0) / annualized_vol


def arithmetic_sharpe(returns: np.ndarray, rf: np.ndarray) -> float:
    """Return the conventional annualized arithmetic Sharpe ratio."""
    excess = returns - rf
    return np.sqrt(252.0) * excess.mean() / returns.std(ddof=1)


def cagr(returns: np.ndarray) -> float:
    """Return the annualized geometric return."""
    return float(np.prod(1.0 + returns) ** (252.0 / len(returns)) - 1.0)


def max_drawdown(returns: np.ndarray) -> float:
    """Return maximum peak-to-trough loss on a return path."""
    navs = np.cumprod(1.0 + returns)
    return float((1.0 - navs / np.maximum.accumulate(navs)).max())


def stationary_bootstrap_index(
    n_source: int,
    size: int,
    mean_block: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw stationary-bootstrap source positions with circular blocks."""
    if n_source <= 0 or size <= 0:
        raise ValueError("Bootstrap source and output sizes must be positive.")
    if mean_block <= 0:
        raise ValueError("Mean block length must be positive.")

    restart_probability = 1.0 / mean_block
    idx = np.empty(size, dtype=np.int64)
    idx[0] = rng.integers(n_source)
    restart = rng.random(size) < restart_probability
    starts = rng.integers(0, n_source, size=size)
    for position in range(1, size):
        idx[position] = (
            starts[position]
            if restart[position]
            else (idx[position - 1] + 1) % n_source
        )
    return idx


def load_bootstrap_inputs() -> BootstrapInputs:
    """Load and align raw prices, volumes, macro data, factors, and FFR."""
    closes = pd.read_parquet("data/raw/closes.parquet", columns=ASSETS)
    closes = closes.loc[:END, ASSETS].dropna(how="any")
    closes = closes.loc[closes.index.min() : END]

    volumes = pd.read_parquet("data/raw/volumes.parquet", columns=ASSETS).reindex(
        closes.index
    )
    macro_raw = pd.read_parquet("data/raw/macro_raw.parquet").reindex(closes.index)
    fama_french_raw = (
        pd.read_parquet("data/raw/fama_french_raw.parquet")
        .reindex(closes.index)
        .ffill()
    )
    ffr = pd.read_parquet("data/raw/ffr.parquet")["FFR"].reindex(closes.index)

    source_returns = (
        closes.pct_change(fill_method=None).loc[BACKTEST_START:END].dropna(how="any")
    )
    source_dates = source_returns.index
    if ffr.loc[source_dates].isna().any():
        raise ValueError("FFR contains missing values in the bootstrap interval.")

    return BootstrapInputs(
        closes, volumes, macro_raw, fama_french_raw, ffr, source_returns
    )


def _sample_rows(
    data: pd.DataFrame | pd.Series,
    source_dates: pd.DatetimeIndex,
    synthetic_dates: pd.DatetimeIndex,
) -> pd.DataFrame | pd.Series:
    """Sample rows by source date and assign the synthetic chronological index."""
    sampled = data.loc[source_dates]
    values = np.concatenate([sampled.iloc[[0]].to_numpy(), sampled.to_numpy()], axis=0)
    if isinstance(data, pd.Series):
        return pd.Series(values, index=synthetic_dates, name=data.name)
    return pd.DataFrame(values, index=synthetic_dates, columns=data.columns)


def bootstrap_inputs(
    inputs: BootstrapInputs,
    mean_block: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Create one jointly resampled synthetic history of all raw inputs."""
    synthetic_dates = inputs.closes.index
    n_returns = len(synthetic_dates) - 1
    idx = stationary_bootstrap_index(
        len(inputs.source_returns), n_returns, mean_block, rng
    )
    sampled_returns = inputs.source_returns.iloc[idx]
    source_dates = pd.DatetimeIndex(sampled_returns.index)

    # Price levels are path-dependent, so splice sampled one-day price changes
    # into a continuous level series. Directly concatenating historical levels
    # would create artificial returns whenever a bootstrap block restarts.
    gross = 1.0 + sampled_returns.to_numpy()
    synthetic_closes = pd.DataFrame(
        np.vstack([np.full(len(ASSETS), 100.0), 100.0 * np.cumprod(gross, axis=0)]),
        index=synthetic_dates,
        columns=ASSETS,
    )
    synthetic_volumes = _sample_rows(inputs.volumes, source_dates, synthetic_dates)
    synthetic_macro = _sample_rows(inputs.macro_raw, source_dates, synthetic_dates)
    synthetic_factors = _sample_rows(
        inputs.fama_french_raw, source_dates, synthetic_dates
    )
    synthetic_ffr = _sample_rows(inputs.ffr, source_dates, synthetic_dates)
    if not isinstance(synthetic_volumes, pd.DataFrame):
        raise TypeError("Expected volumes to remain a DataFrame.")
    if not isinstance(synthetic_macro, pd.DataFrame):
        raise TypeError("Expected macro data to remain a DataFrame.")
    if not isinstance(synthetic_factors, pd.DataFrame):
        raise TypeError("Expected Fama--French factors to remain a DataFrame.")
    if not isinstance(synthetic_ffr, pd.Series):
        raise TypeError("Expected FFR to remain a Series.")
    return (
        synthetic_closes,
        synthetic_volumes,
        synthetic_macro,
        synthetic_factors,
        synthetic_ffr,
    )


def build_features(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    macro_raw: pd.DataFrame,
    fama_french_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rebuild stage-1 ETF and external features exactly as the data script does."""
    returns = closes.pct_change(fill_method=None)
    feature_blocks = {}
    for horizon in (63, 126, 252):
        feature_blocks[f"ret_{horizon}d"] = closes.pct_change(horizon, fill_method=None)
        # This key is intentionally overwritten at each horizon, matching
        # scripts/1_download_data.py; the retained version uses 252 days.
        feature_blocks["vol_adjusted_ret"] = (
            closes.pct_change(horizon, fill_method=None)
            / returns.rolling(horizon).std()
        )

    vol_21 = returns.rolling(21).std()
    vol_252 = returns.rolling(252).std()
    feature_blocks["vol_21_vs_252"] = np.log(vol_21) - np.log(vol_252)
    feature_blocks["log volume_21d"] = np.log(volumes).rolling(21).mean()
    feature_blocks["log volume_63d"] = np.log(volumes).rolling(63).mean()
    feature_blocks["log volume_126d"] = np.log(volumes).rolling(126).mean()

    etf_features = pd.concat(feature_blocks, axis=1)
    etf_features.columns = [
        f"{feature}__{ticker}" for feature, ticker in etf_features.columns
    ]

    macro_features = pd.DataFrame(index=closes.index)
    yield_columns = [
        "y_3m",
        "y_2y",
        "y_5y",
        "y_10y",
        "y_30y",
        "real_y_10y",
        "breakeven_10y",
    ]
    macro_features[yield_columns] = macro_raw[yield_columns]
    macro_features["log_vix"] = np.log(macro_raw["vix"]).rolling(63).mean()
    macro_features["dollar_index"] = macro_raw["dollar_index"].rolling(512).mean()
    macro_features["slope_3m_2y"] = macro_features["y_2y"] - macro_features["y_3m"]

    factor_features = fama_french_raw.add_prefix("ff_").rolling(63).mean()
    ext_features = pd.concat([macro_features, factor_features], axis=1)
    return ext_features.reindex(closes.index), etf_features.reindex(closes.index)


def covariance_risk_model(
    returns: pd.DataFrame,
    lookback: int,
) -> dict[str, dict[pd.Timestamp, np.ndarray]]:
    """Recompute the production SPY/AGG/GLD trailing covariance model."""
    factors = list(range(len(ASSETS)))
    loadings: dict[pd.Timestamp, np.ndarray] = {}
    residuals: dict[pd.Timestamp, np.ndarray] = {}

    for position in range(lookback - 1, len(returns)):
        date = returns.index[position]
        window = returns.iloc[position - lookback + 1 : position + 1]
        vols = np.sqrt(np.square(window).mean())
        correlation = window.div(vols, axis=1).cov().to_numpy()
        correlation = 0.5 * (correlation + correlation.T)
        factor = np.diag(vols.to_numpy()) @ np.linalg.cholesky(
            correlation + 1e-12 * np.eye(len(ASSETS))
        )
        loadings[date] = pd.DataFrame(
            factor,
            index=ASSETS,
            columns=factors,
        ).to_numpy()
        residuals[date] = np.full(len(ASSETS), 1e-7)

    return {"Fs": loadings, "D_halves": residuals}


def run_strategies(
    closes: pd.DataFrame,
    volumes: pd.DataFrame,
    macro_raw: pd.DataFrame,
    fama_french_raw: pd.DataFrame,
    ffr: pd.Series,
) -> tuple[pd.DataFrame, pd.Series]:
    """Rebuild features/models, rerun all strategies, and return evaluation returns."""
    ext_features, etf_features = build_features(
        closes,
        volumes,
        macro_raw,
        fama_french_raw,
    )
    returns = closes.pct_change(fill_method=None).dropna(how="any")
    risk_model = covariance_risk_model(returns, RISK_WINDOW)

    ridge_alphas = get_ridge_alpha_over_time(
        closes,
        ext_features,
        etf_features,
        ASSETS,
        h=ALPHA_HORIZON,
        min_history=ALPHA_MIN_HISTORY,
        halflife=ALPHA_HALFLIFE,
        ridge=ALPHA_RIDGE,
        min_window=ALPHA_MIN_WINDOW,
        verbose=False,
    )
    simple_alphas = (
        closes[ASSETS]
        .pct_change(fill_method=None)
        .ewm(halflife=SIMPLE_HALFLIFE, min_periods=SIMPLE_MIN_PERIODS)
        .mean()
        .fillna(0.0)
    )

    monthly_data = BacktestData.from_pandas(
        start_date=BACKTEST_START,
        end_date=END,
        closes=closes,
        ffrs=ffr,
        rebal_freq="M",
    )
    yearly_data = BacktestData.from_pandas(
        start_date=BACKTEST_START,
        end_date=END,
        closes=closes,
        ffrs=ffr,
        rebal_freq="Y",
    )
    lookup = {
        timestamp: position for position, timestamp in enumerate(monthly_data.timeline)
    }
    n_time = len(monthly_data.timeline)
    n_assets = len(monthly_data.assets)

    asset_positions = {
        asset: int(np.flatnonzero(monthly_data.assets == asset)[0]) for asset in ASSETS
    }
    weights_6040 = np.zeros((n_time, n_assets))
    weights_6040[:, asset_positions["SPY"]] = 0.6
    weights_6040[:, asset_positions["AGG"]] = 0.4
    weights_503020 = np.zeros((n_time, n_assets))
    weights_503020[:, asset_positions["SPY"]] = 0.5
    weights_503020[:, asset_positions["AGG"]] = 0.3
    weights_503020[:, asset_positions["GLD"]] = 0.2

    universe_6040 = np.isin(monthly_data.assets, ["SPY", "AGG"])
    universe_503020 = np.isin(monthly_data.assets, ASSETS)
    anchor = weights_503020[0].copy()

    # Estimate volatility on the full synthetic history before selecting the
    # backtest timeline, matching the production model's pre-start warm-up.
    portfolio_returns_6040 = returns.mul(weights_6040[0], axis=1).sum(axis=1)
    portfolio_returns_503020 = returns.mul(weights_503020[0], axis=1).sum(axis=1)
    vols_6040 = (
        portfolio_returns_6040.rolling(RISK_WINDOW)
        .std()
        .reindex(monthly_data.timeline)
        .to_numpy()
    )
    vols_503020 = (
        portfolio_returns_503020.rolling(RISK_WINDOW)
        .std()
        .reindex(monthly_data.timeline)
        .to_numpy()
    )

    ridge_monthly = (
        ridge_alphas.reindex(monthly_data.timeline).fillna(0.0).to_numpy()
        * RIDGE_ALPHA_MONTHLY_SCALE
    )
    simple_monthly = (
        simple_alphas.reindex(monthly_data.timeline).fillna(0.0).to_numpy()
        * SIMPLE_ALPHA_MONTHLY_SCALE
    )

    strategies = {
        "60/40": (
            FixedWeightPortfolioConstructor(
                lookup,
                weights_6040,
                universe_6040,
                LEVERAGE,
            ),
            yearly_data,
        ),
        "50/30/20": (
            FixedWeightPortfolioConstructor(
                lookup,
                weights_503020,
                universe_503020,
                LEVERAGE,
            ),
            yearly_data,
        ),
        "60/40 VC": (
            FixedWeightVolControlPortfolioConstructor(
                lookup,
                vols_6040,
                weights_6040,
                VOL_TARGET,
                universe_6040,
                LEVERAGE,
            ),
            monthly_data,
        ),
        "50/30/20 VC": (
            FixedWeightVolControlPortfolioConstructor(
                lookup,
                vols_503020,
                weights_503020,
                VOL_TARGET,
                universe_503020,
                LEVERAGE,
            ),
            monthly_data,
        ),
        "Markowitz": (
            AnchoredVolControlPortfolioConstructor(
                ts_lookup=lookup,
                alphas=ridge_monthly,
                risk_model=risk_model,
                vol_target=VOL_TARGET,
                anchor=anchor,
                universe=universe_503020,
                leverage=LEVERAGE,
                bid_ask_spread=BID_ASK_SPREAD,
                cash_rate_horizon_days=REBALANCE_HORIZON_DAYS,
            ),
            monthly_data,
        ),
        "Simple Markowitz": (
            AnchoredVolControlPortfolioConstructor(
                ts_lookup=lookup,
                alphas=simple_monthly,
                risk_model=risk_model,
                vol_target=VOL_TARGET,
                anchor=anchor,
                universe=universe_503020,
                leverage=LEVERAGE,
                bid_ask_spread=BID_ASK_SPREAD,
                cash_rate_horizon_days=REBALANCE_HORIZON_DAYS,
            ),
            monthly_data,
        ),
    }

    navs = {}
    for label, (strategy, data) in strategies.items():
        result = run_backtest(label, data, strategy)
        navs[label] = result.navs.loc[EVAL_START:END]

    strategy_returns = pd.DataFrame(navs).pct_change(fill_method=None).dropna(how="any")
    return strategy_returns, ffr.loc[strategy_returns.index]


def load_observed_returns() -> tuple[pd.DataFrame, pd.Series]:
    """Load the production backtests used for point estimates."""
    navs = {
        label: BacktestResults.load(RESULTS_DIR / f"{stem}.pkl").navs.loc[
            EVAL_START:END
        ]
        for stem, label in PORTFOLIOS.items()
    }
    returns = pd.DataFrame(navs).pct_change(fill_method=None).dropna(how="any")
    ffr = pd.read_parquet("data/raw/ffr.parquet")["FFR"].loc[returns.index]
    return returns, ffr


def metrics_for_path(returns: np.ndarray, rf: np.ndarray) -> dict[str, float]:
    """Compute the five statistics reported for each bootstrap path."""
    return {
        "cagr": cagr(returns),
        "vol": float(returns.std(ddof=1) * np.sqrt(252.0)),
        "geo": geometric_sharpe(returns, rf),
        "arith": arithmetic_sharpe(returns, rf),
        "maxdd": max_drawdown(returns),
    }


def save_checkpoint(records: list[dict[str, float | int | str]], path: Path) -> None:
    """Persist completed replication statistics for restartability."""
    pd.DataFrame(records).sort_values(["replication", "portfolio"]).to_csv(
        path, index=False
    )


def run_bootstrap(
    inputs: BootstrapInputs,
    n_boot: int,
    mean_block: int,
    seed: int,
    checkpoint_path: Path,
    resume: bool,
) -> pd.DataFrame:
    """Run or resume all end-to-end bootstrap replications."""
    if n_boot <= 0 or mean_block <= 0 or seed < 0:
        raise ValueError(
            "Replications and mean block must be positive; seed must be nonnegative."
        )
    records: list[dict[str, float | int | str]] = []
    completed: set[int] = set()
    if resume and checkpoint_path.exists():
        previous = pd.read_csv(checkpoint_path)
        if (
            "method_version" not in previous
            or not previous["method_version"].eq(METHOD_VERSION).all()
            or "mean_block" not in previous
            or not previous["mean_block"].eq(mean_block).all()
            or "seed" not in previous
            or not previous["seed"].eq(seed).all()
        ):
            raise ValueError(
                "The checkpoint was produced by an incompatible bootstrap method; "
                "use a new output directory or run without --resume."
            )
        previous = previous.loc[previous["replication"] < n_boot]
        expected = set(PORTFOLIOS.values())
        completed = {
            int(replication)
            for replication, group in previous.groupby("replication")
            if replication >= 0
            and replication == int(replication)
            and len(group) == len(expected)
            and set(group["portfolio"]) == expected
            and np.isfinite(group[list(METRIC_KEYS)].to_numpy()).all()
        }
        previous = previous.loc[previous["replication"].isin(completed)]
        records = previous.to_dict("records")
        print(f"Resuming after {len(completed)} completed replications.", flush=True)

    try:
        for replication in range(n_boot):
            if replication in completed:
                continue
            print(f"Bootstrap replication {replication + 1}/{n_boot}", flush=True)
            rng = np.random.default_rng(np.random.SeedSequence([seed, replication]))
            sampled = bootstrap_inputs(inputs, mean_block, rng)
            strategy_returns, rf = run_strategies(*sampled)
            rf_values = rf.to_numpy()
            for portfolio in PORTFOLIOS.values():
                path_metrics = metrics_for_path(
                    strategy_returns[portfolio].to_numpy(), rf_values
                )
                records.append(
                    {
                        "replication": replication,
                        "portfolio": portfolio,
                        "method_version": METHOD_VERSION,
                        "mean_block": mean_block,
                        "seed": seed,
                    }
                    | path_metrics
                )
            if (replication + 1) % CHECKPOINT_EVERY == 0:
                save_checkpoint(records, checkpoint_path)
    finally:
        if records:
            save_checkpoint(records, checkpoint_path)

    draws = pd.DataFrame(records)
    if draws["replication"].nunique() != n_boot:
        raise RuntimeError(
            "The checkpoint does not contain every requested replication."
        )
    return draws


def report_deflated_sharpe(
    returns: pd.DataFrame,
    rf: pd.Series,
    out_dir: Path,
) -> None:
    """Compute the probabilistic and deflated Sharpe statistics when a sweep exists."""
    sweep_candidates = [
        Path("output/tables/ridge_hyperparameter_sweep_full.csv"),
    ]
    sweep_path = next((path for path in sweep_candidates if path.exists()), None)
    if sweep_path is None:
        print("\nSkipping deflated Sharpe: no ridge sweep results were found.")
        return

    markowitz = returns["Markowitz"].to_numpy()
    ffr = rf.to_numpy()
    excess = markowitz - ffr
    daily_sharpe = excess.mean() / markowitz.std(ddof=1)
    skew = float(pd.Series(excess).skew())
    kurtosis = float(pd.Series(excess).kurtosis()) + 3.0
    n = len(markowitz)

    sweep = pd.read_csv(sweep_path)
    trial_sharpes = sweep["Sharpe Ratio (FFR)"].to_numpy() / np.sqrt(252.0)
    n_trials = len(trial_sharpes)
    sharpe_variance = float(trial_sharpes.var(ddof=1))
    expected_max = np.sqrt(sharpe_variance) * (
        (1.0 - EULER) * norm.ppf(1.0 - 1.0 / n_trials)
        + EULER * norm.ppf(1.0 - 1.0 / (n_trials * np.e))
    )

    def psr(benchmark: float) -> float:
        numerator = (daily_sharpe - benchmark) * np.sqrt(n - 1.0)
        denominator = np.sqrt(
            1.0 - skew * daily_sharpe + 0.25 * (kurtosis - 1.0) * daily_sharpe**2
        )
        return float(norm.cdf(numerator / denominator))

    deflated = pd.Series(
        {
            "Annualized Sharpe": daily_sharpe * np.sqrt(252.0),
            "Daily Sharpe": daily_sharpe,
            "Skewness": skew,
            "Kurtosis": kurtosis,
            "Observations": n,
            "Documented trials": n_trials,
            "Trial Sharpe stdev (annualized)": np.sqrt(sharpe_variance)
            * np.sqrt(252.0),
            "Expected max Sharpe under null (annualized)": expected_max
            * np.sqrt(252.0),
            "PSR vs 0": psr(0.0),
            "Deflated Sharpe (PSR vs expected max)": psr(expected_max),
        }
    )
    deflated.to_csv(out_dir / "deflated_sharpe.csv")
    print(f"\n=== Probabilistic / deflated Sharpe (trials from {sweep_path})")
    print(deflated.to_string(float_format=lambda value: f"{value:.4f}"))


def report_results(
    observed_returns: pd.DataFrame,
    observed_rf: pd.Series,
    draws: pd.DataFrame,
    out_dir: Path,
    mean_block: int,
) -> None:
    """Write the same inference tables as ``statistical_inference.py``."""
    labels = list(PORTFOLIOS.values())
    observed = {label: observed_returns[label].to_numpy() for label in labels}
    rf = observed_rf.to_numpy()

    definitions = pd.DataFrame(
        {
            label: {
                "Geometric (paper)": geometric_sharpe(observed[label], rf),
                "Arithmetic (conventional)": arithmetic_sharpe(observed[label], rf),
                "Volatility": observed_returns[label].std(ddof=1) * np.sqrt(252.0),
            }
            for label in labels
        }
    ).T
    definitions.to_csv(out_dir / "sharpe_definitions.csv")
    print("\n=== Sharpe ratio definitions")
    print(definitions.to_string(float_format=lambda value: f"{value:.3f}"))

    rows = {}
    for label in labels:
        point = metrics_for_path(observed[label], rf)
        portfolio_draws = draws.loc[draws["portfolio"] == label]
        entry = {}
        for key in METRIC_KEYS:
            low, high = np.percentile(portfolio_draws[key], [2.5, 97.5])
            entry[key] = point[key]
            entry[f"{key}_lo"] = low
            entry[f"{key}_hi"] = high
        rows[label] = entry
    bootstrap = pd.DataFrame(rows).T
    bootstrap.to_csv(out_dir / "bootstrap_metrics.csv")
    print(f"\n=== End-to-end stationary bootstrap 95% CIs (mean block {mean_block}d)")
    for label in labels:
        entry = rows[label]
        print(
            f"{label:<18} CAGR {entry['cagr']:6.2%} "
            f"[{entry['cagr_lo']:6.2%},{entry['cagr_hi']:6.2%}]   "
            f"Sharpe(geo) {entry['geo']:.2f} "
            f"[{entry['geo_lo']:.2f},{entry['geo_hi']:.2f}]   "
            f"maxDD {entry['maxdd']:6.2%} "
            f"[{entry['maxdd_lo']:6.2%},{entry['maxdd_hi']:6.2%}]"
        )

    wide_draws = {
        key: draws.pivot(index="replication", columns="portfolio", values=key)
        for key in ("geo", "arith")
    }
    difference_rows = {}
    for label in labels:
        if label == "Markowitz":
            continue
        for key, function in (
            ("geo", geometric_sharpe),
            ("arith", arithmetic_sharpe),
        ):
            differences = wide_draws[key]["Markowitz"] - wide_draws[key][label]
            low, high = np.percentile(differences, [2.5, 97.5])
            difference_rows[(label, key)] = {
                "difference": function(observed["Markowitz"], rf)
                - function(observed[label], rf),
                "mean_difference": float(differences.mean()),
                "lo": low,
                "hi": high,
                "p_le_0": float((differences <= 0.0).mean()),
            }
    differences = pd.DataFrame(difference_rows).T
    differences.index.names = ["Portfolio", "Definition"]
    differences.to_csv(out_dir / "sharpe_differences.csv")
    print("\n=== Sharpe differences, Markowitz minus each portfolio")
    print(differences.to_string(float_format=lambda value: f"{value:.3f}"))

    subperiod_rows = {}
    for period, (start, end) in SUBPERIODS.items():
        window = observed_returns.loc[start:end]
        window_rf = observed_rf.loc[window.index].to_numpy()
        for label in labels:
            path = window[label].to_numpy()
            subperiod_rows[(period, label)] = {
                "Return": cagr(path),
                "Volatility": path.std(ddof=1) * np.sqrt(252.0),
                "Sharpe (geo)": geometric_sharpe(path, window_rf),
                "Sharpe (arith)": arithmetic_sharpe(path, window_rf),
                "Max Drawdown": max_drawdown(path),
            }
    subperiods = pd.DataFrame(subperiod_rows).T
    subperiods.index.names = ["Period", "Portfolio"]
    subperiods.to_csv(out_dir / "subperiods.csv")
    print("\n=== Subperiod Sharpe (geometric)")
    subperiod_sharpes = (
        subperiods["Sharpe (geo)"]
        .rename("value")
        .reset_index()
        .pivot_table(index="Period", columns="Portfolio", values="value")
        .reindex(index=list(SUBPERIODS), columns=labels)
    )
    print(subperiod_sharpes.to_string(float_format=lambda value: f"{value:.2f}"))

    report_deflated_sharpe(observed_returns, observed_rf, out_dir)


def parse_args() -> argparse.Namespace:
    """Parse command-line controls for the expensive bootstrap run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--mean-block", type=int, default=MEAN_BLOCK)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run end-to-end bootstrap inference and write all report tables."""
    args = parse_args()
    if args.n_boot <= 0 or args.mean_block <= 0 or args.seed < 0:
        raise ValueError(
            "Replications and mean block must be positive; seed must be nonnegative."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    observed_returns, observed_rf = load_observed_returns()
    inputs = load_bootstrap_inputs()
    draws = run_bootstrap(
        inputs=inputs,
        n_boot=args.n_boot,
        mean_block=args.mean_block,
        seed=args.seed,
        checkpoint_path=args.output_dir / "bootstrap_draws.csv",
        resume=args.resume,
    )
    report_results(
        observed_returns,
        observed_rf,
        draws,
        args.output_dir,
        args.mean_block,
    )


if __name__ == "__main__":
    main()
