# Methodology

## 1. Data Pipeline

All return series are sourced from local CSV files in `data/final_data/` and `cleaned_data/`. The pipeline applies the following transformations in order:

1. **Loading** — Each asset is loaded by `src/data/loaders.py`. Dates are parsed and index is set to a DatetimeIndex.
2. **Feature Engineering** — Technical indicators (RSI, MACD, Bollinger Bands, momentum, volatility ratios) are computed per-asset using rolling windows. Cross-asset features (EGX-Gold spread, T-bill carry) are appended.
3. **EM Imputation** — A panel EM algorithm (`src/data/imputer.py`) fills trading-day gaps caused by misaligned exchange calendars. Imputed fractions are published in `intelligence_report.json`.
4. **Winsorization** — Returns are winsorized at the 30th percentile of absolute values to dampen fat-tail outliers.
5. **Macro Feeds** — T-bill yield is reconstructed from CBE policy rate announcements (`src/data/macro_feeds.py`). CPI (Egypt YoY) and FX (USD/EGP) are synthetically generated from known policy events.

## 2. Strategic Layer

### 2.1 Expected Return Forecasting

For each asset, three regression models (Ridge, Random Forest, SVR) are evaluated using **8-fold time-series walk-forward cross-validation** with a minimum training window of 126 trading days and a minimum fold size of 30 days. The target variable is the **10-day forward cumulative return**. The best model (by composite score = 0.4×directional_accuracy + 0.3×mae_skill + 0.3×r2_score) is selected per asset.

### 2.2 Capital Market Assumptions

The `build_capital_market_assumptions` function (in `src/strategic/optimization/efficient_frontier.py`) blends ML-forecast expected returns with historical sample returns using a **Ledoit-Wolf shrinkage** covariance estimator. The blend weight is scaled by the imputed fraction of each asset — heavily imputed series are shrunk more toward the historical mean.

### 2.3 Portfolio Optimization

The **Optimal Profile** is the unconstrained long-only **tangency portfolio** (maximum Sharpe) on the mean-variance efficient frontier, computed with `scipy.optimize.minimize`. This matches the `maximum_sharpe` reference point in the frontier diagnostics output.

### 2.4 Monte Carlo Simulation

Two simulations are run per profile:
- **Parametric (Student-t)**: 5,000 paths, fitted degrees-of-freedom, 252-day horizon.
- **Block Bootstrap**: 5,000 paths drawn from overlapping 21-day blocks of historical returns, 252-day horizon.

Both report expected CAGR, percentile bands (5th, 25th, 75th, 95th), downside probability, VaR, CVaR, and expected maximum drawdown.

## 3. Tactical Layer

### 3.1 Target Variable

The 5-day cumulative forward return is thresholded at ±1.5% to generate a ternary label: −1 (bearish), 0 (neutral), +1 (bullish).

### 3.2 Feature Set

Eight features are used: `return_lag1`, `mom_5d`, `mom_21d`, `vol_ratio_10_63`, `macd_norm`, `gold_egx_spread_5d`, `tbill_carry_daily`, `fx_mom_5d`. All are lagged to avoid look-ahead bias.

### 3.3 Walk-forward CV

5-fold time-ordered cross-validation with 120-day minimum training, 30-day minimum test, and a 7-day purge gap between train and test to prevent leakage from autocorrelated labels.

### 3.4 Ensemble

Three models (Logistic Regression, SVM RBF, Random Forest) are trained. An ensemble weighted by each model's walk-forward F1 score produces probability estimates. A **No-Skill guard** forces signal=0 when ensemble weighted F1 < 0.34 (marginally above the 0.333 random baseline for 3-class classification).

### 3.5 Confidence Dampeners

- **Fold F1 instability**: if max fold F1 std > 0.10, confidence is reduced.
- **Calibration error**: if mean absolute confidence error > 0.28, confidence is further reduced.
- **Ensemble disagreement**: if models disagree on the predicted class, confidence is reduced.

## 4. Backtest

Walk-forward backtesting evaluates out-of-sample portfolio performance over the period **2026-01-01 to 2026-06-15** using historical weights recomputed at each quarterly rebalance date. Transaction costs are applied at **12 bps per rebalance**. Anti-leakage checks assert `train_end < test_start` for every segment and are published in the output JSON.

## 5. Risk Controls

- **Volatility targeting**: Position sizes are scaled when realized volatility breaches the target by more than 25%.
- **Drawdown gating**: Risk budget is reduced when trailing drawdown breaches the profile's tolerance.
- **Stress tests**: Equity selloff (−20%), EGP devaluation shock, and interest rate spike scenarios are evaluated against the portfolio at each run.
- **Constraint diagnostics**: Per-asset weight bounds (`PROFILE_BOUNDS`) and joint equity cap (`EGX_EQUITY_CAP`) are checked post-optimization and reported.

## 6. Data Provenance & Audit Trail

Each `intelligence_report.json` embeds:
- UTC timestamp, Python version, NumPy version, scikit-learn version, random seed used.
- Per-asset provenance: source type (`raw`, `synthetic_feed`, `mostly_imputed`), imputation fraction, quality flags.
- Drift assessment vs a committed baseline snapshot (when `config/drift_baseline.json` exists).
