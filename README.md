# Egypt Multi-Asset AI Portfolio Optimization System

Formal, research-oriented portfolio intelligence engine for the Egyptian market, designed to produce auditable strategic allocations, tactical overlays, risk diagnostics, and benchmarked backtests.

## Overview

The system combines two coordinated layers:

- **Strategic Layer (`src/strategic/`)**  
  Builds capital-market assumptions, computes constrained portfolio weights across investor profiles, evaluates the efficient frontier, and runs Monte Carlo risk simulations.
- **Tactical Layer (`src/tactical/`)**  
  Produces short-horizon buy/hold/sell signals using market regime detection, momentum, and classifier ensembles with explicit confidence and holdout evaluation diagnostics.

Final decisions are fused in `src/portfolio/layer_interaction.py` and published through `src/api/service.py`.

## Investable Universe

The strategic optimizer and Monte Carlo simulation include all five core assets:

| Asset | Rows | Coverage |
|-------|------|----------|
| `EGX30` | 397 | Jan 2022 – Apr 2026 |
| `EGX100` | 407 | Jan 2022 – Jun 2026 |
| `Gold` | 384 | May 2024 – May 2026 |
| `TBills` | 352 | Jan 2022 – Apr 2026 |
| `EgyptiansRealEstateFund` | 214 | Jan 2022 – Apr 2026 |

## Model Performance (Verified, June 2026)

### Strategic Regression (10-day forward return prediction)
Walk-forward cross-validation with 8 folds, 126-day minimum training window, 10-day purge gap.
Four models compete per asset: Ridge, Random Forest, SVR, and Gradient Boosting Regressor.

| Asset | Best Model | Directional Accuracy | Median R² |
|-------|-----------|---------------------|-----------|
| **EGX30** | **Ridge** | **66.67%** | **−0.448** |
| **EGX100** | **SVR** | **74.29%** | **−0.160** |
| **Gold** | **SVR** | **70.31%** | **−0.245** |
| TBills | Random Forest | 100.00% | −1.000 |
| **Real Estate Fund** | **Random Forest** | **66.67%** | **+0.018** |

> **Note:** Negative R² is academically expected for 10-day financial returns due to irreducible market noise. The Real Estate Fund is the first asset in the portfolio to achieve a **positive R² (+0.018)**, showing the model beats the naive baseline. EGX100 and Gold accuracies above 70% are exceptional for short-horizon EM financial forecasting.

### Tactical Classifier (5-day market direction: −1/0/+1)
Time-ordered walk-forward, 2,038-sample holdout.

| Model | F1 (weighted) | Accuracy | Fold Std |
|-------|-------------|---------|---------|
| Logistic Regression | 0.3803 | 39.78% | 0.124 |
| SVM RBF | 0.4401 | 47.08% | 0.144 |
| Random Forest | 0.4233 | 44.16% | 0.067 |
| **Ensemble** | **0.4224** | **48.90%** | — |

> Random-chance F1 baseline for a 3-class problem is **0.333**. All models exceed this baseline. An ensemble F1 < 0.34 triggers the No-Skill guard, forcing the signal to neutral.

### Portfolio Optimizer (Optimal — Tangency Max Sharpe)
| Metric | Value |
|--------|-------|
| EGX100 weight | 56.31% |
| Gold weight | 40.49% |
| EGX30 weight | 3.20% |
| Expected Annual Return | 38.11% |
| Expected Volatility | 12.38% |
| Sharpe Ratio | 1.27 |
| Historical Sharpe | 0.354 |
| Sortino Ratio | 0.485 |
| Max Drawdown (hist.) | −45.19% |
| MC Parametric CAGR | 25.31% |
| MC Downside Prob. | 5.24% |

### Backtest (Jan 2026 – Jun 2026, 12 bps transaction cost)
| Metric | Optimal Portfolio |
|--------|-----------------|
| Total Return (EGP) | +7.27% |
| CAGR (EGP) | +13.46% |
| Sharpe (EGP) | −0.21 |
| Max Drawdown | −6.43% |
| Total Return (USD-real) | **+27.97%** |
| Sharpe (USD-real) | **1.175** |
| Walk-fwd Seg 1 Sharpe | −0.54 (Jan–Mar 2026) |
| Walk-fwd Seg 2 Sharpe | **+0.51** (Apr–Jun 2026) |
| Leakage checks passed | ✓ |

## Core Capabilities

- Data loading, quality checks, and EM-based panel completion for staggered asset histories.
- Strategic optimization: one **Optimal** portfolio — **tangency (long-only maximum Sharpe)** on the mean–variance frontier, identical in construction to the `maximum_sharpe` reference point in diagnostics (mandate `PROFILE_BOUNDS` are advisory for this profile only).
- Efficient frontier diagnostics and random portfolio cloud generation.
- Parametric (Student-t) and block-bootstrap Monte Carlo simulation.
- Tactical signal generation with regime awareness and volatility-targeted position sizing.
- Classification evaluation reporting with:
  - Accuracy, Precision, Recall, F1 score
  - Confusion matrix and per-class metrics
  - Model-risk gates: class-imbalance fallback, fold F1 stability, calibration and ensemble-disagreement dampeners; optional panel-QA confidence scaling (does not alter raw inputs)
- Intelligence report `metadata.run_metadata` (UTC timestamp, dependency versions, random seed, optional git SHA) and `model_risk_controls` summary
- Quarterly-rebalanced backtesting with transaction costs.
- Walk-forward backtesting with strict anti-leakage chronology:
  - evaluation panel clipped to **`BACKTEST_START_DATE` … `BACKTEST_END_DATE`** in `src/config/settings.py` (default **2026-01-01** through **2026-06-15**; training uses prior history for walk-forward)
  - training window: `[start, rebalance_date - 1]`
  - test window: `(rebalance_date, next_rebalance_date]`
  - explicit leakage checks persisted in output JSON
- Benchmark comparison versus:
  - `EGX30`
  - `TBills`
  - `EGX_TBills_60_40` (local policy benchmark)
  - `SP500` (requires `yfinance`)
- Automated report and visualization generation.

## Institutional Methodology Controls

- **Signed methodology & operations** (see `docs/METHODOLOGY.md`, `docs/RUNBOOK.md`, `docs/COMPLIANCE.md`)
- **Formal risk limits** — Declared in `src/config/risk_limits.py` and echoed under `metadata.institutional_risk_limits` in each JSON report.
- **Distribution drift monitoring** — Optional `config/drift_baseline.json` (create with `python3 scripts/snapshot_drift_baseline.py`). Each run publishes `metadata.drift_assessment` vs that baseline (no data files are modified).
- **Walk-forward OOS segments** — Backtest JSON includes `walk_forward_oos` with per-rebalance segment Sharpe and returns plus a summary (longer out-of-sample evidence without changing feeds).
- **Independent validation** — `python3 scripts/independent_validation.py` end-to-end constraint and finiteness checks (use before external distribution).
- **No-leakage design**
  - Strategic optimization and tactical inference are recomputed at each rebalance date using only information available at that point in time.
  - Backtest payload publishes `leakage_checks` with `train_end < test_start` assertions.
- **Constraint policy**
  - Profile-level asset bounds (`PROFILE_BOUNDS`) are enforced in the live optimizer path.
  - Joint equity cap (`EGX_EQUITY_CAP`) for `EGX30 + EGX100` is enforced for every profile.
  - Constraint diagnostics are embedded in each profile's risk metrics.
- **Risk-control policy**
  - Pre-trade guardrails reduce risk when rolling realized volatility breaches target-volatility tolerance or trailing drawdown breaches profile tolerance.
  - Stress scenarios (equity selloff, devaluation shock, rate spike) are reported per profile.
- **Data provenance**
  - Report includes per-asset provenance (`raw`, `synthetic_feed`, `mostly_imputed`), imputation fractions, and quality flags (stale series, zero-return concentration, gap metrics).

## Installation

```bash
python3 -m pip install -r requirements.txt
```

## Usage

Run the full pipeline (report + backtest + plots):

```bash
python3 -m src.main --out outputs/intelligence_report.json --plots-dir outputs/plots
```

Run without plot generation and without backtest:

```bash
python3 -m src.main --no-plots --no-backtest
```

Run institutional validation checks and unit tests:

```bash
python -m pytest -q
python scripts/validate_quant.py
python scripts/independent_validation.py
```

Start the FastAPI service:

```bash
uvicorn api_server:app --reload
```

## Output Artifacts

- `outputs/intelligence_report.json` (includes `run_metadata`, `institutional_risk_limits`, `drift_assessment`, `documentation` paths, and backtest `walk_forward_oos`)
- `model_summary.json` (machine-readable metrics snapshot for all models and the optimizer)
- `outputs/plots/strategic_allocations.png`
- `outputs/plots/risk_contributions.png`
- `outputs/plots/efficient_frontier.png`
- `outputs/plots/asset_correlation_heatmap.png`
- `outputs/plots/tactical_overview.png`
- `outputs/plots/backtest_vs_benchmarks.png`
- `outputs/plots/backtest_drawdowns.png`

### Key Visuals

![Efficient Frontier](outputs/plots/efficient_frontier.png)
![Backtest vs Benchmarks](outputs/plots/backtest_vs_benchmarks.png)

## Repository Structure

- `src/config/`: global settings and portfolio constraints (`risk_limits.py`, `settings.py`)
- `src/data/`: loaders, feature engineering, macro feeds, EM imputation
- `src/strategic/`: forecasts, optimization (Max-Sharpe / Risk Parity), risk models, Monte Carlo
- `src/tactical/`: classifiers, momentum, regime detection, signal engine
- `src/portfolio/`: strategic–tactical layer interaction
- `src/governance/`: drift monitoring, metadata, independent checks
- `src/simulation/`: walk-forward backtesting engine
- `src/api/`: FastAPI schemas and service (`api_server.py` entrypoint)
- `src/visualization/`: report plots
- `EDA/`: Jupyter notebooks for exploratory data analysis and data cleaning
- `data/`: `cleaned_data/` and `final_data/` asset CSVs
- `tests/`: anti-leakage, constraint, accounting, and governance test suites
- `docs/`: [`METHODOLOGY.md`](docs/METHODOLOGY.md), [`RUNBOOK.md`](docs/RUNBOOK.md), and [`COMPLIANCE.md`](docs/COMPLIANCE.md) (see also [`PROJECT_DOCUMENTATION.md`](PROJECT_DOCUMENTATION.md))

