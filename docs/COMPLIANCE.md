# Compliance Notes

## Scope

This system is a **research and academic portfolio intelligence engine** for the Egyptian market. It is designed to produce auditable allocations, risk diagnostics, and signal generation outputs for academic and research purposes.

> **Important**: This system does not constitute regulated investment advice. Pre-trade enterprise limits (custodian mandates, liquidity constraints, regulatory position limits) are out of scope and must be managed externally by any practitioner deploying these signals.

## Model Risk

| Control | Implementation |
|---------|---------------|
| Look-ahead bias prevention | Walk-forward CV with purge gap; backtest leakage checks |
| Overfitting mitigation | Regularized models (Ridge alpha=0.5, RF min_samples_leaf=12), time-ordered folds |
| No-skill detection | Tactical No-Skill guard (ensemble F1 < 0.34 → neutral signal) |
| Data quality | Imputation fraction tracking; stale series and zero-return flags |
| Reproducibility | Random seed pinned (RANDOM_SEED=7), version metadata in every report |

## Portfolio Constraints

The **Optimal** profile is an unconstrained tangency portfolio. `PROFILE_BOUNDS` and `EGX_EQUITY_CAP` are advisory for this profile and are logged as diagnostics — not enforced. Any practitioner applying mandate constraints should use a constrained optimizer variant and reference `PROFILE_BOUNDS` in `src/config/settings.py`.

## Data Provenance

All input data is sourced from:
- **EGX30, EGX100**: Egyptian Exchange historical price data.
- **Gold**: EGP-denominated gold price (Cairo spot).
- **T-Bills**: Reconstructed from CBE policy rate announcements.
- **Egyptians Real Estate Fund**: Exchange-listed REIT NAV data (sparse; 63% of values imputed).
- **FX (USD/EGP)**: Synthetic reconstruction from CBE devaluation events.
- **CPI**: Egypt YoY headline CPI from CAPMAS/CBE releases.

## Limitations

1. **EgyptiansRealEstateFund**: 63% of observations are imputed due to sparse trading. ML predictions for this asset default to low confidence (0.05). Portfolio weight is held near zero in the tangency solution.
2. **EGX30 end date**: EGX30 data currently runs to April 2026 only; the panel completion fills forward to match other assets.
3. **S&P 500 benchmark**: Requires `yfinance` to be installed and an active internet connection. Omitted gracefully if unavailable.
4. **Short backtest window**: The backtest evaluation window spans only 6 months (Jan–Jun 2026) due to data availability. Walk-forward OOS Sharpe ratios over this window should be interpreted with caution.

## Audit Trail

Every run of `python3 -m src.main` appends the following to `outputs/intelligence_report.json`:
- `metadata.run_metadata`: UTC timestamp, Python version, NumPy and scikit-learn versions, random seed.
- `metadata.drift_assessment`: Distribution drift vs `config/drift_baseline.json` (if present).
- `backtest.leakage_checks`: Explicit `train_end < test_start` assertions for each backtest segment.
