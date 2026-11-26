# Runbook

## Prerequisites

```bash
python3 -m pip install -r requirements.txt
```

Python 3.10+ required. All dependencies are pinned in `requirements.txt`.

## Running the Full Pipeline

```bash
# Full pipeline: report + backtest + plots
python3 -m src.main

# Skip backtest (faster, useful for live signal checks)
python3 -m src.main --no-backtest

# Skip backtest and plots
python3 -m src.main --no-backtest --no-plots

# Custom output paths
python3 -m src.main --out outputs/intelligence_report.json --plots-dir outputs/plots
```

## Output Files

| File | Description |
|------|-------------|
| `outputs/intelligence_report.json` | Full machine-readable intelligence report |
| `model_summary.json` | Condensed metrics snapshot for all models |
| `outputs/plots/*.png` | Visualization charts |

## Validation

Run all pre-submission checks:

```bash
# Institutional documentation and config integrity checks
python3 scripts/independent_validation.py

# Quantitative sanity checks
python3 scripts/validate_quant.py
```

## Drift Monitoring

On first run (or after re-training), snapshot the current distribution baseline:

```bash
python3 scripts/snapshot_drift_baseline.py
```

This writes `config/drift_baseline.json`. Subsequent runs will compare live panel statistics against this baseline and report any distributional drift in `intelligence_report.json` under `metadata.drift_assessment`.

## Data Updates

When new data is available:

1. Place updated raw CSVs in `cleaned_data/` (e.g., `egx100.csv`, `gold_new.csv`).
2. Re-run the corresponding EDA notebook (`EDA/02_EDA_EGX100.ipynb` or `EDA/06_EDA_Gold.ipynb`) to regenerate the feature-engineered `final_data/` files.
3. Run the full pipeline: `python3 -m src.main`.

## Configuration

Key settings in `src/config/settings.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `BACKTEST_START_DATE` | 2026-01-01 | Start of backtest evaluation window |
| `BACKTEST_END_DATE` | 2026-06-15 | End of backtest evaluation window |
| `BACKTEST_TRANSACTION_COST_BPS` | 12.0 | Transaction cost per rebalance |
| `RANDOM_SEED` | 7 | Global random seed for reproducibility |
| `TRADING_DAYS` | 252 | Trading days per year |

## Troubleshooting

| Error | Solution |
|-------|---------|
| `No module named 'yfinance'` | `pip install yfinance` — needed for S&P500 benchmark download |
| `Required documentation missing` | Ensure `docs/` folder contains METHODOLOGY.md, RUNBOOK.md, COMPLIANCE.md |
| `ModuleNotFoundError: src` | Run commands from the project root directory |
| Slow run time | Use `--no-backtest --no-plots` for rapid iteration |
