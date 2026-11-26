# Egypt Multi-Asset AI Portfolio Optimization System: Technical Documentation

Welcome to the definitive system-wide technical documentation for the **Egypt Multi-Asset AI Portfolio Optimization System**. This project is a production-grade, institutionally-controlled quantitative asset allocation engine tailored for the Egyptian financial market. It coordinates a multi-layered structure combining **Strategic Asset Allocation (SAA)**, **Tactical Asset Allocation (TAA)**, and **Inflation-Aware Layer Fusion** into a unified, high-fidelity React dashboard resembling an **Interactive Brokers (IBKR) Portal**.

---

## 1. System Architecture Overview

The system operates across two main codebases:
1. **The Core Quantitative & AI Engine** (`Egypt-Multi-Asset-AI-Portfolio-Optimization-System`): A Python-based backend that orchestrates data imputation, expected return forecasting, portfolio optimization, Monte Carlo risk engines, and chronological backtesting.
2. **The Interactive Platform** (`interactive-platform`): A Next.js/React frontend built with HSL CSS and Tailwind integration, featuring real-time sliders, charting modules, and historical/tactical simulations.

### High-Level Architectural Flow

```mermaid
graph TD
    %% Backend Flow
    subgraph Backend [Quantitative Engine - Python FastAPI]
        A[Data Ingestion: Raw CSVs] --> B[EM Imputation & Panel Completion]
        B --> C1[Strategic Sleeve: CMA, MVO, Sharpe Tangency]
        B --> C2[Tactical Sleeve: ML Classifiers & Momentum]
        B --> C3[Inflation Context: CPI Feed & Real-Yield Classification]
        
        C1 & C2 & C3 --> D[Layer Fusion: 9-Cell Decision Matrix & Vol Target Tilt]
        D --> E[Chronological Walk-Forward Backtester]
        E --> F[API Service & JSON Report Publisher]
    end

    %% Frontend Flow
    subgraph Frontend [Interactive Platform - Next.js / React]
        F --> G[fetchLatestReport / api.ts]
        G --> H[IBKR Dashboard Shell]
        
        H --> I1[Performance Tab: Historical Replays & Drawdowns]
        H --> I2[Strategic Tab: Frontier Charts, Correlation & Sliders]
        H --> I3[Tactical Tab: Trader Simulator & ML Evaluations]
        
        I2 --> J[Dynamic Slide Mixer: Recomputes Return, Vol & Replays Backtest on the fly]
    end

    style Backend fill:#f5f7fa,stroke:#0f4c9e,stroke-width:2px;
    style Frontend fill:#f0f9ff,stroke:#0d7a3e,stroke-width:2px;
```

---

## 2. Quantitative Core & Architecture

The backend pipeline orchestrates the data assembly, financial models, and strategic optimization. All core operational configurations are centralized in [settings.py](file:///Users/yabi/Desktop/Egypt-Multi-Asset-AI-Portfolio-Optimization-System/src/config/settings.py).

### 2.1 The Investable Universe
The system supports 5 core asset classes specific to the Egyptian market:
* **EGX30** (`EGX30`): Large-cap Egyptian equities.
* **EGX100** (`EGX100`): Broad/mid-cap Egyptian equities.
* **Gold** (`Gold`): Local physical gold proxy (a critical inflation hedge in Egypt).
* **TBills** (`TBills`): 91-day Egyptian Treasury Bills (holding period returns derived from piecewise CBE yields).
* **EgyptiansRealEstateFund** (`EgyptiansRealEstateFund`): Real estate and REIT sleeve.
* *(Optional)* **USDEGP Sleeve** (`USDEGP`): Synthesized USD currency hedge sleeve (can be enabled via `INCLUDE_USDEGP_IN_UNIVERSE = True`).

### 2.2 Data Ingestion & Imputation Safeguards
Real-world Egyptian financial data is staggered and prone to missing periods (e.g., EGX100 starting later or physical gold and REITs having structural data gaps).
* **EM (Expectation-Maximization) Panel Imputer**: Reconstructs the joint history of staggered asset returns so the covariance matrix does not suffer from strict overlap truncations.
* **Imputation Shrinkage**: Inside `build_capital_market_assumptions()`, if an asset's imputed percentage exceeds `IMPUTED_FRACTION_SHRINK_THRESHOLD` (35%), its expected return is shrunken toward the cross-sectional mean of the fully observed assets. This prevents synthetic/imputed data from generating exaggerated return predictions.
* **T-Bill Yield Schedule**: Piecewise-constant annual T-Bill yields are mapped from Central Bank of Egypt weekly auctions. They are dynamically converted to holding-period daily returns inside `data.loaders`.

### 2.3 Strategic Asset Allocation (SAA)
Coordinates the long-term target weight construction:
1. **Forecasts**: Generates asset expected returns using a combination of regression models (Ridge, Support Vector Regressors, Random Forests).
2. **Capital Market Assumptions (CMA)**: Computes the covariance matrix using **Ledoit-Wolf shrinkage** to reduce sample noise and blends historical returns with model forecasts.
3. **Optimizations**:
   * **Optimal (Tangency Portfolio)**: A long-only maximum Sharpe portfolio on the mean-variance efficient frontier. It is unconstrained by advisory bounds.
   * **Target Volatility Portfolios**: Other profiles (if defined) solve for the exact point on the Markowitz frontier matching the target volatility (e.g. `target_vol = 15%`), respecting profile-level bounds (`PROFILE_BOUNDS`) and joint equity caps (`EGX_EQUITY_CAP` = 65% for EGX30+EGX100).
4. **Monte Carlo Simulations**:
   * Simulates **5000** asset price paths over a **252-day** trading horizon.
   * Employs both **Parametric (Student-t)** and **Block-Bootstrap** algorithms.
   * Outputs risk diagnostics including target breach probability, Value at Risk (VaR), and expected maximum drawdowns.

---

## 3. Tactical Engine & Classifier Sleeve

The tactical overlay (`src/tactical/`) is designed for short-horizon risk tuning. It determines whether to tilt equities up (risk-on) or down (risk-off).

### 3.1 Market Regime & Classifier Stack
* **Ensemble Classifiers**: Combines predictions from **Logistic Regression**, **Support Vector Machines (SVM)**, and **XGBoost Ensembles** to generate Buy (+1), Hold (0), or Sell (-1) signals on the EGX30.
* **Technicals Layer**: Evaluates 14-day RSI, short-term price momentum, rolling historical volatilities, and EMA crossovers.
* **Model Risk Safeguards**:
  * **Class Imbalance Fallback**: Adjusts decision thresholds or falls back if training windows exhibit massive class biases.
  * **Ensemble Disagreement Dampener**: Reduces signal weight or sizes if classifiers disagree.
  * **Panel-QA Confidence Scaling**: Adjusts tactical conviction based on data quality markers without mutating raw inputs.

### 3.2 Strict Anti-Leakage Backtesting Protocol
To ensure academic and institutional audit compliance, the backtester utilizes a **chronological walk-forward** structure:
* **Train / Test Windows**:
  $$\text{Training Window} = [\text{Inception}, \text{Rebalance Date} - 1]$$
  $$\text{Testing Window} = (\text{Rebalance Date}, \text{Next Rebalance Date}]$$
* **Chronological Separation**: Strategic covariance matrices and tactical classifiers are fully retrained at each quarterly rebalance date using *only* data available prior to that date.
* **Verification Checks**: Every JSON output persists `leakage_checks` verifying `train_end < test_start` assertions to guarantee zero forward-looking data leakage.

---

## 4. Inflation-Aware Layer Fusion

The strategic and tactical sleeves are fused in `src/portfolio/layer_interaction.py` via a two-step process:

### 4.1 9-Cell Decision Matrix
Based on the **Strategic Bias** (determined by whether the SAA has allocated more to equities or safe-havens) and the **Tactical ML Signal**, the engine selects an institutional action narrative and baseline confidence score:

| Strategic Bias | Tactical Signal | Fused Action Narrative | Base Confidence |
| :--- | :---: | :--- | :---: |
| **Bullish** | `+1` (Buy) | High-conviction long allocation; deploy fully on schedule. | 92% |
| **Bullish** | `0` (Hold) | Hold strategic equity; await tactical confirmation. | 65% |
| **Bullish** | `-1` (Sell) | Strategic long with tactical hedge: trim equity, add Gold. | 62% |
| **Defensive** | `+1` (Buy) | Counter-trend bounce; small risk-on overlay only. | 45% |
| **Defensive** | `0` (Hold) | Stay defensive; maintain T-Bills/Gold weight. | 70% |
| **Defensive** | `-1` (Sell) | Strong protection mode; maximize T-Bills and Gold. | 88% |
| **Neutral** | `+1` (Buy) | Tactical long overlay on neutral macro; size modestly. | 60% |
| **Neutral** | `0` (Hold) | Wait for clearer setup; rebalance to profile target. | 55% |
| **Neutral** | `-1` (Sell) | Tactical de-risk on neutral macro; add T-Bills. | 65% |

### 4.2 Real-Yield Adjustments
1. **Regime Multipliers**: Applied component-wise to the calculated tactical tilt based on Egyptian consumer price index (CPI) regimes:
   * `rising` or `high` inflation regimes amplify the tilt toward **Gold** (up to 1.50x) and compress tilts toward **TBills** (down to 0.50x).
2. **Negative Real-Yield Lock**: If the Egyptian 91-day T-Bill yield is lower than annual YoY CPI (negative real interest rate), the engine activates a hard override that **completely forces T-Bill tilts to be non-positive ($\le 0$)**.
3. **Net-Zero Rebalancing**: The tactical tilt is scaled and re-balanced so that the sum of tilts is exactly **net-zero**, maintaining the overall strategic budget.

---

## 5. API & Orchestration Layer

The backend exposes a highly performant **FastAPI** server (`api_server.py`) operating on port `8787`.

### Endpoints
* **`GET /health`**: Health monitor returning `{"status": "ok"}`.
* **`GET /api/report/latest`**: Fetches the cached JSON report containing `run_metadata`, `institutional_risk_limits`, `drift_assessment`, strategic allocations, tactical signals, and backtest results. Falls back to a local `mockData.json` if no run has occurred.
* **`POST /api/report/run`**: Triggers a live execution of the quantitative pipeline.
* **`POST /api/report/run-and-save`**: Runs the live pipeline and saves the resulting payload to `outputs/intelligence_report.json`. Features an overlay guard to prevent backtest telemetry from being wiped if run with `include_backtest: false`.

---

## 6. Interactive Platform (Frontend Dashboard)

The frontend is a state-of-the-art Next.js application tailored to simulate a professional trading platform.

### 6.1 Layout & Navigation Shell
* **IbkrShell**: Encapsulates the dark-themed dashboard containing system status, API connection indicator, global profile selector buttons, and the three analytics tabs.
* **UniverseStrip**: Displays current ticker levels, data provenance (`raw`, `imputed`), and quality flags.

### 6.2 Tab 1: Performance (Ex-Post Validation)
* **Historical Performance Replay**: Renders cumulative returns of the optimized portfolio vs standard indices (`EGX30`, `TBills`, `SP500`, and the `60/40 Policy Benchmark`) using responsive Apex/Recharts elements.
* **Underwater Drawdown Chart**: Tracks trailing drawdown depths to prove that the SAA/TAA engine limits structural capital loss.
* **Key Portfolio Stats**: Focuses on annualized return, standard deviation, Sharpe ratio, max drawdown, and beta.

### 6.3 Tab 2: Strategic (Ex-Ante Portfolio Design & Sliders)
* **Interactive Weight Mixer**: Includes individual sliders for each of the five assets. Users can manually shift asset weight percentages (which dynamically auto-corrects other sliders to sum to 100%).
* **Real-time Re-Calculation (Ledoit-Wolf & Frontier)**: 
  * The frontend imports custom analytics (`lib/portfolioAnalytics.ts`) and custom backtests (`lib/customBacktest.ts`).
  * Moving a slider triggers an **immediate recalculation** of ex-ante portfolio metrics:
    $$\text{Expected Portfolio Return} = w^T \mu$$
    $$\text{Expected Portfolio Volatility} = \sqrt{w^T \Sigma w}$$
    $$\text{Sharpe Ratio} = \frac{w^T \mu - R_f}{\sqrt{w^T \Sigma w}}$$
  * Plot indicators immediately update on the **Markowitz Efficient Frontier Chart** and the **Correlation Heatmap**.
  * Dynamically triggers a **historical transaction-cost backtest simulation** of that specific custom weight mix across the entire historical sequence, overlaying the custom mix return line directly on the charts!

### 6.4 Tab 3: Tactical (Simulation & Classifier Audit)
* **Trader Simulator**: An interactive environment where students or portfolio managers can select an asset and manually adjust RSI, Short-Term Momentum, and Volatility sliders. Clicking "Run Prediction" runs the simulated XGBoost/SVM model rules in real-time, outputting a tactical trade signal and detailed rationale.
* **Classifier Evaluation**: Renders the out-of-sample confusion matrix, accuracy, precision, recall, and F1 scores, satisfying rigorous validation.
* **Fusion Card**: Details the fused active directive (e.g., "Strategic long with tactical hedge") and displays absolute tilt magnitudes in a bar chart.

---

## 7. Operations & Execution Guide

### 7.1 Prerequisite Installations
Ensure Python 3.10+ and Node.js 18+ are installed.

```bash
# Clone and navigate to the backend
cd /Users/yabi/Desktop/Egypt-Multi-Asset-AI-Portfolio-Optimization-System
pip install -r requirements.txt

# Navigate to the frontend
cd /Users/yabi/Desktop/interactive-platform
npm install
```

### 7.2 Booting the System

```bash
# Terminal 1: Start the Python FastAPI backend
cd /Users/yabi/Desktop/Egypt-Multi-Asset-AI-Portfolio-Optimization-System
python api_server.py

# Terminal 2: Start the Next.js frontend development server
cd /Users/yabi/Desktop/interactive-platform
npm run dev
```

The system will be fully interactive:
* **FastAPI Server**: `http://127.0.0.1:8787`
* **Frontend Web Application**: `http://localhost:3000` (or the terminal specified port)

### 7.3 Quantitative Diagnostic Commands

```bash
# Run the pipeline from the command line (saves report + generates image files)
python3 -m src.main --out outputs/intelligence_report.json --plots-dir outputs/plots

# Execute institutional quant validation checks
python3 scripts/validate_quant.py
python3 scripts/independent_validation.py
```

---

## 8. Summary of Institutional Controls & Compliance

The following quantitative measures protect the model's reliability:
1. **Model Drift Monitoring**: Compares tail statistics (504 days) against a historical baseline (`config/drift_baseline.json`) to issue alerts when covariance structures shift.
2. **Methodology Audits**: Maintained via automated validators to guarantee that no asset under-allocates below the positive boundary limits.
3. **No-Skill Safeguards**: Blocks execution or dampens signal overlays if walk-forward out-of-sample F1 scores fall below random-chance boundaries.
