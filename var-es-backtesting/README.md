# Quant Risk Analytics

## 1. Project Overview
This project builds a practical market risk engine for a multi-asset portfolio, focused on:
- Value at Risk (VaR) and Expected Shortfall (ES),
- distribution diagnostics and tail-risk modeling,
- model validation with rolling backtesting,
- risk-managed strategy simulation based on forecasted risk.

The implementation is written in Python and uses historical market data from yfinance.

## 2. Current Project Phase (Implemented)
The current implementation in [main.py](main.py) includes:
- downloading and storing historical market data to CSV files,
- building an equally weighted portfolio basket,
- time-axis normalization to a common timezone convention (America/New_York),
- computing daily log returns for assets and the portfolio,
- generating portfolio diagnostics and visual outputs:
  - daily portfolio returns,
  - return distribution histogram,
  - comparison with normal density N(0,1),
  - correlation heatmap,
- distribution diagnostics:
  - skewness,
  - kurtosis,
  - Jarque-Bera normality test,
- risk metrics:
  - Historical VaR,
  - Gaussian (variance-covariance) VaR,
  - t-Student VaR with dynamic parameter fitting,
  - Expected Shortfall (including t-Student ES in walk-forward),
- walk-forward backtesting (rolling window):
  - 252-day estimation window,
  - 500-day validation horizon,
  - exception counting,
  - Kupiec POF test for model calibration,
- dynamic risk management strategy:
  - benchmark: buy-and-hold,
  - risk-managed portfolio: 50% exposure reduction when t-VaR(99%) exceeds threshold,
  - equity curve and drawdown comparison,
  - performance summary (Total Return, Annualized Return, Maximum Drawdown).

## 3. Current Status Snapshot
- [x] Historical VaR
- [x] Gaussian VaR
- [x] Dynamic t-Student VaR
- [x] Expected Shortfall
- [x] Walk-forward backtesting
- [x] Kupiec POF validation
- [x] Risk-managed strategy and drawdown analytics
- [ ] Monte Carlo VaR
- [ ] Stress-testing scenarios
- [ ] Liquidity-adjusted VaR (LVaR)

## 4. Repository Structure
- [main.py](main.py): main analytics, backtesting, and strategy script.
- [data](data): local historical CSV data cache.

Generated outputs (examples):
- 01_portfolio_distribution.html
- 02_correlation_matrix.png
- 03_walkforward_var_es_95.png
- 03_walkforward_var_es_99.png
- 04_strategy_comparison.html

## 5. How to Run
1. Install dependencies:
   - pip install yfinance pandas numpy scipy plotly matplotlib seaborn
2. Run the project:
   - python main.py
3. You will get:
   - saved visual reports (HTML/PNG),
   - distribution statistics,
   - VaR/ES values,
   - backtesting diagnostics and Kupiec test results,
   - strategy comparison metrics.

## 6. Research and CV Keywords
- Value at Risk (Historical, Gaussian, Student-t)
- Expected Shortfall (ES)
- Tail Risk Modeling
- Walk-Forward Backtesting
- Kupiec POF Test
- Portfolio Risk Analytics
- Drawdown Analysis
- Dynamic Risk Management

## 7. Next Implementation Steps
1. Add Monte Carlo VaR and compare all four methods in a single table/plot.
2. Implement stress-test scenarios (equity shock, rates/FX shock, correlated stress).
3. Add liquidity-adjusted VaR (bid-ask and liquidation cost impact).
4. Refactor into modules (data loading, models, backtesting, strategy) for cleaner scaling.
