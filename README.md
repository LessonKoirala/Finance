# Quantitative Analysis of AAPL: EDA to Game Theory

A comprehensive quantitative finance project analysing 1,256 trading days of Apple (AAPL) stock data (April 2021 to April 2026). Covers exploratory data analysis, advanced mathematical analysis, predictive modelling, reinforcement learning and game theory.

## Key Findings

- 96.7% of daily price movement is noise; the signal is 30x smaller than the randomness
- Extreme 5-sigma events occur 2,780x more often than normal distributions predict
- Only 1.46% of daily uncertainty is reducible from historical data (information theory)
- A 5-parameter GJR-GARCH outperformed all ML models for volatility prediction
- No ML model (Random Forest, XGBoost, neural network) beat a coin flip for direction prediction
- HMM regime detection achieved zero 99% VaR breaches on 251 days of unseen data
- Best active strategy (Generous Tit-for-Tat) captured 63% of market return while managing downside

## Notebooks

### 1. `Finance_EDA.ipynb` -- Exploratory Data Analysis
- Data quality and descriptive statistics
- Price, volume and candlestick analysis
- Returns analysis (simple, log, cumulative, multi-period)
- Distribution analysis and normality testing (Jarque-Bera, Shapiro-Wilk, K-squared)
- Volatility deep dive (Historical, EWMA, Parkinson, Garman-Klass)
- Volatility clustering and autocorrelation (ACF, PACF, Ljung-Box)
- Stylised facts (leverage effect, volume-volatility correlation)
- Risk metrics (VaR, CVaR, max drawdown, Sharpe, Sortino, Calmar)
- Stationarity testing (ADF, KPSS)
- Seasonality and calendar effects
- Technical indicators (SMA, Bollinger, RSI, MACD, ATR)
- Volume analysis and OBV
- Regime detection
- Tail risk and extreme events
- Correlation structure and lagged relationships

### 2. `analysis.ipynb` -- Advanced Mathematical Analysis
- Signal-to-noise ratio analysis
- Distribution fitting (Normal, Student's t, Laplace, Cauchy) with AIC/BIC
- Kernel Density Estimation
- Time series decomposition (trend, seasonality, residuals)
- Rate of change across timescales (daily to yearly)
- Probability and Markov transition analysis
- Cumulative pattern analysis (1-step to 5-step)
- Full history Bayesian prediction
- ARIMA structure and model comparison
- GARCH(1,1) modelling with volatility half-life
- Granger causality testing
- Regime clustering (K-Means, 2D/3D/5D)
- Hurst exponent and variance ratio test
- Frequency domain analysis (Fourier, PSD, power law)
- CAPM (beta, alpha, rolling beta, Treynor, Information Ratio)
- Monte Carlo simulation (GBM, t-distribution, GARCH+t)
- Game theory position sizing (Kelly criterion, minimax)
- Information theory (Shannon entropy, conditional entropy, mutual information, sample entropy, KL divergence, Lyapunov exponent)

### 3. `modelling.ipynb` -- Predictive Models
- GARCH variants (GARCH, EGARCH, GJR-GARCH, TGARCH) with AIC comparison
- Rolling out-of-sample volatility forecasting (parallelised with joblib)
- Forecast evaluation (confidence interval coverage, VaR backtesting, Mincer-Zarnowitz regression)
- Hidden Markov Model (2-state regime detection)
- Dynamic VaR/CVaR (static vs GARCH vs regime-switching)
- Machine learning (Random Forest, XGBoost, MLP neural network)
- Feature engineering (27 technical features)
- Backtesting framework with transaction costs
- Regime-switching Monte Carlo simulation

### 4. `simulation.ipynb` -- RL and Game Theory
- Scenario generator (normal, stressed, prolonged crisis, black swan)
- RL environment with asymmetric reward function
- Q-Learning agent (v1 and v2 with improved reward shaping)
- Adversarial training on 4,000 simulated episodes
- Backtest on unseen real data
- Minimax game theory agent with payoff matrix
- Game theory strategies (Tit-for-Tat, Generous TfT, Pavlov, Tit-for-Two-Tats)
- Head-to-head comparison of all strategies

### 5. `report.ipynb` -- Complete Report
- Executive summary with key visualisations
- Data storytelling narrative
- Key numbers table (20+ metrics)
- Tool selection guide
- Conclusions and next steps

## Results Summary

| Metric | Value |
|---|---|
| Total Return (5yr) | +103.78% |
| Annualised Return | 14.29% |
| Annualised Volatility | 27.35% |
| Max Drawdown | -33.36% |
| Signal-to-Noise Ratio | 0.033 |
| Best Distribution Fit | Student's t (df=3.78) |
| GARCH Volatility Half-life | 31 days |
| Market Beta | 1.21 |
| Knowable Information | 1.46% |
| Best ML Direction Accuracy | 50.4% (baseline: 53.6%) |
| Best Vol Predictor Correlation | 0.26 (TGARCH) |
| Best Active Strategy | +62% (Generous TfT) |

## Tech Stack

Python, yfinance, pandas, numpy, scipy, statsmodels, scikit-learn, arch, hmmlearn, matplotlib, seaborn, joblib

## What Comes Next

- `stochastic.ipynb` -- Stochastic calculus from Brownian motion to Black-Scholes, applied to AAPL
- Portfolio optimisation across multiple assets
- Options pricing and Greeks computation
- Reinforcement learning with improved reward shaping