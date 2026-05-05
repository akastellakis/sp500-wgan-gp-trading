# S&P 500 Price Forecasting with WGAN-GP & GARCH Trading Strategy

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## Overview

This project explores the **analysis and modeling of financial time series** on the S&P 500 index. It implements a complete pipeline — from statistical analysis of stylized empirical facts, through generative deep learning for price forecasting, to a fully backtested trading strategy with transaction costs.

The core approach combines a **Wasserstein GAN with Gradient Penalty (WGAN-GP)** using an LSTM generator for one-step-ahead price prediction, with a **GARCH volatility model** to construct a **risk-adjusted trading strategy** benchmarked against buy-and-hold.

## Key Features

- **Stylized Empirical Facts** — Statistical validation of fat tails, absence of linear autocorrelation, and volatility clustering in S&P 500 returns
- **GARCH(p,q) Volatility Modeling** — Grid search over (p,q) with residual diagnostics (Shapiro-Wilk, Ljung-Box, ARCH tests) and rolling-window volatility forecasting
- **WGAN-GP with LSTM Generator** — Two stacked LSTM layers (64 units each) with BatchNormalization, LeakyReLU, and Dropout; gradient penalty enforces 1-Lipschitz constraint
- **Transformer Generator Architecture** — Documented alternative architecture using multi-head self-attention (available for experimentation)
- **Optuna Hyperparameter Tuning** — Optional TPE-based search over 7 hyperparameters (gated behind `RUN_OPTUNA` flag)
- **Walk-Forward Validation** — 252-day sliding window with quarterly retraining (every 63 days), mimicking production deployment
- **Risk-Adjusted Trading Strategy** — Z-score position sizing from GARCH volatility, 3-day EMA signal smoothing, 10bps transaction cost modeling

## Repository Structure

```
sp500-wgan-gp-trading/
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
└── S&P500.ipynb
```

## Installation & Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/<your-username>/sp500-wgan-gp-trading.git
   cd sp500-wgan-gp-trading
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Linux/macOS
   .venv\Scripts\activate           # Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

> **Note:** The notebook uses `curl_cffi` with `verify=False` as a workaround for corporate SSL environments. If you are not behind a corporate proxy, you may remove this and use standard `yfinance` directly.

## Usage

1. Launch Jupyter:
   ```bash
   jupyter notebook notebooks/S&P500.ipynb
   ```

2. Run cells sequentially. The notebook will automatically download S&P 500 data from Yahoo Finance via `yfinance`.

3. **Optuna tuning** is disabled by default. To enable hyperparameter search, set `RUN_OPTUNA = True` in the relevant cell before running.

## Methodology

| Stage | Description |
|---|---|
| **1. Exploratory Analysis** | Log-return computation, Q-Q plots, histogram vs. Gaussian overlay |
| **2. Stylized Facts** | Fat tails, no linear autocorrelation (ACF/PACF), volatility clustering (squared-return ACF) |
| **3. GARCH Modeling** | Grid search for optimal (p,q), residual diagnostics, rolling volatility forecasts |
| **4. WGAN-GP Training** | LSTM generator + feedforward critic, gradient penalty, custom training loop with `tf.GradientTape` |
| **5. Walk-Forward Validation** | 252-day test window, retraining every 63 days, MSE/MAE/RMSE/MAPE evaluation |
| **6. Trading Strategy** | GAN expected return + GARCH volatility → z-score → position sizing → equity curve with transaction costs |

## Results

The walk-forward validation produces price forecasts evaluated with standard regression metrics, and the trading strategy is benchmarked against buy-and-hold with the following performance metrics:

| Metric | GAN+GARCH (Gross) | GAN+GARCH (Net) | Buy & Hold |
|---|---|---|---|
| Total Return | — | — | — |
| Annualized Return | — | — | — |
| Annualized Volatility | — | — | — |
| Sharpe Ratio | — | — | — |
| Max Drawdown | — | — | — |

> Run the notebook to populate these results with actual values from the backtest.

## References

1. [On-Line Portfolio Selection with Moving Average Reversion — Li & Hoi](https://arxiv.org/abs/1206.4626)
2. [Autoregressive Conditional Heteroskedasticity — Engle, R.F.](https://www.jstor.org/stable/1912773)
3. [Generalized Autoregressive Conditional Heteroskedasticity — Bollerslev, T.](https://doi.org/10.1016/0304-4076(86)90063-1)
4. [Stock Market Prediction Based on GAN — Zhang et al.](https://doi.org/10.1016/j.procs.2019.01.256)
5. [GANs in Finance: An Overview — Eckerli & Osterrieder](https://arxiv.org/abs/2106.06364)
6. [Econophysics: An Introduction — Chakraborti et al., Wiley-VCH, 2011](https://doi.org/10.1002/9783527634235)
7. [Generative Adversarial Networks — Goodfellow et al.](https://arxiv.org/abs/1406.2661)
8. [Wasserstein GAN — Arjovsky et al.](https://arxiv.org/abs/1701.07875)
9. [Improved Training of Wasserstein GANs — Gulrajani et al.](https://arxiv.org/abs/1704.00028)
10. [Long Short-Term Memory — Hochreiter & Schmidhuber](https://doi.org/10.1162/neco.1997.9.8.1735)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## Author

**Antonios Kastellakis**
