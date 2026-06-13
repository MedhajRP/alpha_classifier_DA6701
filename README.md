# Multi-Stock Alpha Classifier with HRP Portfolio Optimization

A daily directional alpha model for six large-cap NSE stocks (RELIANCE, HDFCBANK, INFY, M&M, BHARTIARTL, HUL), combined with a Hierarchical Risk Parity (HRP) portfolio. The model predicts whether a stock will out-perform its sector benchmark on the next trading day, and the portfolio layer blends those probabilities with HRP weights for the final allocation.

Period covered: Jan 2020 to Dec 2025, with Oct-Dec 2025 held out as the forward test window (never touched during training, tuning, or feature selection).

Stack: Python, pandas, scikit-learn, LightGBM, XGBoost, CatBoost, Optuna, FinBERT, SciPy, `ta`, matplotlib.

## 1. Problem

For each stock and each trading day, predict the sign of next-day alpha, where alpha is the log return of the stock minus the log return of its sector index. The assignment brief disallows shuffled K-Fold and any look-ahead leakage, so all cross-validation is strictly time-ordered.

## 2. Data

| Source | What we pulled | Path |
|---|---|---|
| Yahoo Finance (`yfinance`) | Daily OHLCV for the 6 stocks plus their sector indices (NIFTY ENERGY, BANK, IT, AUTO, FMCG, SERVICES) | `data_assignment2/ohlcv/` |
| Perplexity Finance | Quarterly fundamentals: income statement, balance sheet, cash flow, key stats. USD figures normalised to INR. | `data_assignment2/fundamentals_perplexity/` (raw), `fundamentals_clean/` (parsed) |
| RBI + Yahoo Finance | Macro indicators: USD/GBP/EUR/JPY-INR, Brent crude, 10Y G-Sec yield, 91/182/364-day T-Bills, CPI inflation | `data_assignment2/macros_official/` |
| Google News RSS + FinBERT | Five years of headline-level news, scored with FinBERT and aggregated daily per stock | `news_sentiment_code/` |

The joined per-stock daily feature table (26 columns) ends up in `data_assignment2/features_merged/`.

## 3. Pipeline

The work is split across two notebooks. They are:

**`Dataset_collection.ipynb`** handles all ingestion: pulling OHLCV from yfinance, pulling RBI yields and FX, parsing the Perplexity fundamentals, attaching sector benchmarks, and merging everything onto a daily index per stock.

**`Final_code.ipynb`** contains the modelling pipeline:

1. Target construction. `alpha = r_stock - r_sector`, label is `sign(alpha_{t+1})`. A small noise band of ±3 bps drops near-zero alphas during evaluation.
2. Feature engineering. About 40 features per stock, computed within each stock group so nothing leaks across symbols. Technical indicators come from the `ta` library.
3. Pre-processing. Winsorisation per feature group, mutual-information ranking, and standard scaling - all fit only on the in-fold training data.
4. Hyper-parameter search. Optuna with a 3-fold inner `TimeSeriesSplit`, roughly 100 trials per model, optimising F1.
5. Outer validation. 5-fold `TimeSeriesSplit` (no shuffle).
6. Seven models, calibrated and averaged into a soft-vote ensemble.
7. HRP weights from the training-window covariance.
8. Blend of HRP weights with model-derived weights, controlled by a single parameter alpha chosen on the validation window.
9. Forward backtest on Oct-Dec 2025 with daily rebalancing.

### Features

Grouped roughly by family:

- Momentum and trend: RSI (7, 14, 21), MACD, Stochastic K/D and cross, Williams %R, CCI(20), ROC, EMA crossovers
- Volatility: normalised ATR (7, 14), Bollinger band width and position, realised vol
- Trend strength: ADX(14) with +DI / -DI
- Fundamentals: revenue and profit growth (QoQ, YoY, with lags), debt/equity, EPS
- Macro: FX returns, crude momentum, yield-curve slope (10Y minus 364D), CPI level
- Sentiment: raw FinBERT daily aggregate and a rolling z-score
- Identity: integer `stock_class` (0-5) so a single shared model can condition on the symbol

### Models

LightGBM, XGBoost, CatBoost (all Optuna-tuned), plus Random Forest, Extra Trees, Logistic Regression, and SVM as baselines. Probabilities are calibrated and averaged.

### Portfolio

HRP is implemented from scratch with SciPy: correlation distance, single-linkage clustering, recursive bisection, inverse-variance weights inside each cluster.

The blended weight is `w_final = alpha * w_HRP + (1 - alpha) * w_ML`, where `w_ML` is a softmax over the next-day ensemble probabilities. Alpha is swept on the validation window and the Sharpe-maximising value is carried into the forward test.

### Metrics

Per stock and per model: directional accuracy, F1, ROC-AUC, confusion matrix. Per portfolio: Sharpe ratio, max drawdown, hit ratio, cumulative return, rolling 20-day Sharpe.

## 4. Repository Layout

```
ass2/
├── README.md
├── Dataset_collection.ipynb     ingestion + merge
├── Final_code.ipynb             features, models, HRP, backtest
│
├── data_assignment2/
│   ├── ohlcv/                   per-stock daily OHLCV
│   ├── fundamentals_perplexity/ raw quarterly statements
│   ├── fundamentals_clean/      parsed, INR-normalised
│   ├── sentiment_daily/         daily FinBERT aggregates per stock
│   ├── macros_official/         RBI yields, FX, CPI, crude
│   └── features_merged/         final per-stock joined feature CSVs
│
├── news_sentiment_code/
│   ├── historical_stock_pipeline.py        Google News + FinBERT scorer
│   └── historical_stock_news_with_sentiment.csv
│
├── images/                      all plots saved by Final_code.ipynb
│
└── archive/                     earlier exploratory work
```

## 5. How to Run

```bash
pip install lightgbm xgboost catboost optuna feature_engine ta \
            scikit-learn imbalanced-learn scipy yfinance \
            transformers torch matplotlib seaborn pandas numpy
```

Then open `Final_code.ipynb` and run top to bottom. The merged CSVs in `data_assignment2/features_merged/` are already on disk, so `Dataset_collection.ipynb` only needs to be re-run if you want to refresh the raw data.

One thing to fix before running: `Final_code.ipynb` has a hard-coded `DATA_DIR` near the top of Section 1 pointing at a local Windows path. Change it to `Path('./data_assignment2/features_merged')`.

## 6. Plots

All plots live in `images/`. The ones most worth looking at:

- `wf_ml_hrp_cum_return.png`, `cum_return.png` - out-of-sample equity curves
- `HRP_deno_final.png`, `hrp_final.png` - HRP dendrogram and cluster weights
- `directional_aucrracy_fianl.png` - per-stock directional accuracy
- `Model_compare_final.png`, `all_model_roc_final.png` - model comparison and ROC
- `aplha_blend_for_ml+hrp.png` - alpha sweep for the HRP / ML blend
- `final_protfolio.png` - final portfolio weights

## 7. Notes on the Approach

A few choices that are worth flagging.

The target is the sign of alpha, not the raw return. Predicting absolute return forces the model to fight the overall market direction on every sample; predicting the sign of alpha isolates the relative-mispricing signal and gives the classifier a more balanced label distribution.

HRP is used instead of mean-variance because mean-variance is unstable with only six assets and a moderate sample size, and inverting a near-singular covariance matrix gives weights that swing wildly between rebalances. HRP avoids the inversion altogether and respects the cluster structure that actually exists in the data.

The HRP / ML blend exists because ML-only weights tend to be too sensitive to a single day's probability and HRP-only weights ignore the predictive signal entirely. Sweeping alpha on the validation window lets the data pick the trade-off rather than fixing it by hand.

Leakage is controlled by fitting every step that touches the data (scaling, winsorisation, feature selection, Optuna search) inside each `TimeSeriesSplit` fold. The Oct-Dec 2025 window is touched exactly once, at the final backtest.

## 8. Limitations

- Daily granularity only; no intra-day signal.
- Fundamentals are quarterly and forward-filled by date rather than by announcement timestamp, so a small amount of lookahead at the quarter boundary is possible.
- Six stocks is on the low end for HRP; clustering matters more as N grows.
- Transaction costs and slippage are not modelled in the backtest.
