# Volatility Regime Detector

Detects low, mid, and high volatility regimes using realised volatility quantiles.

## Setup

Create and activate a virtual environment, then install requirements.

## Run

From the project root:

python -m src.vol_regime.main --ticker SPY --start 2010-01-01

Outputs are written to the outputs folder:
dataset_with_regimes.csv
regime_summary.csv
price.png
volatility.png
vol_with_regimes.png
