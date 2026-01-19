# PowerShell script to set up the environment and run the volatility regime analysis
# .\venv\Scripts\Activate.ps1
# $env:PYTHONPATH = (Get-Location).Path
# python -m src.vol_regime.main --ticker SPY --start 2010-01-01
param(
  [string]$Ticker = "SPY"
)

.\venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Get-Location).Path
python -m src.vol_regime.main --ticker $Ticker --start 2010-01-01
