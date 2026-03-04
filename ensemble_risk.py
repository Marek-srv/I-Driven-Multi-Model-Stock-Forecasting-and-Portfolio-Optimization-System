import os
import pandas as pd
import numpy as np

ARIMA_PATH = "model_outputs/arima_garch"
LSTM_PATH = "model_outputs/lstm"
XGB_PATH = "model_outputs/xgboost"

OUTPUT_PATH = "final_results"
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Ensemble weights (adjustable)
W_ARIMA = 0.2
W_LSTM = 0.4
W_XGB = 0.4

def calculate_risk(returns):

    mean_return = np.mean(returns)
    std_return = np.std(returns)

    # Value at Risk (95%)
    VaR = np.percentile(returns, 5)

    # Sharpe (risk free ~0)
    Sharpe = mean_return / std_return if std_return != 0 else 0

    # Max Drawdown
    cumulative = np.cumsum(returns)
    peak = np.maximum.accumulate(cumulative)
    drawdown = cumulative - peak
    max_dd = np.min(drawdown)

    return VaR, Sharpe, max_dd


def run_ensemble(file):

    name = file.replace("_forecast.csv","")

    arima = pd.read_csv(f"{ARIMA_PATH}/{name}_forecast.csv")
    lstm = pd.read_csv(f"{LSTM_PATH}/{name}_forecast.csv")
    xgb = pd.read_csv(f"{XGB_PATH}/{name}_forecast.csv")

    min_len = min(len(arima), len(lstm), len(xgb))

    arima_r = arima["arima_return_forecast"][:min_len]
    lstm_r = lstm["lstm_return_forecast"][:min_len]
    xgb_r = xgb["xgb_return_forecast"][:min_len]

    ensemble = (
        W_ARIMA * arima_r +
        W_LSTM * lstm_r +
        W_XGB * xgb_r
    )

    VaR, Sharpe, max_dd = calculate_risk(ensemble)

    summary = pd.DataFrame({
        "mean_return":[ensemble.mean()],
        "VaR":[VaR],
        "Sharpe":[Sharpe],
        "Max_Drawdown":[max_dd]
    })

    summary.to_csv(f"{OUTPUT_PATH}/{name}_summary.csv", index=False)

    print(f"Saved results for {name}")

if __name__ == "__main__":

    files = os.listdir(ARIMA_PATH)

    for f in files:
        run_ensemble(f)

    print("Ensemble + Risk complete.")
