import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

PROCESSED_PATH = "data/processed"
ARIMA_PATH = "model_outputs/arima_garch"
LSTM_PATH = "model_outputs/lstm"
XGB_PATH = "model_outputs/xgboost"

BASE_OUTPUT = "evaluation"

ARIMA_OUT = f"{BASE_OUTPUT}/arima"
LSTM_OUT = f"{BASE_OUTPUT}/lstm"
XGB_OUT = f"{BASE_OUTPUT}/xgboost"

os.makedirs(ARIMA_OUT, exist_ok=True)
os.makedirs(LSTM_OUT, exist_ok=True)
os.makedirs(XGB_OUT, exist_ok=True)

EVAL_LAST = 15
DAILY_HISTORY = 1000


def compare_models(processed_file):

    name = processed_file.replace(".csv","")

    actual_path = f"{PROCESSED_PATH}/{processed_file}"
    arima_path = f"{ARIMA_PATH}/{name}_forecast.csv"
    lstm_path = f"{LSTM_PATH}/{name}_forecast.csv"
    xgb_path = f"{XGB_PATH}/{name}_forecast.csv"

    if not (os.path.exists(arima_path) and os.path.exists(lstm_path) and os.path.exists(xgb_path)):
        print(f"Skipping {name}")
        return

    actual = pd.read_csv(actual_path)["log_return"].values

    arima = pd.read_csv(arima_path)["arima_return_forecast"].values
    lstm = pd.read_csv(lstm_path)["lstm_return_forecast"].values
    xgb = pd.read_csv(xgb_path)["xgb_return_forecast"].values

    horizon = min(len(arima), len(lstm), len(xgb))

    arima = arima[:horizon]
    lstm = lstm[:horizon]
    xgb = xgb[:horizon]

    # RMSE on last EVAL_LAST
    actual_eval = actual[-EVAL_LAST:]

    rmse_arima = np.sqrt(mean_squared_error(actual_eval, arima[:EVAL_LAST]))
    rmse_lstm = np.sqrt(mean_squared_error(actual_eval, lstm[:EVAL_LAST]))
    rmse_xgb = np.sqrt(mean_squared_error(actual_eval, xgb[:EVAL_LAST]))

    rmses = [rmse_arima, rmse_lstm, rmse_xgb]
    models = ["arima", "lstm", "xgboost"]
    forecasts = [arima, lstm, xgb]

    best_index = np.argmin(rmses)
    best_model = models[best_index]
    best_forecast = forecasts[best_index]

    # Select output folder
    out_folder = {
        "arima": ARIMA_OUT,
        "lstm": LSTM_OUT,
        "xgboost": XGB_OUT
    }[best_model]

    # Daily vs Monthly
    is_daily = "daily" in name

    if is_daily:
        actual = actual[-DAILY_HISTORY:]
        actual_x = np.arange(len(actual))
    else:
        actual_x = np.arange(len(actual))

    pred_x = np.arange(len(actual_x), len(actual_x) + horizon)

    # Plot
    plt.figure(figsize=(12,5))

    plt.plot(actual_x, actual, color="blue", linewidth=2, label="Actual")

    plt.plot(pred_x, best_forecast,
             linestyle="dotted",
             color="red",
             linewidth=2,
             label=f"{best_model.upper()} Forecast")

    plt.plot([], [], ' ', label=f"ARIMA RMSE = {rmse_arima:.5f}")
    plt.plot([], [], ' ', label=f"LSTM RMSE = {rmse_lstm:.5f}")
    plt.plot([], [], ' ', label=f"XGBoost RMSE = {rmse_xgb:.5f}")

    plt.axvline(len(actual_x)-1, color="gray", linestyle="--", alpha=0.6)

    plt.title(f"{name} — Forecast (Best Model Only)")
    plt.legend()
    plt.tight_layout()

    save_path = f"{out_folder}/{name}_comparison.png"
    plt.savefig(save_path)
    plt.close()

    print(f"{name} → saved in {best_model}/")


if __name__ == "__main__":

    for file in os.listdir(PROCESSED_PATH):
        if file.endswith(".csv"):
            compare_models(file)

    print("Graphs stored by winning model.")
