import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

RAW_PATH = "data/raw"
PROCESSED_PATH = "data/processed"

ARIMA_PATH = "model_outputs/arima_garch"
LSTM_PATH = "model_outputs/lstm"
XGB_PATH = "model_outputs/xgboost"

OUTPUT_PATH = "price_forecasts"
os.makedirs(OUTPUT_PATH, exist_ok=True)

# Config
DAILY_FORECAST = 3
MONTHLY_FORECAST = 3
EVAL_LAST = 15
DAILY_HISTORY = 300
MONTHLY_HISTORY = 120


def get_best_forecast(name, freq):

    returns_actual = pd.read_csv(
        f"{PROCESSED_PATH}/{name}_{freq}.csv"
    )["log_return"].values[-EVAL_LAST:]

    arima = pd.read_csv(
        f"{ARIMA_PATH}/{name}_{freq}_forecast.csv"
    )["arima_return_forecast"].values

    lstm = pd.read_csv(
        f"{LSTM_PATH}/{name}_{freq}_forecast.csv"
    )["lstm_return_forecast"].values

    xgb = pd.read_csv(
        f"{XGB_PATH}/{name}_{freq}_forecast.csv"
    )["xgb_return_forecast"].values

    rmse_arima = np.sqrt(mean_squared_error(returns_actual, arima[:EVAL_LAST]))
    rmse_lstm = np.sqrt(mean_squared_error(returns_actual, lstm[:EVAL_LAST]))
    rmse_xgb = np.sqrt(mean_squared_error(returns_actual, xgb[:EVAL_LAST]))

    rmses = [rmse_arima, rmse_lstm, rmse_xgb]
    forecasts = [arima, lstm, xgb]

    return forecasts[np.argmin(rmses)]

def plot_price_forecast(stock):

    raw = pd.read_csv(f"{RAW_PATH}/{stock}.csv", parse_dates=["Date"])

    # Force Close numeric (fixes your error)
    raw["Close"] = pd.to_numeric(raw["Close"], errors="coerce")
    raw = raw.dropna(subset=["Close"])

    # ---------------- DAILY ----------------
    close_daily = raw["Close"].values[-DAILY_HISTORY:]
    best_daily = get_best_forecast(stock, "daily")[:DAILY_FORECAST]

    prices_daily = [close_daily[-1]]
    for r in best_daily:
        prices_daily.append(prices_daily[-1] * np.exp(float(r)))
    prices_daily = prices_daily[1:]

    x_actual = np.arange(len(close_daily))
    x_future = np.arange(len(close_daily), len(close_daily) + DAILY_FORECAST)

    plt.figure(figsize=(12,5))
    plt.plot(x_actual, close_daily, color="blue", linewidth=2, label="Actual Price")
    plt.plot(x_future, prices_daily, linestyle="dotted", color="red", linewidth=2, label="3-Day Forecast")
    plt.axvline(len(close_daily)-1, color="gray", linestyle="--")
    plt.title(f"{stock} — Daily Price Forecast")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PATH}/{stock}_daily_price_forecast.png")
    plt.close()

    # ---------------- MONTHLY ----------------
    monthly = raw.set_index("Date").resample("ME").last().dropna()
    close_monthly = monthly["Close"].values[-MONTHLY_HISTORY:]

    best_monthly = get_best_forecast(stock, "monthly")[:MONTHLY_FORECAST]

    prices_monthly = [close_monthly[-1]]
    for r in best_monthly:
        prices_monthly.append(prices_monthly[-1] * np.exp(float(r)))
    prices_monthly = prices_monthly[1:]

    x_actual_m = np.arange(len(close_monthly))
    x_future_m = np.arange(len(close_monthly), len(close_monthly) + MONTHLY_FORECAST)

    plt.figure(figsize=(12,5))
    plt.plot(x_actual_m, close_monthly, color="blue", linewidth=2, label="Actual Price")
    plt.plot(x_future_m, prices_monthly, linestyle="dotted", color="red", linewidth=2, label="3-Month Forecast")
    plt.axvline(len(close_monthly)-1, color="gray", linestyle="--")
    plt.title(f"{stock} — Monthly Price Forecast")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_PATH}/{stock}_monthly_price_forecast.png")
    plt.close()

    print(f"{stock} daily + monthly saved")


if __name__ == "__main__":

    stocks = set(
        f.replace("_daily.csv","")
        for f in os.listdir(PROCESSED_PATH)
        if f.endswith("_daily.csv")
    )

    for stock in stocks:
        plot_price_forecast(stock)

    print("All price forecast plots created.")
