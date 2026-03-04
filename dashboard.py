import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

PROCESSED = "data/processed"
RAW = "data/raw"
ARIMA = "model_outputs/arima_garch"
LSTM = "model_outputs/lstm"
XGB = "model_outputs/xgboost"

EVAL_LAST = 15
DAILY_HISTORY = 1000

st.set_page_config(layout="wide")
st.title("📊 AI Stock Forecast Dashboard")

stocks = sorted([f.replace("_daily.csv","") for f in os.listdir(PROCESSED) if f.endswith("_daily.csv")])
stock = st.selectbox("Select Stock", stocks)


def rmse(a,b):
    return np.sqrt(mean_squared_error(a,b))


def get_best(freq):

    name = f"{stock}_{freq}"

    actual = pd.read_csv(f"{PROCESSED}/{name}.csv")["log_return"].values

    arima = pd.read_csv(f"{ARIMA}/{name}_forecast.csv")["arima_return_forecast"].values
    lstm = pd.read_csv(f"{LSTM}/{name}_forecast.csv")["lstm_return_forecast"].values
    xgb = pd.read_csv(f"{XGB}/{name}_forecast.csv")["xgb_return_forecast"].values

    horizon = min(len(arima),len(lstm),len(xgb))

    arima,lstm,xgb = arima[:horizon],lstm[:horizon],xgb[:horizon]

    actual_eval = actual[-EVAL_LAST:]

    r_arima = rmse(actual_eval, arima[:EVAL_LAST])
    r_lstm = rmse(actual_eval, lstm[:EVAL_LAST])
    r_xgb = rmse(actual_eval, xgb[:EVAL_LAST])

    rmses = [r_arima,r_lstm,r_xgb]
    forecasts = [arima,lstm,xgb]

    best = np.argmin(rmses)

    return actual, forecasts[best], r_arima, r_lstm, r_xgb


col1,col2 = st.columns(2)

for col,freq in zip([col1,col2],["daily","monthly"]):

    with col:

        st.subheader(freq.upper())

        actual,best,r_arima,r_lstm,r_xgb = get_best(freq)

        if freq=="daily":
            actual = actual[-DAILY_HISTORY:]

        x_actual = np.arange(len(actual))
        x_pred = np.arange(len(actual),len(actual)+len(best))

        fig,ax = plt.subplots(figsize=(6,4))

        ax.plot(x_actual, actual, color="blue", linewidth=2, label="Actual")
        ax.plot(x_pred, best, linestyle="dotted", color="red", linewidth=2, label="Forecast")

        ax.plot([], [], ' ', label=f"ARIMA RMSE = {r_arima:.5f}")
        ax.plot([], [], ' ', label=f"LSTM RMSE = {r_lstm:.5f}")
        ax.plot([], [], ' ', label=f"XGBoost RMSE = {r_xgb:.5f}")

        ax.axvline(len(x_actual)-1,color="gray",linestyle="--")

        ax.legend()
        st.pyplot(fig)

# ---------------- Investment Simulator ----------------

st.divider()
st.header("💰 Investment Simulator")

qty = st.number_input("Enter Quantity", min_value=1, value=10)
horizon = st.number_input(
    "Holding Period (Days)",
    min_value=1,
    max_value=10,
    value=3,
    step=1
)


# Best DAILY model
_,best_daily,_,_,_ = get_best("daily")
pred_returns = best_daily[:horizon]

raw = pd.read_csv(f"{RAW}/{stock}.csv")
raw["Close"] = pd.to_numeric(raw["Close"],errors="coerce")
raw = raw.dropna()

current_price = float(raw["Close"].iloc[-1])

future_price = current_price * np.exp(np.sum(pred_returns))

pnl = (future_price-current_price)*qty
ret_pct = (future_price/current_price-1)*100

c1,c2,c3 = st.columns(3)

c1.metric("Current Price",round(current_price,2))
c2.metric("Predicted Price",round(float(future_price),2))
c3.metric("Expected P&L",round(float(pnl),2))

if ret_pct > 3:
    st.success(f"Expected Return: {ret_pct:.2f}% → BUY ✅")
elif ret_pct > -3:
    st.warning(f"Expected Return: {ret_pct:.2f}% → HOLD ⚠️")
else:
    st.error(f"Expected Return: {ret_pct:.2f}% → AVOID ❌")


# ================= PORTFOLIO DASHBOARD =================

st.divider()
st.header("📊 AI Portfolio Allocation & Performance")

WEIGHTS_PATH = "portfolio_allocation.csv"

if not os.path.exists(WEIGHTS_PATH):
    st.warning("portfolio_allocation.csv not found.")

else:

    weights_df = pd.read_csv(WEIGHTS_PATH)

    st.subheader("📌 Optimized Portfolio Weights")
    st.dataframe(weights_df)

    # -------- Allocation Bar Chart --------
    fig1, ax1 = plt.subplots(figsize=(7,4))
    ax1.bar(weights_df["Stock"], weights_df["Weight"])
    plt.xticks(rotation=45)
    st.pyplot(fig1)

    # -------- Equity Curve --------
    st.subheader("📈 Portfolio Equity Curve vs NIFTY")

    START_CAPITAL = 100000

    portfolio_returns = None

    for _, row in weights_df.iterrows():

        # Remove _daily / _monthly
        stock = row["Stock"].replace("_daily","").replace("_monthly","")
        w = row["Weight"]

        df = pd.read_csv(f"data/raw/{stock}.csv")
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna()

        prices = df["Close"].values
        returns = prices[1:] / prices[:-1] - 1

        weighted = returns * w

        if portfolio_returns is None:
            portfolio_returns = weighted
        else:
            portfolio_returns += weighted

    portfolio_curve = START_CAPITAL * np.cumprod(1 + portfolio_returns)

    # -------- NIFTY --------
    nifty = pd.read_csv("data/raw/^NSEI.csv")
    nifty["Close"] = pd.to_numeric(nifty["Close"], errors="coerce")
    nifty = nifty.dropna()

    nifty_returns = nifty["Close"].values[1:] / nifty["Close"].values[:-1] - 1
    nifty_curve = START_CAPITAL * np.cumprod(1 + nifty_returns)

    min_len = min(len(portfolio_curve), len(nifty_curve))
    portfolio_curve = portfolio_curve[-min_len:]
    nifty_curve = nifty_curve[-min_len:]

    fig2, ax2 = plt.subplots(figsize=(9,4))

    ax2.plot(portfolio_curve, label="AI Portfolio", linewidth=2)
    ax2.plot(nifty_curve, label="NIFTY", linewidth=2)

    ax2.legend()
    ax2.set_title("Portfolio vs NIFTY")

    st.pyplot(fig2)

    st.success("If AI Portfolio line is above NIFTY → model outperformance")
