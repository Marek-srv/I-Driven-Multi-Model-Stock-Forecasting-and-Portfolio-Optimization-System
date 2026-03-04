import streamlit as st
import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# ================= PATHS =================

PROCESSED = "data/processed"
RAW = "data/raw"
ARIMA = "model_outputs/arima_garch"
LSTM = "model_outputs/lstm"
XGB = "model_outputs/xgboost"

WEIGHTS_PATH = "portfolio_allocation.csv"

EVAL_LAST = 15
DAILY_HISTORY = 1000
TOP_N = 8   # for donut chart

st.set_page_config(layout="wide")
st.title("📊 AI Stock Forecast Dashboard")

stocks = sorted([f.replace("_daily.csv","") for f in os.listdir(PROCESSED) if f.endswith("_daily.csv")])
stock = st.selectbox("Select Stock", stocks)

# ================= HELPERS =================

def rmse(a, b):
    return np.sqrt(mean_squared_error(a, b))


def get_best(freq):

    name = f"{stock}_{freq}"

    actual = pd.read_csv(f"{PROCESSED}/{name}.csv")["log_return"].values

    arima = pd.read_csv(f"{ARIMA}/{name}_forecast.csv")["arima_return_forecast"].values
    lstm = pd.read_csv(f"{LSTM}/{name}_forecast.csv")["lstm_return_forecast"].values
    xgb = pd.read_csv(f"{XGB}/{name}_forecast.csv")["xgb_return_forecast"].values

    horizon = min(len(arima), len(lstm), len(xgb))
    arima, lstm, xgb = arima[:horizon], lstm[:horizon], xgb[:horizon]

    actual_eval = actual[-EVAL_LAST:]

    r_arima = rmse(actual_eval, arima[:EVAL_LAST])
    r_lstm = rmse(actual_eval, lstm[:EVAL_LAST])
    r_xgb = rmse(actual_eval, xgb[:EVAL_LAST])

    rmses = [r_arima, r_lstm, r_xgb]
    forecasts = [arima, lstm, xgb]

    best = np.argmin(rmses)

    return actual, forecasts[best], r_arima, r_lstm, r_xgb


# ================= MODEL COMPARISON =================

col1, col2 = st.columns(2)

for col, freq in zip([col1, col2], ["daily", "monthly"]):

    with col:

        st.subheader(freq.upper())

        actual, best, r_arima, r_lstm, r_xgb = get_best(freq)

        if freq == "daily":
            actual = actual[-DAILY_HISTORY:]

        x_actual = np.arange(len(actual))
        x_pred = np.arange(len(actual), len(actual) + len(best))

        fig, ax = plt.subplots(figsize=(6, 4))

        ax.plot(x_actual, actual, color="blue", linewidth=2, label="Actual")
        ax.plot(x_pred, best, linestyle="dotted", color="red", linewidth=2, label="Forecast")

        ax.plot([], [], ' ', label=f"ARIMA RMSE = {r_arima:.5f}")
        ax.plot([], [], ' ', label=f"LSTM RMSE = {r_lstm:.5f}")
        ax.plot([], [], ' ', label=f"XGBoost RMSE = {r_xgb:.5f}")

        ax.axvline(len(x_actual)-1, color="gray", linestyle="--")

        ax.legend()
        st.pyplot(fig)

# ================= INVESTMENT SIMULATOR =================

st.divider()
st.header("💰 Investment Simulator")

qty = st.number_input("Enter Quantity (shares)", min_value=1, value=10, step=1)

# +/- instead of slider
horizon = st.number_input("Holding Period (Days)", min_value=1, max_value=10, value=3, step=1)

_, best_daily, _, _, _ = get_best("daily")
pred_returns = best_daily[:int(horizon)]

raw = pd.read_csv(f"{RAW}/{stock}.csv")
raw["Close"] = pd.to_numeric(raw["Close"], errors="coerce")
raw = raw.dropna()

current_price = float(raw["Close"].iloc[-1])

future_price = current_price * np.exp(np.sum(pred_returns))

pnl = (future_price - current_price) * qty
ret_pct = (future_price / current_price - 1) * 100

c1, c2, c3 = st.columns(3)

c1.metric("Current Price", round(current_price, 2))
c2.metric("Predicted Price", round(float(future_price), 2))
c3.metric("Expected P&L", round(float(pnl), 2))

if ret_pct > 3:
    st.success(f"Expected Return: {ret_pct:.2f}% → BUY ✅")
elif ret_pct > -3:
    st.warning(f"Expected Return: {ret_pct:.2f}% → HOLD ⚠️")
else:
    st.error(f"Expected Return: {ret_pct:.2f}% → AVOID ❌")
# ================= PORTFOLIO ANALYTICS =================

st.divider()
st.header("📊 AI Portfolio Analytics")

if not os.path.exists(WEIGHTS_PATH):
    st.warning("portfolio_allocation.csv not found")

else:

    weights_df = pd.read_csv(WEIGHTS_PATH)
    st.subheader("Optimized Portfolio Weights")
    st.dataframe(weights_df)

    # ---------- DONUT CHART (Top 8 + Others) ----------
    TOP_N = 8
    weights_sorted = weights_df.sort_values("Weight", ascending=False)

    top = weights_sorted.head(TOP_N)
    others_weight = weights_sorted["Weight"].iloc[TOP_N:].sum()

    labels = list(top["Stock"])
    sizes = list(top["Weight"])

    if others_weight > 0:
        labels.append("Others")
        sizes.append(others_weight)

    fig3, ax3 = plt.subplots(figsize=(6,6))
    ax3.pie(
        sizes,
        labels=labels,
        autopct='%1.1f%%',
        startangle=90,
        pctdistance=0.8,
        wedgeprops={"edgecolor": "white"}
    )

    centre_circle = plt.Circle((0,0),0.60,fc='white')
    fig3.gca().add_artist(centre_circle)
    ax3.axis("equal")

    st.pyplot(fig3)

    # ---------- PORTFOLIO RETURNS (aligned) ----------
    

    START_CAPITAL = 100000
    all_returns = []

    for _, row in weights_df.iterrows():

        stock_name = row["Stock"].replace("_daily","").replace("_monthly","")
        w = row["Weight"]

        df = pd.read_csv(f"{RAW}/{stock_name}.csv")
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna()

        prices = df["Close"].values
        returns = prices[1:] / prices[:-1] - 1

        all_returns.append(returns * w)

    DAYS = 5  # change here if needed

 # Align and take only last 5 days
    min_len = min(len(r) for r in all_returns)
    all_returns = [r[-min_len:] for r in all_returns]

    portfolio_returns = np.sum(all_returns, axis=0)

# Take only last 5 days
    portfolio_returns = portfolio_returns[-DAYS:]

    portfolio_curve = START_CAPITAL * np.cumprod(1 + portfolio_returns)
    
    # ---------- Sharpe Ratio ----------
    sharpe = np.mean(portfolio_returns) / np.std(portfolio_returns) * np.sqrt(252)

    # ---------- Drawdown ----------
    cummax = np.maximum.accumulate(portfolio_curve)
    drawdown = (portfolio_curve - cummax) / cummax
    max_dd = drawdown.min() * 100

    # ---------- Metrics ----------
    c1, c2 = st.columns(2)
    c1.metric("Portfolio Sharpe Ratio", round(sharpe, 2))
    c2.metric("Max Drawdown (%)", round(max_dd, 2))

    # ---------- Equity Curve Plot ----------
    st.subheader("📈 Portfolio Equity Curve")

    fig4, ax4 = plt.subplots(figsize=(9,4))
    ax4.plot(portfolio_curve, linewidth=2)
    ax4.set_title("AI Portfolio Growth (₹100,000 Initial Capital)")
    st.pyplot(fig4)

    # ---------- Drawdown Plot ----------
    st.subheader("📉 Portfolio Drawdown")
    fig5, ax5 = plt.subplots(figsize=(9,3))
    x_dd = np.arange(len(drawdown))
    ax5.fill_between(x_dd, drawdown, 0, color="red", alpha=0.3)
    ax5.set_title("Drawdown Curve")
    st.pyplot(fig5)


    st.success("Sharpe shows risk-adjusted return. Drawdown shows worst peak-to-trough loss.")

