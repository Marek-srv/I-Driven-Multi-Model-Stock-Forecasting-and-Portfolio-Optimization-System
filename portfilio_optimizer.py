import os
import pandas as pd
import numpy as np
from scipy.optimize import minimize

ENSEMBLE_PATH = "final_results"
ARIMA_PATH = "model_outputs/arima_garch"
LSTM_PATH = "model_outputs/lstm"
XGB_PATH = "model_outputs/xgboost"

OUTPUT_FILE = "portfolio_allocation.csv"

W_ARIMA = 0.2
W_LSTM = 0.4
W_XGB = 0.4


def load_ensemble_series(stock):

    arima = pd.read_csv(f"{ARIMA_PATH}/{stock}_forecast.csv")["arima_return_forecast"]
    lstm = pd.read_csv(f"{LSTM_PATH}/{stock}_forecast.csv")["lstm_return_forecast"]
    xgb = pd.read_csv(f"{XGB_PATH}/{stock}_forecast.csv")["xgb_return_forecast"]

    min_len = min(len(arima), len(lstm), len(xgb))

    ensemble = (
        W_ARIMA * arima[:min_len] +
        W_LSTM * lstm[:min_len] +
        W_XGB * xgb[:min_len]
    )

    return ensemble.values[:5]


def sharpe_ratio(weights, mean_returns, cov_matrix):

    portfolio_return = np.dot(weights, mean_returns)
    portfolio_vol = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

    return -(portfolio_return / portfolio_vol)


def optimize_portfolio():

    stocks = []
    returns_matrix = []

    for f in os.listdir(ENSEMBLE_PATH):
        if f.endswith("_summary.csv"):
            stock = f.replace("_summary.csv","")
            stocks.append(stock)

            series = load_ensemble_series(stock)
            returns_matrix.append(series)

    returns_matrix = np.array(returns_matrix)

    mean_returns = returns_matrix.mean(axis=1)
    cov_matrix = np.cov(returns_matrix)

    n = len(stocks)

    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})
    bounds = tuple((0,1) for _ in range(n))
    init_weights = np.ones(n) / n

    result = minimize(
        sharpe_ratio,
        init_weights,
        args=(mean_returns, cov_matrix),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints
    )

    weights = result.x

    portfolio = pd.DataFrame({
        "Stock": stocks,
        "Weight": weights
    }).sort_values("Weight", ascending=False)

    portfolio.to_csv(OUTPUT_FILE, index=False)

    print("\nOptimized Portfolio Allocation:\n")
    print(portfolio)


if __name__ == "__main__":
    optimize_portfolio()
