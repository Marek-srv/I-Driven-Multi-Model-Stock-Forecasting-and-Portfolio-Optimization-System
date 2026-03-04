import os
import pandas as pd
import numpy as np
from pmdarima import auto_arima
from arch import arch_model

PROCESSED_PATH = "data/processed"
OUTPUT_PATH = "model_outputs/arima_garch"

os.makedirs(OUTPUT_PATH, exist_ok=True)

FORECAST_STEPS = 30

def run_arima_garch(file):

    df = pd.read_csv(f"{PROCESSED_PATH}/{file}", parse_dates=["Date"])
    df = df.sort_values("Date")

    y = df["log_return"].values

    print(f"Training ARIMA for {file}")

    # ---------- AUTO ARIMA ----------
    arima = auto_arima(
        y,
        seasonal=False,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore"
    )

    arima_forecast = arima.predict(n_periods=FORECAST_STEPS)

    residuals = arima.resid()

    # ---------- GARCH ----------
    garch = arch_model(residuals, vol="Garch", p=1, q=1)
    garch_fit = garch.fit(disp="off")

    garch_forecast = garch_fit.forecast(horizon=FORECAST_STEPS)
    volatility = np.sqrt(garch_forecast.variance.values[-1])

    out = pd.DataFrame({
        "arima_return_forecast": arima_forecast,
        "garch_volatility": volatility
    })

    out.to_csv(f"{OUTPUT_PATH}/{file.replace('.csv','')}_forecast.csv", index=False)

    print(f"Saved forecast for {file}")

if __name__ == "__main__":

    for file in os.listdir(PROCESSED_PATH):
        run_arima_garch(file)

    print("ARIMA + GARCH complete.")
