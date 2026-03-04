import os
import numpy as np
import pandas as pd
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

PROCESSED_PATH = "data/processed"
OUTPUT_PATH = "model_outputs/xgboost"

os.makedirs(OUTPUT_PATH, exist_ok=True)

FORECAST_STEPS = 30

def run_xgboost(file):

    df = pd.read_csv(f"{PROCESSED_PATH}/{file}", parse_dates=["Date"])
    df = df.sort_values("Date")

    # Features: lag_1...lag_5 + volatility
    X = df.drop(["Date","log_return"], axis=1).values
    y = df["log_return"].values

    if len(X) < 50:
        print(f"Skipping {file}")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42
    )

    print(f"Training XGBoost for {file}")

    model.fit(X_train, y_train)

    # -------- Rolling Forecast --------
    current_X = X[-1].copy()
    forecasts = []

    for _ in range(FORECAST_STEPS):

        pred = model.predict(current_X.reshape(1,-1))[0]
        forecasts.append(pred)

        # Shift lag values right
        current_X[1:] = current_X[:-1]

        # Insert new prediction as lag_1
        current_X[0] = pred

    out = pd.DataFrame({
        "xgb_return_forecast": forecasts
    })

    out.to_csv(f"{OUTPUT_PATH}/{file.replace('.csv','')}_forecast.csv", index=False)

    print(f"Saved XGBoost forecast for {file}")

if __name__ == "__main__":

    for file in os.listdir(PROCESSED_PATH):
        run_xgboost(file)

    print("XGBoost complete.")
