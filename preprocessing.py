import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler

RAW_PATH = "data/raw"
PROCESSED_PATH = "data/processed"

os.makedirs(PROCESSED_PATH, exist_ok=True)

def preprocess_stock(file):

    scaler = StandardScaler()

    df = pd.read_csv(f"{RAW_PATH}/{file}", parse_dates=["Date"])
    df = df.sort_values("Date")

    if "Close" not in df.columns:
        print(f"Skipping {file} (no Close column)")
        return

    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.ffill()
    df.dropna(inplace=True)

    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))
    df.dropna(inplace=True)

    # ================= DAILY =================
    daily = df[["Date","log_return"]].copy()

    for i in range(1,6):
        daily[f"lag_{i}"] = daily["log_return"].shift(i)

    daily["volatility"] = daily["log_return"].rolling(20).std()
    daily.dropna(inplace=True)

    if len(daily) < 30:
        print(f"Skipping {file} daily (too small)")
        return

    daily_features = daily.drop("Date", axis=1)

    daily_scaled = scaler.fit_transform(daily_features)
    daily_scaled = pd.DataFrame(daily_scaled, columns=daily_features.columns)
    daily_scaled["Date"] = daily["Date"].values[-len(daily_scaled):]

    # ================= MONTHLY =================
    monthly = df.set_index("Date").resample("ME").last().reset_index()

    monthly["log_return"] = np.log(monthly["Close"] / monthly["Close"].shift(1))
    monthly.dropna(inplace=True)

    monthly = monthly[["Date","log_return"]]

    for i in range(1,4):
        monthly[f"lag_{i}"] = monthly["log_return"].shift(i)

    monthly["volatility"] = monthly["log_return"].rolling(6).std()
    monthly.dropna(inplace=True)

    if len(monthly) < 12:
        print(f"Skipping {file} monthly (too small)")
        return

    monthly_features = monthly.drop("Date", axis=1)

    monthly_scaled = scaler.fit_transform(monthly_features)
    monthly_scaled = pd.DataFrame(monthly_scaled, columns=monthly_features.columns)
    monthly_scaled["Date"] = monthly["Date"].values[-len(monthly_scaled):]

    stock = file.replace(".csv","")

    daily_scaled.to_csv(f"{PROCESSED_PATH}/{stock}_daily.csv", index=False)
    monthly_scaled.to_csv(f"{PROCESSED_PATH}/{stock}_monthly.csv", index=False)

    print(f"Processed {stock}")

if __name__ == "__main__":

    for file in os.listdir(RAW_PATH):
        preprocess_stock(file)

    print("Returns-only preprocessing complete.")
