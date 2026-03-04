import os
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller

PROCESSED_PATH = "data/processed"
OUTPUT_PATH = "stationary_img"

os.makedirs(OUTPUT_PATH, exist_ok=True)

def check_stationarity(file):

    df = pd.read_csv(f"{PROCESSED_PATH}/{file}", parse_dates=["Date"])
    df = df.sort_values("Date")

    series = df["log_return"]

    # ADF Test
    result = adfuller(series)

    adf_stat = result[0]
    p_value = result[1]

    # Plot
    plt.figure(figsize=(10,5))
    plt.plot(df["Date"], series)
    plt.title(f"{file}\nADF: {adf_stat:.4f} | p-value: {p_value:.4f}")
    plt.xlabel("Date")
    plt.ylabel("Log Return")
    plt.tight_layout()

    save_path = f"{OUTPUT_PATH}/{file.replace('.csv','')}.png"
    plt.savefig(save_path)
    plt.close()

    print(f"{file} → ADF p-value: {p_value:.5f}")

if __name__ == "__main__":

    files = os.listdir(PROCESSED_PATH)

    for file in files:
        check_stationarity(file)

    print("Stationarity check complete.")
