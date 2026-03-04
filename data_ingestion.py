import yfinance as yf
import pandas as pd
from datetime import datetime
import os

# -----------------------------
# CONFIG
# -----------------------------

TICKERS = [
"ADANIENT.NS","ADANIPORTS.NS","APOLLOHOSP.NS","ASIANPAINT.NS","AXISBANK.NS",
"BAJAJ-AUTO.NS","BAJFINANCE.NS","BAJAJFINSV.NS","BHARTIARTL.NS","BPCL.NS",
"BRITANNIA.NS","CIPLA.NS","COALINDIA.NS","DIVISLAB.NS","DRREDDY.NS",
"EICHERMOT.NS","GRASIM.NS","HCLTECH.NS","HDFCBANK.NS","HDFCLIFE.NS",
"HEROMOTOCO.NS","HINDALCO.NS","HINDUNILVR.NS","ICICIBANK.NS","INDUSINDBK.NS",
"INFY.NS","ITC.NS","JSWSTEEL.NS","KOTAKBANK.NS","LT.NS",
"M&M.NS","MARUTI.NS","NESTLEIND.NS","NTPC.NS","ONGC.NS",
"POWERGRID.NS","RELIANCE.NS","SBIN.NS","SBILIFE.NS","SUNPHARMA.NS",
"TATACONSUM.NS","TATAMOTORS.NS","TATASTEEL.NS","TCS.NS","TECHM.NS",
"TITAN.NS","ULTRACEMCO.NS","UPL.NS","WIPRO.NS",

# Market benchmark
"^NSEI"
]


START_DATE = "2006-01-01"
END_DATE = datetime.today().strftime("%Y-%m-%d")

RAW_DATA_PATH = "data/raw"

os.makedirs(RAW_DATA_PATH, exist_ok=True)

# -----------------------------
# DOWNLOAD FUNCTION
# -----------------------------

def download_stock(ticker):
    print(f"Downloading {ticker}")
    df = yf.download(ticker, start=START_DATE, end=END_DATE)

    df.reset_index(inplace=True)

    file_path = f"{RAW_DATA_PATH}/{ticker.replace('.','_')}.csv"
    df.to_csv(file_path, index=False)

    print(f"Saved → {file_path}")

# -----------------------------
# MAIN
# -----------------------------

if __name__ == "__main__":

    for ticker in TICKERS:
        download_stock(ticker)

    print("All stocks downloaded successfully.")
