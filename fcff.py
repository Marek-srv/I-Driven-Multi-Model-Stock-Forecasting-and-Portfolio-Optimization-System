import yfinance as yf
import pandas as pd
import os

OUT_DIR = "fcff"
os.makedirs(OUT_DIR, exist_ok=True)

# Current NIFTY 50 Yahoo tickers (as of 2025)
nifty50 = [
    "ADANIENT.NS","ADANIPORTS.NS","APOLLOHOSP.NS","ASIANPAINT.NS","AXISBANK.NS",
    "BAJAJ-AUTO.NS","BAJFINANCE.NS","BAJAJFINSV.NS","BHARTIARTL.NS","BPCL.NS",
    "BRITANNIA.NS","CIPLA.NS","COALINDIA.NS","DIVISLAB.NS","DRREDDY.NS",
    "EICHERMOT.NS","GRASIM.NS","HCLTECH.NS","HDFCBANK.NS","HDFCLIFE.NS",
    "HEROMOTOCO.NS","HINDALCO.NS","HINDUNILVR.NS","ICICIBANK.NS","INDUSINDBK.NS",
    "INFY.NS","ITC.NS","JSWSTEEL.NS","KOTAKBANK.NS","LT.NS",
    "LTIM.NS","M&M.NS","MARUTI.NS","NESTLEIND.NS","NTPC.NS",
    "ONGC.NS","POWERGRID.NS","RELIANCE.NS","SBILIFE.NS","SBIN.NS",
    "SUNPHARMA.NS","TATACONSUM.NS","TATAMOTORS.NS","TATASTEEL.NS","TCS.NS",
    "TECHM.NS","TITAN.NS","ULTRACEMCO.NS","UPL.NS","WIPRO.NS"
]

def find_column(df, keywords):
    for col in df.columns:
        for k in keywords:
            if k.lower() in col.lower():
                return df[col]
    return None

failed = []

for ticker in nifty50:
    try:
        print(f"Processing {ticker}")

        t = yf.Ticker(ticker)

        # Annual cashflow (needed for ~2006)
        cf = t.cashflow

        if cf is None or cf.empty:
            raise Exception("No cashflow")

        cf = cf.T
        cf.index = pd.to_datetime(cf.index)

        operating_cf = find_column(cf, ["operating"])
        capex = find_column(cf, ["capital", "property", "plant", "equipment", "ppe"])
        depr = find_column(cf, ["depreciation"])

        if operating_cf is None or capex is None or depr is None:
            raise Exception("Missing required fields")

        df = pd.DataFrame({
            "OperatingCashFlow": operating_cf,
            "CapitalExpenditures": capex,
            "DepreciationAmortization": depr
        }).sort_index()

        df.to_csv(f"{OUT_DIR}/{ticker}_annual_core_cashflow.csv")

    except Exception as e:
        print("FAILED:", ticker, e)
        failed.append(ticker)

print("\nDone.")
print("Failed tickers:", failed)
