# download_data.py

import yfinance as yf
import datetime as dt
import pandas as pd

def download_stock_data(ticker, years, file_name):
    """
    Downloads historical stock data for a given ticker for a specified number of years
    and saves it as a CSV file.
    """
    print(f"Downloading data for {ticker}...")

    # Calculate the start and end dates
    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=years * 365)

    try:
        # Fetch the data from Yahoo Finance
        data = yf.download(ticker, start=start_date, end=end_date)
        if not data.empty:
            # Save the data to a CSV file. The 'Date' index becomes the first column.
            data.to_csv(file_name)
            print(f"Successfully saved {ticker} data to {file_name}")
        else:
            print(f"No data found for {ticker}.")
    except Exception as e:
        print(f"An error occurred while downloading data for {ticker}: {e}")

if __name__ == "__main__":
    # Define the stocks and the time period (3 years)
    stocks = ['INFY.NS',          # IT Services - Infosys
    'RELIANCE.NS',      # Conglomerate - Reliance Industries
    'HDFCBANK.NS',      # Banking - HDFC Bank
    'ASIANPAINT.NS',    # FMCG - Asian Paints
    'ULTRACEMCO.NS',    # Cement - UltraTech
    'ADANIENT.NS',      # Infra & Logistics - Adani Ent.
    'ITC.NS',           # FMCG + Tobacco
    'LT.NS',            # Engineering & Construction - L&T
    'SBIN.NS',          # PSU Banking - State Bank of India
    'POWERGRID.NS']
    years_to_analyze = 10

    # Loop through the stocks and download the data for each one
    for stock_ticker in stocks:
        csv_file_name = f"{stock_ticker}_data.csv"
        download_stock_data(stock_ticker, years_to_analyze, csv_file_name)