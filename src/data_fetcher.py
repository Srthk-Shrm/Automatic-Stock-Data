import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataFetcher:
    def __init__(self):
        self.nifty50_stocks = ['INFY.NS']  # Infosys

    def fetch_historical_data(self, symbol, period='3mo', interval='1d'):
        """Fetch historical data for a given stock symbol.

        Args:
            symbol (str): Stock symbol
            period (str): Time period to fetch data for
            interval (str): Data interval (1d for daily, 1h for hourly etc.)

        Returns:
            pd.DataFrame: Historical price data
        """
        try:
            logger.info(f'Fetching data for {symbol}')
            stock = yf.Ticker(symbol)
            df = stock.history(period=period, interval=interval)
            
            if df.empty:
                logger.error(f'No data found for {symbol}')
                return None
                
            df.index = pd.to_datetime(df.index)
            return df
            
        except Exception as e:
            logger.error(f'Error fetching data for {symbol}: {str(e)}')
            return None

    def fetch_multiple_stocks(self, period='6mo', interval='1d'):
        """Fetch data for multiple stocks.

        Returns:
            dict: Dictionary with stock symbols as keys and DataFrames as values
        """
        data = {}
        for symbol in self.nifty50_stocks:
            df = self.fetch_historical_data(symbol, period, interval)
            if df is not None:
                data[symbol] = df
        return data