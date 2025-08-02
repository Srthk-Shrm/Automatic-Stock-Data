import pandas as pd
import numpy as np
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TradingStrategy:
    def __init__(self, rsi_period=14, short_ma=20, long_ma=50, macd_fast=12, macd_slow=26, macd_signal=9):
        self.rsi_period = rsi_period
        self.short_ma = short_ma
        self.long_ma = long_ma
        self.macd_fast = macd_fast
        self.macd_slow = macd_slow
        self.macd_signal = macd_signal

    def calculate_rsi(self, data):
        """Calculate RSI indicator.

        Args:
            data (pd.DataFrame): Price data with 'Close' column

        Returns:
            pd.Series: RSI values
        """
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=self.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=self.rsi_period).mean()
        
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def calculate_moving_averages(self, data):
        """Calculate short and long moving averages.

        Args:
            data (pd.DataFrame): Price data with 'Close' column

        Returns:
            tuple: (short_ma, long_ma)
        """
        short_ma = data['Close'].rolling(window=self.short_ma).mean()
        long_ma = data['Close'].rolling(window=self.long_ma).mean()
        return short_ma, long_ma

    def calculate_macd(self, data):
        """Calculate MACD indicator.

        Args:
            data (pd.DataFrame): Price data with 'Close' column

        Returns:
            pd.Series: MACD values
        """
        exp1 = data['Close'].ewm(span=self.macd_fast, adjust=False).mean()
        exp2 = data['Close'].ewm(span=self.macd_slow, adjust=False).mean()
        macd = exp1 - exp2
        return macd

    def calculate_volume_ratio(self, data):
        """Calculate Volume Ratio indicator.

        Args:
            data (pd.DataFrame): Price data with 'Volume' column

        Returns:
            pd.Series: Volume Ratio values
        """
        volume_ma = data['Volume'].rolling(window=20).mean()
        volume_ratio = data['Volume'] / volume_ma
        return volume_ratio

    def generate_signals(self, data):
        """Generate trading signals based on RSI and MA crossover.

        Args:
            data (pd.DataFrame): Price data

        Returns:
            pd.DataFrame: Data with signals
        """
        try:
            df = data.copy()
            
            # Calculate indicators
            df['RSI'] = self.calculate_rsi(df)
            df['Short_MA'], df['Long_MA'] = self.calculate_moving_averages(df)
            df['MACD'] = self.calculate_macd(df)
            df['Volume_Ratio'] = self.calculate_volume_ratio(df)
            
            # Generate signals
            df['Signal'] = 0  # 0: no signal, 1: buy, -1: sell
            
            # Buy signal: RSI < 50, positive price momentum, and favorable MA position
            price_momentum = df['Close'] > df['Close'].shift(1)  # Price is increasing
            ma_condition = (df['Short_MA'] > df['Long_MA'])
            rsi_condition = (df['RSI'] < 50)
            
            # Debug logging for signal conditions
            logger.debug(f'RSI condition met: {rsi_condition.sum()} times')
            logger.debug(f'Price momentum condition met: {price_momentum.sum()} times')
            logger.debug(f'MA condition met: {ma_condition.sum()} times')
            
            buy_signals = rsi_condition & price_momentum & ma_condition
            df.loc[buy_signals, 'Signal'] = 1
            logger.debug(f'Buy signals generated: {buy_signals.sum()}')
            logger.debug(f'RSI values at buy signals: {df.loc[buy_signals, "RSI"].values}')
            
            # Sell signal: RSI > 70 or Short MA crosses below Long MA
            ma_crossunder = (df['Short_MA'] < df['Long_MA']) & (df['Short_MA'].shift(1) >= df['Long_MA'].shift(1))
            df.loc[(df['RSI'] > 70) | ma_crossunder, 'Signal'] = -1
            
            return df
            
        except Exception as e:
            logger.error(f'Error generating signals: {str(e)}')
            return None

    def backtest(self, data):
        """Perform backtest on historical data.

        Args:
            data (pd.DataFrame): Price data with signals

        Returns:
            dict: Backtest results
        """
        try:
            df = data.copy()
            df['Position'] = df['Signal'].fillna(0)
            df['Returns'] = df['Close'].pct_change()
            df['Strategy_Returns'] = df['Position'].shift(1) * df['Returns']
            
            total_trades = len(df[df['Signal'] != 0])
            winning_trades = len(df[df['Strategy_Returns'] > 0])
            
            results = {
                'Total_Return': df['Strategy_Returns'].sum(),
                'Annual_Return': df['Strategy_Returns'].mean() * 252,
                'Sharpe_Ratio': df['Strategy_Returns'].mean() / df['Strategy_Returns'].std() * np.sqrt(252),
                'Win_Rate': winning_trades / total_trades if total_trades > 0 else 0,
                'Total_Trades': total_trades
            }
            
            return results
            
        except Exception as e:
            logger.error(f'Error in backtest: {str(e)}')
            return None