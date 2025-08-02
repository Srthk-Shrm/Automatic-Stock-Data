from data_fetcher import DataFetcher
from strategy import TradingStrategy
from ml_predictor import MLPredictor
from sheets_logger import SheetsLogger
from datetime import datetime
import logging
import os
import numpy as np
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AlgoTrader:
    def __init__(self):
        """Initialize the algorithmic trading system."""
        self.data_fetcher = DataFetcher()
        self.strategy = TradingStrategy()
        self.ml_predictor = MLPredictor()
        
        # Initialize Google Sheets logger
        credentials_path = os.getenv('GOOGLE_SHEETS_CREDENTIALS_PATH')
        spreadsheet_id = os.getenv('SPREADSHEET_ID')
        self.sheets_logger = SheetsLogger(credentials_path, spreadsheet_id)
        
        self.current_positions = {}

    def run_strategy(self):
        """Execute the trading strategy for all stocks."""
        try:
            # Fetch data for all stocks
            stock_data = self.data_fetcher.fetch_multiple_stocks()
            
            for symbol, data in stock_data.items():
                logger.info(f'Processing {symbol}')
                
                # Generate trading signals
                signals_df = self.strategy.generate_signals(data)
                if signals_df is None:
                    continue
                
                # Train ML model
                X, y = self.ml_predictor.prepare_features(signals_df)
                if X is not None and y is not None:
                    ml_results = self.ml_predictor.train_models(X, y)
                else:
                    ml_results = None
                
                # Get all signals
                signals = signals_df['Signal'].values
                logger.debug(f'All signals for {symbol}: {signals}')
                logger.debug(f'Number of buy signals: {len(signals[signals == 1])}')
                logger.debug(f'Number of sell signals: {len(signals[signals == -1])}')
                
                # Get latest signal
                latest_signal = signals_df['Signal'].iloc[-1]
                logger.debug(f'Latest signal for {symbol}: {latest_signal}')
                
                # Get ML prediction
                ml_prediction, ml_probability = self.ml_predictor.predict_next_movement(signals_df)
                
                # Execute trades for all signals
                for i in range(len(signals_df)):
                    signal = signals_df['Signal'].iloc[i]
                    if signal != 0:
                        logger.debug(f'Executing trade for {symbol} at index {i} with signal {signal}')
                        trade_data = signals_df.iloc[i:i+1]
                        self._execute_trade(symbol, trade_data, signal, ml_prediction, ml_probability)
                    else:
                        logger.debug(f'No trade signal for {symbol} at index {i}')
                
                # Run backtest
                backtest_results = self.strategy.backtest(signals_df)
                if backtest_results:
                    self._log_results(symbol, signals_df, backtest_results, ml_results)
                
        except Exception as e:
            logger.error(f'Error in strategy execution: {str(e)}')

    def _execute_trade(self, symbol, data, signal, ml_prediction, ml_probability):
        """Execute and log a trade.

        Args:
            symbol (str): Stock symbol
            data (pd.DataFrame): Price data with signals
            signal (int): Trading signal
            ml_prediction (int): ML model prediction
            ml_probability (float): ML prediction probability
        """
        try:
            current_price = data['Close'].iloc[-1]
            quantity = 100  # Example fixed quantity
            
            action = 'BUY' if signal == 1 else 'SELL'
            
            # Calculate P&L if closing position
            pnl = 0
            if symbol in self.current_positions:
                entry_price = self.current_positions[symbol]['price']
                pnl = (current_price - entry_price) * quantity
                if action == 'SELL':
                    del self.current_positions[symbol]
            elif action == 'BUY':
                self.current_positions[symbol] = {
                    'price': current_price,
                    'quantity': quantity
                }
            
            # Log trade
            trade_data = {
                'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'symbol': symbol,
                'action': action,
                'price': float(current_price),
                'quantity': quantity,
                'pnl': float(pnl),
                'rsi': float(data['RSI'].iloc[-1]),
                'short_ma': float(data['Short_MA'].iloc[-1]),
                'long_ma': float(data['Long_MA'].iloc[-1]),
                'macd': float(data['MACD'].iloc[-1]) if not np.isnan(data['MACD'].iloc[-1]) else 0.0,
                'volume_ratio': float(data['Volume_Ratio'].iloc[-1]) if not np.isnan(data['Volume_Ratio'].iloc[-1]) else 0.0,
                'ml_prediction': 'Up' if ml_prediction == 1 else 'Down',
                'ml_probability': float(ml_probability[0]) if isinstance(ml_probability, (list, np.ndarray)) else float(ml_probability)
            }
            
            logger.info(f'Executing trade: {trade_data}')
            self.sheets_logger.log_trade(trade_data)
            
        except Exception as e:
            logger.error(f'Error executing trade: {str(e)}')

    def _log_results(self, symbol, data, backtest_results, ml_results):
        """Log trading results and analytics.

        Args:
            symbol (str): Stock symbol
            data (pd.DataFrame): Price data with signals
            backtest_results (dict): Results from backtesting
            ml_results (dict): Results from ML model training
        """
        try:
            # Log summary P&L
            summary_data = {
                'symbol': symbol,
                'total_trades': backtest_results['Total_Trades'],
                'winning_trades': int(backtest_results['Total_Trades'] * backtest_results['Win_Rate']),
                'win_rate': backtest_results['Win_Rate'],
                'total_pnl': backtest_results['Total_Return'],
                'avg_pnl_per_trade': backtest_results['Total_Return'] / backtest_results['Total_Trades']
                if backtest_results['Total_Trades'] > 0 else 0
            }
            self.sheets_logger.log_summary(summary_data)
            
            # Log analytics
            analytics_data = {
                'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'symbol': symbol,
                'strategy_performance': f"Sharpe: {backtest_results['Sharpe_Ratio']:.2f}, Annual Return: {backtest_results['Annual_Return']:.2%}",
                'ml_model_accuracy': f"{ml_results['best_accuracy']:.2%}" if ml_results else 'N/A',
                'current_position': 'Long' if symbol in self.current_positions else 'None',
                'risk_metrics': f"Win Rate: {backtest_results['Win_Rate']:.2%}"
            }
            self.sheets_logger.log_analytics(analytics_data)
            
        except Exception as e:
            logger.error(f'Error logging results: {str(e)}')

if __name__ == '__main__':
    trader = AlgoTrader()
    trader.run_strategy()