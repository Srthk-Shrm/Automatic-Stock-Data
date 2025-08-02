# Algorithmic Trading System

A Python-based algorithmic trading system that implements RSI and Moving Average crossover strategies, with machine learning predictions and Google Sheets integration for trade logging and analytics.

## Features

- Data fetching from Yahoo Finance API for NIFTY 50 stocks
- Technical analysis using RSI and Moving Average crossover strategy
- Machine learning predictions using Decision Tree and Logistic Regression
- Automated trade logging and analytics in Google Sheets
- Backtesting capabilities with performance metrics

## Project Structure

```
├── src/
│   ├── data_fetcher.py    # Fetches stock data from Yahoo Finance
│   ├── strategy.py        # Implements trading strategy and backtesting
│   ├── ml_predictor.py    # ML models for price movement prediction
│   ├── sheets_logger.py   # Google Sheets integration for logging
│   └── algo_trader.py     # Main algorithm runner
├── requirements.txt       # Python dependencies
├── .env.example          # Example environment variables
└── README.md             # Project documentation
```

## Setup Instructions

1. Clone the repository and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set up Google Sheets API:
   - Create a new project in Google Cloud Console
   - Enable Google Sheets API
   - Create service account credentials
   - Download the credentials JSON file
   - Create a new Google Spreadsheet and share it with the service account email

3. Configure environment variables:
   ```bash
   cp .env.example .env
   ```
   Edit `.env` file with your Google Sheets credentials path and spreadsheet ID

4. Run the trading system:
   ```bash
   python src/algo_trader.py
   ```

## Trading Strategy

### Entry Conditions
- RSI below 30 (oversold)
- 20-day Moving Average crosses above 50-day Moving Average

### Exit Conditions
- RSI above 70 (overbought)
- 20-day Moving Average crosses below 50-day Moving Average

## Machine Learning Component

- Features: RSI, MACD, Volume Ratio
- Models: Decision Tree and Logistic Regression
- Prediction: Next-day price movement (Up/Down)
- Performance metrics tracked in Google Sheets

## Google Sheets Integration

### Sheets Structure
1. Trade Log
   - Date, Symbol, Action, Price, Quantity, P&L
   - Technical indicators and ML predictions

2. Summary P&L
   - Total trades, win rate, total P&L
   - Average P&L per trade

3. Analytics
   - Strategy performance
   - ML model accuracy
   - Risk metrics

## Error Handling and Logging

- Comprehensive error handling throughout the system
- Detailed logging for debugging and monitoring
- Failed operations are logged and reported

## Future Improvements

1. Add more technical indicators and strategies
2. Implement risk management rules
3. Add real-time alerts via email/SMS
4. Expand ML features and model options
5. Add portfolio optimization capabilities

## Dependencies

- pandas: Data manipulation and analysis
- yfinance: Yahoo Finance API wrapper
- scikit-learn: Machine learning models
- google-api-python-client: Google Sheets API
- python-dotenv: Environment variable management

## Disclaimer

This is a prototype trading system for educational purposes. Always perform thorough testing and risk assessment before using any trading system with real money.