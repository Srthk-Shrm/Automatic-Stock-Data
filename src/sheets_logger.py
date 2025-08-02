import pandas as pd
from google.oauth2.credentials import Credentials
from google.oauth2 import service_account
from googleapiclient.discovery import build
from datetime import datetime
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SheetsLogger:
    def __init__(self, credentials_path, spreadsheet_id):
        """Initialize Google Sheets logger.

        Args:
            credentials_path (str): Path to Google Sheets API credentials file
            spreadsheet_id (str): ID of the Google Spreadsheet
        """
        self.spreadsheet_id = spreadsheet_id
        self.service = self._initialize_service(credentials_path)
        self.sheet_names = {
            'trade_log': 'Trade Log',
            'summary': 'Summary P&L',
            'analytics': 'Analytics'
        }
        self._setup_sheets()

    def _initialize_service(self, credentials_path):
        """Initialize Google Sheets API service."""
        try:
            credentials = service_account.Credentials.from_service_account_file(
                credentials_path,
                scopes=['https://www.googleapis.com/auth/spreadsheets']
            )
            return build('sheets', 'v4', credentials=credentials)
        except Exception as e:
            logger.error(f'Error initializing Google Sheets service: {str(e)}')
            return None

    def _setup_sheets(self):
        """Create necessary sheets if they don't exist."""
        try:
            # Get existing sheets
            sheet_metadata = self.service.spreadsheets().get(
                spreadsheetId=self.spreadsheet_id
            ).execute()
            existing_sheets = [sheet['properties']['title'] for sheet in sheet_metadata['sheets']]

            # Create headers for new sheets
            headers = {
                'Trade Log': [
                    ['Date', 'Symbol', 'Action', 'Price', 'Quantity', 'P&L', 'RSI', 
                     'Short MA', 'Long MA', 'ML Prediction', 'ML Probability']
                ],
                'Summary P&L': [
                    ['Symbol', 'Total Trades', 'Winning Trades', 'Win Rate', 
                     'Total P&L', 'Average P&L per Trade']
                ],
                'Analytics': [
                    ['Date', 'Symbol', 'Strategy Performance', 'ML Model Accuracy', 
                     'Current Position', 'Risk Metrics']
                ]
            }

            # Create sheets and headers if they don't exist
            for sheet_name in self.sheet_names.values():
                if sheet_name not in existing_sheets:
                    self._create_sheet(sheet_name, headers[sheet_name])
                    logger.info(f'Created sheet: {sheet_name}')

        except Exception as e:
            logger.error(f'Error setting up sheets: {str(e)}')

    def _create_sheet(self, sheet_name, headers):
        """Create a new sheet with headers."""
        try:
            # Create new sheet
            body = {
                'requests': [{
                    'addSheet': {
                        'properties': {'title': sheet_name}
                    }
                }]
            }
            self.service.spreadsheets().batchUpdate(
                spreadsheetId=self.spreadsheet_id,
                body=body
            ).execute()

            # Add headers
            self.service.spreadsheets().values().update(
                spreadsheetId=self.spreadsheet_id,
                range=f'{sheet_name}!A1',
                valueInputOption='RAW',
                body={'values': headers}
            ).execute()

        except Exception as e:
            logger.error(f'Error creating sheet {sheet_name}: {str(e)}')

    def log_trade(self, trade_data):
        """Log a new trade.

        Args:
            trade_data (dict): Trade information including date, symbol, action, price, etc.
        """
        try:
            row = [
                trade_data['date'],
                trade_data['symbol'],
                trade_data['action'],
                trade_data['price'],
                trade_data['quantity'],
                trade_data.get('pnl', 0),
                trade_data.get('rsi', ''),
                trade_data.get('short_ma', ''),
                trade_data.get('long_ma', ''),
                trade_data.get('ml_prediction', ''),
                trade_data.get('ml_probability', '')
            ]

            self.service.spreadsheets().values().append(
                spreadsheetId=self.spreadsheet_id,
                range=f'{self.sheet_names["trade_log"]}!A1',
                valueInputOption='RAW',
                insertDataOption='INSERT_ROWS',
                body={'values': [row]}
            ).execute()
            logger.info(f'Logged trade for {trade_data["symbol"]}')

        except Exception as e:
            logger.error(f'Error logging trade: {str(e)}')

    def log_summary(self, summary_data):
        """Log summary P&L information.

        Args:
            summary_data (dict): Summary information including total trades, win rate, etc.
        """
        try:
            row = [
                summary_data['symbol'],
                summary_data['total_trades'],
                summary_data['winning_trades'],
                f"{summary_data['win_rate']:.2%}",
                f"{summary_data['total_pnl']:.2f}",
                f"{summary_data['avg_pnl_per_trade']:.2f}"
            ]

            self.service.spreadsheets().values().append(
                spreadsheetId=self.spreadsheet_id,
                range=f'{self.sheet_names["summary"]}!A1',
                valueInputOption='RAW',
                insertDataOption='INSERT_ROWS',
                body={'values': [row]}
            ).execute()
            logger.info(f'Logged summary for {summary_data["symbol"]}')

        except Exception as e:
            logger.error(f'Error logging summary: {str(e)}')

    def log_analytics(self, analytics_data):
        """Log strategy and ML model analytics.

        Args:
            analytics_data (dict): Analytics information including performance metrics
        """
        try:
            row = [
                analytics_data['date'],
                analytics_data['symbol'],
                analytics_data['strategy_performance'],
                analytics_data['ml_model_accuracy'],
                analytics_data['current_position'],
                analytics_data['risk_metrics']
            ]

            self.service.spreadsheets().values().append(
                spreadsheetId=self.spreadsheet_id,
                range=f'{self.sheet_names["analytics"]}!A1',
                valueInputOption='RAW',
                insertDataOption='INSERT_ROWS',
                body={'values': [row]}
            ).execute()
            logger.info(f'Logged analytics for {analytics_data["symbol"]}')

        except Exception as e:
            logger.error(f'Error logging analytics: {str(e)}')