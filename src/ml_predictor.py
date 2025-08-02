import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class MLPredictor:
    def __init__(self):
        self.dt_model = DecisionTreeClassifier(random_state=42)
        self.lr_model = LogisticRegression(random_state=42)
        self.selected_model = None
        self.feature_columns = None

    def prepare_features(self, data):
        """Prepare features for ML model.

        Args:
            data (pd.DataFrame): Data with technical indicators

        Returns:
            tuple: (X, y) features and target variables
        """
        try:
            df = data.copy()
            
            # Create target variable (1 if price goes up next day, 0 if down)
            df['Target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
            
            # Additional features
            df['MACD'] = df['Short_MA'] - df['Long_MA']
            df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
            df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
            
            # Select features
            self.feature_columns = ['RSI', 'MACD', 'Volume_Ratio']
            
            # Remove rows with NaN values
            df = df.dropna()
            
            X = df[self.feature_columns]
            y = df['Target']
            
            return X, y
            
        except Exception as e:
            logger.error(f'Error preparing features: {str(e)}')
            return None, None

    def train_models(self, X, y):
        """Train both Decision Tree and Logistic Regression models.

        Args:
            X (pd.DataFrame): Feature matrix
            y (pd.Series): Target variable

        Returns:
            dict: Training results
        """
        try:
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            
            # Train Decision Tree
            self.dt_model.fit(X_train, y_train)
            dt_pred = self.dt_model.predict(X_test)
            dt_accuracy = accuracy_score(y_test, dt_pred)
            
            # Train Logistic Regression
            self.lr_model.fit(X_train, y_train)
            lr_pred = self.lr_model.predict(X_test)
            lr_accuracy = accuracy_score(y_test, lr_pred)
            
            # Select better model
            if dt_accuracy > lr_accuracy:
                self.selected_model = self.dt_model
                best_accuracy = dt_accuracy
                model_name = 'Decision Tree'
            else:
                self.selected_model = self.lr_model
                best_accuracy = lr_accuracy
                model_name = 'Logistic Regression'
            
            results = {
                'dt_accuracy': dt_accuracy,
                'lr_accuracy': lr_accuracy,
                'selected_model': model_name,
                'best_accuracy': best_accuracy
            }
            
            logger.info(f'Model training completed. Best model: {model_name} with accuracy: {best_accuracy:.2f}')
            return results
            
        except Exception as e:
            logger.error(f'Error training models: {str(e)}')
            return None

    def predict_next_movement(self, current_data):
        """Predict next day's price movement.

        Args:
            current_data (pd.DataFrame): Current market data

        Returns:
            tuple: (prediction, probability)
        """
        try:
            if self.selected_model is None:
                logger.error('Model not trained yet')
                return None, None
                
            features = current_data[self.feature_columns].iloc[-1:]
            prediction = self.selected_model.predict(features)
            probability = self.selected_model.predict_proba(features)[0]
            
            return prediction[0], probability
            
        except Exception as e:
            logger.error(f'Error making prediction: {str(e)}')
            return None, None