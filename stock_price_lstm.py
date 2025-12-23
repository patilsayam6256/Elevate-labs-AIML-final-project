# Stock Price Trend Prediction with LSTM
# Complete implementation with data fetching, model training, and visualization

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Deep Learning Libraries
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam

# Data Processing
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import yfinance as yf

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class StockPriceLSTM:
    def __init__(self, stock_ticker='AAPL', lookback=60):
        """
        Initialize Stock Price LSTM predictor
        
        Args:
            stock_ticker (str): Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'MSFT')
            lookback (int): Number of days to look back for prediction
        """
        self.stock_ticker = stock_ticker.upper()
        self.lookback = lookback
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        self.model = None
        self.data = None
        self.train_data = None
        self.test_data = None
        
    def fetch_data(self, start_date=None, end_date=None):
        """
        Fetch historical stock data from Yahoo Finance
        
        Args:
            start_date (str): Start date in format 'YYYY-MM-DD'
            end_date (str): End date in format 'YYYY-MM-DD'
        """
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')
        
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=365*2)).strftime('%Y-%m-%d')
        
        print(f"Fetching {self.stock_ticker} data from {start_date} to {end_date}...")
        
        try:
            self.data = yf.download(self.stock_ticker, start=start_date, end=end_date, progress=False)
            
            if self.data.empty:
                raise ValueError(f"No data found for ticker {self.stock_ticker}")
            
            print(f"✓ Successfully fetched {len(self.data)} days of data")
            print(f"  Date Range: {self.data.index[0].date()} to {self.data.index[-1].date()}")
            print(f"  Price Range: ${self.data['Close'].min():.2f} - ${self.data['Close'].max():.2f}")
            
            return self.data
            
        except Exception as e:
            print(f"✗ Error fetching data: {e}")
            raise
    
    def calculate_technical_indicators(self):
        """Calculate Moving Average and RSI indicators"""
        
        # Simple Moving Average (20-day)
        self.data['SMA_20'] = self.data['Close'].rolling(window=20).mean()
        
        # Exponential Moving Average (20-day)
        self.data['EMA_20'] = self.data['Close'].ewm(span=20).mean()
        
        # RSI (Relative Strength Index)
        delta = self.data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        self.data['RSI'] = 100 - (100 / (1 + rs))
        
        print("\n✓ Technical indicators calculated:")
        print("  - Simple Moving Average (SMA_20)")
        print("  - Exponential Moving Average (EMA_20)")
        print("  - Relative Strength Index (RSI)")
    
    def prepare_data(self, test_size=0.2):
        """
        Prepare data for LSTM model
        
        Args:
            test_size (float): Proportion of data to use for testing
        """
        # Drop NaN values from technical indicators
        data = self.data[['Close']].dropna().copy()
        
        # Normalize the data
        scaled_data = self.scaler.fit_transform(data)
        
        # Create sequences for LSTM
        X, y = [], []
        for i in range(len(scaled_data) - self.lookback):
            X.append(scaled_data[i:(i + self.lookback), 0])
            y.append(scaled_data[i + self.lookback, 0])
        
        X, y = np.array(X), np.array(y)
        
        # Reshape X for LSTM [samples, time steps, features]
        X = np.reshape(X, (X.shape[0], X.shape[1], 1))
        
        # Split into train and test
        split_idx = int(len(X) * (1 - test_size))
        
        self.train_data = (X[:split_idx], y[:split_idx])
        self.test_data = (X[split_idx:], y[split_idx:])
        
        print(f"\n✓ Data prepared:")
        print(f"  Training samples: {len(self.train_data[0])}")
        print(f"  Testing samples: {len(self.test_data[0])}")
        print(f"  Lookback period: {self.lookback} days")
        print(f"  Feature shape: {X.shape[1:]}")
        
        return X, y
    
    def build_model(self, units=50, dropout_rate=0.2):
        """
        Build LSTM model architecture
        
        Args:
            units (int): Number of units in LSTM layers
            dropout_rate (float): Dropout rate for regularization
        """
        self.model = Sequential([
            # First LSTM layer
            LSTM(units=units, return_sequences=True, 
                 input_shape=(self.lookback, 1)),
            Dropout(dropout_rate),
            
            # Second LSTM layer
            LSTM(units=units, return_sequences=True),
            Dropout(dropout_rate),
            
            # Third LSTM layer
            LSTM(units=units, return_sequences=False),
            Dropout(dropout_rate),
            
            # Dense output layer
            Dense(units=25),
            Dense(units=1)
        ])
        
        # Compile model
        optimizer = Adam(learning_rate=0.001)
        self.model.compile(optimizer=optimizer, loss='mean_squared_error', 
                          metrics=['mae'])
        
        print("\n✓ LSTM Model built:")
        print(self.model.summary())
        
        return self.model
    
    def train(self, epochs=50, batch_size=32, validation_split=0.1):
        """
        Train the LSTM model
        
        Args:
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            validation_split (float): Validation split ratio
        """
        if self.train_data is None:
            raise ValueError("Data not prepared. Call prepare_data() first.")
        
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        X_train, y_train = self.train_data
        
        print(f"\n{'='*60}")
        print(f"Training LSTM Model for {self.stock_ticker}")
        print(f"{'='*60}")
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1,
            shuffle=True
        )
        
        return history
    
    def predict(self):
        """Generate predictions on test data"""
        if self.model is None or self.test_data is None:
            raise ValueError("Model not trained or data not prepared.")
        
        X_test, y_test = self.test_data
        
        # Make predictions
        train_predictions = self.model.predict(self.train_data[0], verbose=0)
        test_predictions = self.model.predict(X_test, verbose=0)
        
        # Inverse transform predictions
        train_pred_actual = self.scaler.inverse_transform(train_predictions)
        test_pred_actual = self.scaler.inverse_transform(test_predictions)
        
        y_test_actual = self.scaler.inverse_transform(y_test.reshape(-1, 1))
        
        return train_pred_actual, test_pred_actual, y_test_actual
    
    def evaluate(self):
        """Evaluate model performance"""
        train_pred, test_pred, y_test = self.predict()
        
        # Calculate metrics
        mse = mean_squared_error(y_test, test_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, test_pred)
        r2 = r2_score(y_test, test_pred)
        mape = np.mean(np.abs((y_test - test_pred) / y_test)) * 100
        
        print(f"\n{'='*60}")
        print(f"Model Evaluation Metrics ({self.stock_ticker})")
        print(f"{'='*60}")
        print(f"Mean Absolute Error (MAE):     ${mae:.4f}")
        print(f"Root Mean Squared Error (RMSE): ${rmse:.4f}")
        print(f"Mean Absolute Percentage Error: {mape:.4f}%")
        print(f"R² Score:                       {r2:.4f}")
        print(f"{'='*60}\n")
        
        return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}
    
    def future_prediction(self, days=30):
        """
        Predict future stock prices
        
        Args:
            days (int): Number of days to predict into the future
        """
        if self.model is None or self.data is None:
            raise ValueError("Model not trained or data not available.")
        
        # Get the last lookback days of data
        last_data = self.data[['Close']].iloc[-self.lookback:].values
        scaled_data = self.scaler.transform(last_data)
        
        predictions = []
        current_sequence = scaled_data.copy()
        
        for _ in range(days):
            # Reshape for prediction
            x = current_sequence.reshape(1, self.lookback, 1)
            
            # Predict next price
            next_price = self.model.predict(x, verbose=0)[0, 0]
            predictions.append(next_price)
            
            # Update sequence
            current_sequence = np.append(current_sequence[1:], [[next_price]], axis=0)
        
        # Inverse transform predictions
        predictions = np.array(predictions).reshape(-1, 1)
        predictions_actual = self.scaler.inverse_transform(predictions)
        
        # Create future dates
        last_date = self.data.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=days)
        
        future_df = pd.DataFrame({
            'Date': future_dates,
            'Predicted_Price': predictions_actual.flatten()
        })
        
        print(f"\n{'='*60}")
        print(f"Future Price Predictions ({self.stock_ticker}) - Next {days} Days")
        print(f"{'='*60}")
        print(future_df.to_string(index=False))
        print(f"{'='*60}\n")
        
        return future_df
    
    def plot_results(self):
        """Visualize training results and predictions"""
        train_pred, test_pred, y_test = self.predict()
        
        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        fig.suptitle(f'Stock Price Prediction - {self.stock_ticker}', fontsize=16, fontweight='bold')
        
        # Plot 1: Full Price History
        ax1 = axes[0, 0]
        ax1.plot(self.data.index, self.data['Close'], label='Actual Close Price', linewidth=2)
        ax1.plot(self.data.index[-len(test_pred):], test_pred, label='LSTM Predictions', 
                linewidth=2, linestyle='--', color='red', alpha=0.7)
        ax1.set_title('Stock Price vs LSTM Predictions', fontweight='bold')
        ax1.set_xlabel('Date')
        ax1.set_ylabel('Price ($)')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Test Set Detailed View
        ax2 = axes[0, 1]
        ax2.plot(y_test, label='Actual Price', linewidth=2, marker='o', markersize=4)
        ax2.plot(test_pred, label='Predicted Price', linewidth=2, 
                linestyle='--', marker='s', markersize=4, alpha=0.7)
        ax2.set_title('Test Set: Actual vs Predicted', fontweight='bold')
        ax2.set_xlabel('Days')
        ax2.set_ylabel('Price ($)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Plot 3: Prediction Error Distribution
        ax3 = axes[1, 0]
        errors = (y_test - test_pred).flatten()
        ax3.hist(errors, bins=30, edgecolor='black', alpha=0.7, color='skyblue')
        ax3.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Error')
        ax3.set_title('Prediction Error Distribution', fontweight='bold')
        ax3.set_xlabel('Error ($)')
        ax3.set_ylabel('Frequency')
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
        
        # Plot 4: Technical Indicators
        ax4 = axes[1, 1]
        ax4.plot(self.data.index, self.data['Close'], label='Close Price', linewidth=2)
        ax4.plot(self.data.index, self.data['SMA_20'], label='SMA (20)', 
                linewidth=2, linestyle='--', alpha=0.7)
        ax4.plot(self.data.index, self.data['EMA_20'], label='EMA (20)', 
                linewidth=2, linestyle='--', alpha=0.7)
        ax4.set_title('Price with Moving Averages', fontweight='bold')
        ax4.set_xlabel('Date')
        ax4.set_ylabel('Price ($)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('stock_prediction_analysis.png', dpi=300, bbox_inches='tight')
        print("✓ Visualization saved as 'stock_prediction_analysis.png'")
        plt.show()
    
    def save_model(self, filepath='stock_lstm_model.h5'):
        """Save trained model"""
        if self.model is None:
            raise ValueError("No model to save. Train model first.")
        
        self.model.save(filepath)
        print(f"✓ Model saved to '{filepath}'")
    
    def load_model(self, filepath='stock_lstm_model.h5'):
        """Load trained model"""
        self.model = keras.models.load_model(filepath)
        print(f"✓ Model loaded from '{filepath}'")


# Main execution
if __name__ == "__main__":
    print("\n" + "="*70)
    print("STOCK PRICE TREND PREDICTION WITH LSTM".center(70))
    print("="*70 + "\n")
    
    # Initialize predictor
    predictor = StockPriceLSTM(stock_ticker='AAPL', lookback=60)
    
    # Fetch data
    predictor.fetch_data()
    
    # Calculate technical indicators
    predictor.calculate_technical_indicators()
    
    # Prepare data
    predictor.prepare_data(test_size=0.2)
    
    # Build model
    predictor.build_model(units=50, dropout_rate=0.2)
    
    # Train model
    history = predictor.train(epochs=50, batch_size=32)
    
    # Evaluate
    metrics = predictor.evaluate()
    
    # Plot results
    predictor.plot_results()
    
    # Future predictions
    future_predictions = predictor.future_prediction(days=30)
    
    # Save model
    predictor.save_model('apple_lstm_model.h5')
    
    print("✓ Project completed successfully!")
