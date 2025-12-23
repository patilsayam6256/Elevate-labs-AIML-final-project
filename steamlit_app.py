import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(page_title="Stock Price Prediction", layout="wide", initial_sidebar_state="expanded")

# Custom CSS
st.markdown("""
    <style>
    .main { padding: 2rem; }
    .metric-card { background-color: #f0f2f6; padding: 1rem; border-radius: 0.5rem; margin: 0.5rem 0; }
    </style>
    """, unsafe_allow_html=True)

# Title and description
st.title("📈 Stock Price Trend Prediction with LSTM")
st.markdown("---")

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    
    stock_ticker = st.text_input("Stock Ticker", value="AAPL", help="e.g., AAPL, GOOGL, MSFT, TSLA")
    
    col1, col2 = st.columns(2)
    with col1:
        lookback = st.slider("Lookback Period (days)", 30, 120, 60, help="Number of days to look back")
    with col2:
        test_size = st.slider("Test Split (%)", 10, 30, 20)
    
    st.markdown("---")
    st.subheader("Model Parameters")
    
    col3, col4 = st.columns(2)
    with col3:
        units = st.slider("LSTM Units", 32, 128, 50)
    with col4:
        dropout_rate = st.slider("Dropout Rate", 0.0, 0.5, 0.2)
    
    epochs = st.slider("Training Epochs", 10, 100, 50)
    batch_size = st.slider("Batch Size", 8, 64, 32)
    
    st.markdown("---")
    st.subheader("Prediction")
    future_days = st.slider("Days to Predict", 5, 60, 30)

# Main content
tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Data Overview", "🤖 Model Training", "📈 Predictions", "🔍 Analysis", "ℹ️ About"])

with tab1:
    st.subheader("Data Fetching & Preprocessing")
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        date_range = st.radio("Date Range", ["1 Year", "2 Years", "5 Years", "Custom"])
        
        if date_range == "Custom":
            start_date = st.date_input("Start Date", value=datetime.now() - timedelta(days=365))
            end_date = st.date_input("End Date", value=datetime.now())
        else:
            days_map = {"1 Year": 365, "2 Years": 730, "5 Years": 1825}
            start_date = datetime.now() - timedelta(days=days_map[date_range])
            end_date = datetime.now()
    
    with col1:
        if st.button("📥 Fetch Data", use_container_width=True):
            try:
                with st.spinner(f"Fetching {stock_ticker} data..."):
                    data = yf.download(stock_ticker, start=start_date, end=end_date, progress=False)
                    
                    st.session_state.data = data
                    st.success(f"✓ Successfully fetched {len(data)} trading days")
                    
                    # Display statistics
                    col_a, col_b, col_c, col_d = st.columns(4)
                    with col_a:
                        st.metric("Current Price", f"${data['Close'].iloc[-1]:.2f}")
                    with col_b:
                        st.metric("High (Period)", f"${data['Close'].max():.2f}")
                    with col_c:
                        st.metric("Low (Period)", f"${data['Close'].min():.2f}")
                    with col_d:
                        st.metric("Avg Volume", f"{data['Volume'].mean():.0f}")
                    
                    # Price chart
                    fig, ax = plt.subplots(figsize=(12, 4))
                    ax.plot(data.index, data['Close'], linewidth=2, color='#1f77b4')
                    ax.fill_between(data.index, data['Close'], alpha=0.3, color='#1f77b4')
                    ax.set_title(f'{stock_ticker} Price History', fontweight='bold', fontsize=14)
                    ax.set_xlabel('Date')
                    ax.set_ylabel('Price ($)')
                    ax.grid(True, alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig)
                    
                    # Data summary
                    st.subheader("Data Summary")
                    st.dataframe(data.describe().T, use_container_width=True)
                    
            except Exception as e:
                st.error(f"❌ Error fetching data: {e}")

with tab2:
    st.subheader("🤖 LSTM Model Training")
    
    if 'data' not in st.session_state:
        st.warning("⚠️ Please fetch data first in the 'Data Overview' tab")
    else:
        data = st.session_state.data
        
        if st.button("🚀 Start Training", use_container_width=True):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            try:
                # Data preparation
                status_text.text("Preparing data...")
                progress_bar.progress(10)
                
                close_prices = data[['Close']].dropna()
                scaler = MinMaxScaler(feature_range=(0, 1))
                scaled_data = scaler.fit_transform(close_prices)
                
                # Create sequences
                X, y = [], []
                for i in range(len(scaled_data) - lookback):
                    X.append(scaled_data[i:(i + lookback), 0])
                    y.append(scaled_data[i + lookback, 0])
                
                X, y = np.array(X), np.array(y)
                X = np.reshape(X, (X.shape[0], X.shape[1], 1))
                
                split_idx = int(len(X) * (1 - test_size / 100))
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]
                
                st.session_state.scaler = scaler
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
                
                st.info(f"✓ Data prepared: {len(X_train)} training samples, {len(X_test)} test samples")
                progress_bar.progress(20)
                
                # Build model
                status_text.text("Building LSTM model...")
                progress_bar.progress(30)
                
                model = Sequential([
                    LSTM(units=units, return_sequences=True, input_shape=(lookback, 1)),
                    Dropout(dropout_rate),
                    LSTM(units=units, return_sequences=True),
                    Dropout(dropout_rate),
                    LSTM(units=units, return_sequences=False),
                    Dropout(dropout_rate),
                    Dense(units=25),
                    Dense(units=1)
                ])
                
                model.compile(optimizer=Adam(learning_rate=0.001), 
                            loss='mean_squared_error', metrics=['mae'])
                
                st.info("✓ Model built successfully")
                progress_bar.progress(40)
                
                # Train model
                status_text.text("Training model (this may take a while)...")
                progress_bar.progress(50)
                
                history = model.fit(
                    X_train, y_train,
                    epochs=epochs,
                    batch_size=batch_size,
                    validation_split=0.1,
                    verbose=0
                )
                
                st.session_state.model = model
                st.session_state.data_ready = True
                
                progress_bar.progress(100)
                status_text.text("✓ Training complete!")
                
                st.success("✓ Model trained successfully!")
                
                # Plot training history
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
                
                ax1.plot(history.history['loss'], label='Training Loss')
                ax1.plot(history.history['val_loss'], label='Validation Loss')
                ax1.set_title('Model Loss', fontweight='bold')
                ax1.set_xlabel('Epoch')
                ax1.set_ylabel('Loss')
                ax1.legend()
                ax1.grid(True, alpha=0.3)
                
                ax2.plot(history.history['mae'], label='Training MAE')
                ax2.plot(history.history['val_mae'], label='Validation MAE')
                ax2.set_title('Model MAE', fontweight='bold')
                ax2.set_xlabel('Epoch')
                ax2.set_ylabel('MAE')
                ax2.legend()
                ax2.grid(True, alpha=0.3)
                
                plt.tight_layout()
                st.pyplot(fig)
                
                # Evaluation metrics
                st.subheader("📊 Model Performance")
                
                train_pred = model.predict(X_train, verbose=0)
                test_pred = model.predict(X_test, verbose=0)
                
                train_pred = scaler.inverse_transform(train_pred)
                test_pred = scaler.inverse_transform(test_pred)
                y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
                
                mse = mean_squared_error(y_test_actual, test_pred)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(y_test_actual, test_pred)
                r2 = r2_score(y_test_actual, test_pred)
                mape = np.mean(np.abs((y_test_actual - test_pred) / y_test_actual)) * 100
                
                col1, col2, col3, col4, col5 = st.columns(5)
                with col1:
                    st.metric("MAE", f"${mae:.4f}")
                with col2:
                    st.metric("RMSE", f"${rmse:.4f}")
                with col3:
                    st.metric("MAPE", f"{mape:.2f}%")
                with col4:
                    st.metric("R² Score", f"{r2:.4f}")
                with col5:
                    st.metric("Epochs", epochs)
                
            except Exception as e:
                st.error(f"❌ Training error: {e}")

with tab3:
    st.subheader("📈 Price Predictions")
    
    if 'model' not in st.session_state:
        st.warning("⚠️ Please train the model first in the 'Model Training' tab")
    else:
        model = st.session_state.model
        scaler = st.session_state.scaler
        data = st.session_state.data
        
        # Test set predictions
        st.subheader("Test Set Predictions")
        
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        
        test_pred = model.predict(X_test, verbose=0)
        test_pred = scaler.inverse_transform(test_pred)
        y_test_actual = scaler.inverse_transform(y_test.reshape(-1, 1))
        
        fig, ax = plt.subplots(figsize=(12, 5))
        x_range = range(len(y_test_actual))
        ax.plot(x_range, y_test_actual, label='Actual Price', linewidth=2, marker='o', markersize=4)
        ax.plot(x_range, test_pred, label='Predicted Price', linewidth=2, linestyle='--', 
               marker='s', markersize=4, alpha=0.7)
        ax.set_title(f'{stock_ticker} - Test Set Predictions', fontweight='bold', fontsize=14)
        ax.set_xlabel('Days')
        ax.set_ylabel('Price ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)
        
        # Future predictions
        st.subheader(f"Future Price Predictions (Next {future_days} Days)")
        
        last_data = data[['Close']].iloc[-lookback:].values
        scaled_data = scaler.transform(last_data)
        
        future_predictions = []
        current_sequence = scaled_data.copy()
        
        for _ in range(future_days):
            x = current_sequence.reshape(1, lookback, 1)
            next_price = model.predict(x, verbose=0)[0, 0]
            future_predictions.append(next_price)
            current_sequence = np.append(current_sequence[1:], [[next_price]], axis=0)
        
        future_pred = np.array(future_predictions).reshape(-1, 1)
        future_pred_actual = scaler.inverse_transform(future_pred)
        
        last_date = data.index[-1]
        future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=future_days)
        
        future_df = pd.DataFrame({
            'Date': future_dates,
            'Predicted Price': future_pred_actual.flatten()
        })
        
        # Display future predictions table
        st.dataframe(future_df.set_index('Date'), use_container_width=True)
        
        # Plot future predictions with historical data
        fig, ax = plt.subplots(figsize=(12, 5))
        
        # Historical data
        ax.plot(data.index[-90:], data['Close'].iloc[-90:], label='Historical Price', 
               linewidth=2, color='#1f77b4')
        
        # Future predictions
        ax.plot(future_dates, future_pred_actual, label='Predicted Price', 
               linewidth=2, linestyle='--', color='#ff7f0e', marker='o')
        
        ax.axvline(x=last_date, color='red', linestyle=':', linewidth=2, label='Today')
        ax.set_title(f'{stock_ticker} - Price Forecast', fontweight='bold', fontsize=14)
        ax.set_xlabel('Date')
        ax.set_ylabel('Price ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

with tab4:
    st.subheader("🔍 Detailed Analysis")
    
    if 'data' not in st.session_state:
        st.warning("⚠️ Please fetch data first in the 'Data Overview' tab")
    else:
        data = st.session_state.data
        
        # Technical indicators
        data['SMA_20'] = data['Close'].rolling(window=20).mean()
        data['EMA_20'] = data['Close'].ewm(span=20).mean()
        
        # RSI
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        data['RSI'] = 100 - (100 / (1 + rs))
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Moving Averages")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(data.index[-100:], data['Close'].iloc[-100:], label='Close Price', linewidth=2)
            ax.plot(data.index[-100:], data['SMA_20'].iloc[-100:], label='SMA (20)', 
                   linestyle='--', linewidth=2)
            ax.plot(data.index[-100:], data['EMA_20'].iloc[-100:], label='EMA (20)', 
                   linestyle='--', linewidth=2)
            ax.set_title('Price with Moving Averages', fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel('Price ($)')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
        
        with col2:
            st.subheader("RSI (Relative Strength Index)")
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.plot(data.index[-100:], data['RSI'].iloc[-100:], label='RSI (14)', linewidth=2)
            ax.axhline(y=70, color='r', linestyle='--', linewidth=1, label='Overbought (70)')
            ax.axhline(y=30, color='g', linestyle='--', linewidth=1, label='Oversold (30)')
            ax.fill_between(data.index[-100:], 30, 70, alpha=0.1, color='gray')
            ax.set_title('RSI Indicator', fontweight='bold')
            ax.set_xlabel('Date')
            ax.set_ylabel('RSI')
            ax.set_ylim(0, 100)
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
        
        # Volume analysis
        st.subheader("Trading Volume")
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.bar(data.index[-100:], data['Volume'].iloc[-100:], alpha=0.7, color='#1f77b4')
        ax.set_title('Trading Volume', fontweight='bold')
        ax.set_xlabel('Date')
        ax.set_ylabel('Volume')
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        st.pyplot(fig)

with tab5:
    st.markdown("""
    ## About This Application
    
    This application uses **LSTM (Long Short-Term Memory)** neural networks to predict stock prices.
    
    ### How It Works:
    
    1. **Data Fetching**: Retrieves historical stock data using Yahoo Finance API
    2. **Preprocessing**: Normalizes data using MinMaxScaler for better model performance
    3. **Feature Engineering**: Creates sequences of historical prices for LSTM input
    4. **Model Architecture**:
       - 3 LSTM layers with dropout for regularization
       - 2 Dense layers for output
       - Adam optimizer with MSE loss
    5. **Training**: Trains on historical data with validation monitoring
    6. **Prediction**: Makes predictions on test set and forecasts future prices
    
    ### Key Metrics:
    
    - **MAE**: Mean Absolute Error
    - **RMSE**: Root Mean Squared Error
    - **MAPE**: Mean Absolute Percentage Error
    - **R² Score**: Coefficient of determination
    
    ### Technical Indicators:
    
    - **SMA (Simple Moving Average)**: 20-day average
    - **EMA (Exponential Moving Average)**: 20-day exponential average
    - **RSI (Relative Strength Index)**: Momentum oscillator
    
    ### Disclaimer:
    
    ⚠️ This tool is for educational purposes only. Stock price predictions are not guaranteed and 
    involve significant risk. Always consult financial advisors before making investment decisions.
    
    ### Technologies Used:
    
    - **Python** 3.8+
    - **TensorFlow/Keras** for deep learning
    - **yfinance** for data fetching
    - **scikit-learn** for preprocessing
    - **Streamlit** for web interface
    - **Pandas & NumPy** for data manipulation
    - **Matplotlib** for visualizations
    
    ---
    
    **Author**: AI/ML Enthusiast  
    **Last Updated**: December 2024  
    **Version**: 1.0
    """)

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center; color: #888;'>
        <small>Built with ❤️ using Streamlit | Stock Price Prediction with LSTM</small>
    </div>
    """, unsafe_allow_html=True)
