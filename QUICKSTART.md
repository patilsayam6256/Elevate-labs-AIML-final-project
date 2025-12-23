# Stock Price LSTM Prediction - Quick Start Guide

## Getting Started in 5 Minutes

### Step 1: Install Dependencies (2 min)

```bash
# Clone or download the project
cd stock-price-lstm-prediction

# Install all required packages
pip install -r requirements.txt
```

### Step 2: Choose Your Approach

#### **Option A: Interactive Streamlit Dashboard (Easiest)**

```bash
streamlit run streamlit_app.py
```

**What you'll see:**
- 📊 Data Overview tab - Fetch and visualize stock data
- 🤖 Model Training tab - Train LSTM with custom parameters
- 📈 Predictions tab - View predictions and forecasts
- 🔍 Analysis tab - Technical indicators
- ℹ️ About tab - Project information

**Steps:**
1. Open the app (automatically opens in browser)
2. Enter stock ticker (e.g., AAPL, GOOGL, MSFT, TSLA)
3. Click "Fetch Data" to download historical prices
4. Adjust model parameters in sidebar
5. Click "Start Training" to train the model
6. View predictions and analysis in the Predictions tab

---

#### **Option B: Python Script (Full Control)**

```python
from stock_price_lstm import StockPriceLSTM

# 1. Initialize
predictor = StockPriceLSTM(stock_ticker='AAPL', lookback=60)

# 2. Fetch data
predictor.fetch_data()

# 3. Calculate indicators
predictor.calculate_technical_indicators()

# 4. Prepare data
predictor.prepare_data(test_size=0.2)

# 5. Build model
predictor.build_model(units=50, dropout_rate=0.2)

# 6. Train
history = predictor.train(epochs=50, batch_size=32)

# 7. Evaluate
metrics = predictor.evaluate()

# 8. Visualize
predictor.plot_results()

# 9. Predict future
future = predictor.future_prediction(days=30)

# 10. Save
predictor.save_model('my_model.h5')
```

---

#### **Option C: Jupyter Notebook (Best for Learning)**

```bash
jupyter notebook
```

Create a new cell with the code from Option B above.

---

## Common Use Cases

### Use Case 1: Predict Tomorrow's Price

```python
from stock_price_lstm import StockPriceLSTM

predictor = StockPriceLSTM('AAPL', lookback=60)
predictor.fetch_data()
predictor.prepare_data()
predictor.build_model()
predictor.train(epochs=30)  # Quick training

# Predict just 1 day
future = predictor.future_prediction(days=1)
print(f"Tomorrow's predicted price: ${future['Predicted_Price'].iloc[0]:.2f}")
```

### Use Case 2: Compare Multiple Stocks

```python
stocks = ['AAPL', 'GOOGL', 'MSFT', 'TSLA']

for ticker in stocks:
    predictor = StockPriceLSTM(ticker)
    predictor.fetch_data()
    predictor.prepare_data()
    predictor.build_model()
    predictor.train(epochs=50)
    metrics = predictor.evaluate()
    print(f"{ticker}: RMSE=${metrics['RMSE']:.2f}, MAPE={metrics['MAPE']:.2f}%")
```

### Use Case 3: Long-term Forecast (90 Days)

```python
predictor = StockPriceLSTM('AAPL')
predictor.fetch_data()
predictor.prepare_data()
predictor.build_model(units=100)
predictor.train(epochs=100)

# Predict next 90 days
future = predictor.future_prediction(days=90)
print(future.tail(10))  # Show last 10 days
```

### Use Case 4: Use Your Own Stock List

```python
my_stocks = {
    'Tech': ['AAPL', 'GOOGL', 'MSFT'],
    'EV': ['TSLA', 'LCID'],
    'Finance': ['JPM', 'BAC']
}

for sector, tickers in my_stocks.items():
    print(f"\n{sector} Sector Predictions:")
    for ticker in tickers:
        try:
            predictor = StockPriceLSTM(ticker, lookback=60)
            predictor.fetch_data()
            predictor.prepare_data()
            predictor.build_model()
            predictor.train(epochs=40)
            future = predictor.future_prediction(days=7)
            print(f"  {ticker}: {future['Predicted_Price'].iloc[-1]:.2f}")
        except:
            print(f"  {ticker}: Data error")
```

---

## Parameter Tuning Guide

### When to Change Parameters:

| Situation | Action | Why |
|-----------|--------|-----|
| **Low accuracy** | Increase `epochs` (50→100) | More training iterations |
| | Increase `lookback` (60→90) | Capture longer trends |
| | Increase `units` (50→100) | More model capacity |
| **Overfitting** | Increase `dropout_rate` (0.2→0.4) | More regularization |
| | Decrease `epochs` (50→30) | Stop early |
| **Slow training** | Decrease `epochs` (50→25) | Faster iteration |
| | Decrease `batch_size` (32→16) | More frequent updates |
| **Memory error** | Decrease `batch_size` (32→8) | Use less RAM |
| | Decrease `lookback` (60→30) | Shorter sequences |
| **Volatile stock** | Increase `lookback` (60→90) | Need more context |
| | Increase `units` (50→75) | More complex model |

---

## Interpreting Results

### Key Metrics:

**MAPE (Mean Absolute Percentage Error)**
- **< 2%**: Excellent prediction
- **2-5%**: Good prediction
- **5-10%**: Acceptable
- **> 10%**: Poor prediction

**R² Score**
- **0.9+**: Very good fit
- **0.8-0.9**: Good fit
- **0.7-0.8**: Acceptable
- **< 0.7**: Poor fit

**RMSE**
- Compare to actual stock price
- Example: RMSE=$2 for stock trading at $150 is good
- Example: RMSE=$2 for stock trading at $10 is bad

---

## Troubleshooting

### Issue: "ModuleNotFoundError"

```bash
# Make sure all packages are installed
pip install -r requirements.txt

# Or install specific package
pip install tensorflow pandas yfinance
```

### Issue: "No data found for ticker"

```python
# Check ticker symbol
# Wrong: StockPriceLSTM('APPLE')  ❌
# Right: StockPriceLSTM('AAPL')   ✅

# Use Yahoo Finance to verify ticker:
import yfinance as yf
data = yf.download('AAPL', start='2023-01-01', end='2024-01-01')
print(data)
```

### Issue: "CUDA out of memory"

```python
# Reduce batch size
predictor.train(epochs=50, batch_size=8)  # Instead of 32

# Or reduce model size
predictor.build_model(units=32)  # Instead of 50
```

### Issue: "Poor predictions"

**Try these in order:**

1. **Use more training data**
   ```python
   # Fetch 5 years instead of 2
   predictor.fetch_data(start_date='2019-01-01')
   ```

2. **Increase lookback period**
   ```python
   predictor = StockPriceLSTM('AAPL', lookback=90)
   ```

3. **Train longer**
   ```python
   history = predictor.train(epochs=200)
   ```

4. **Larger model**
   ```python
   predictor.build_model(units=100, dropout_rate=0.3)
   ```

---

## Example: Full Workflow

```python
# === STOCK PRICE PREDICTION WORKFLOW ===

import numpy as np
import pandas as pd
from stock_price_lstm import StockPriceLSTM

print("=" * 60)
print("STOCK PRICE PREDICTION WITH LSTM")
print("=" * 60)

# 1. SELECT STOCK
ticker = 'MSFT'
print(f"\n[1/10] Analyzing {ticker}...")

# 2. INITIALIZE
predictor = StockPriceLSTM(ticker, lookback=60)
print(f"[2/10] Initialized with 60-day lookback")

# 3. FETCH DATA
predictor.fetch_data()
print(f"[3/10] Data fetched")

# 4. INDICATORS
predictor.calculate_technical_indicators()
print(f"[4/10] Technical indicators calculated")

# 5. PREPARE DATA
X, y = predictor.prepare_data(test_size=0.2)
print(f"[5/10] Data prepared for training")

# 6. BUILD MODEL
model = predictor.build_model(units=50, dropout_rate=0.2)
print(f"[6/10] LSTM model built")

# 7. TRAIN
print(f"[7/10] Training model (this may take a minute)...")
history = predictor.train(epochs=50, batch_size=32)
print(f"     Training complete!")

# 8. EVALUATE
print(f"[8/10] Evaluating performance...")
metrics = predictor.evaluate()
print(f"     MAE: ${metrics['MAE']:.4f}")
print(f"     RMSE: ${metrics['RMSE']:.4f}")
print(f"     MAPE: {metrics['MAPE']:.2f}%")
print(f"     R²: {metrics['R2']:.4f}")

# 9. VISUALIZE
print(f"[9/10] Creating visualizations...")
predictor.plot_results()
print(f"     Saved as 'stock_prediction_analysis.png'")

# 10. PREDICT
print(f"[10/10] Generating future predictions...")
future = predictor.future_prediction(days=30)
print(f"\nNext 30 Days Predictions:")
print(future.head(10))

# SAVE MODEL
predictor.save_model(f'{ticker}_model.h5')
print(f"\nModel saved as '{ticker}_model.h5'")

print("\n" + "=" * 60)
print("✓ ANALYSIS COMPLETE!")
print("=" * 60)
```

---

## Performance Tips

### Speed Up Training:

```python
# Smaller model
predictor.build_model(units=32, dropout_rate=0.1)
predictor.train(epochs=25, batch_size=64)  # Fewer epochs, larger batches

# Use GPU (if available)
import tensorflow as tf
print(tf.config.list_physical_devices('GPU'))
```

### Better Accuracy:

```python
# Larger model
predictor.build_model(units=100, dropout_rate=0.3)
predictor.train(epochs=200, batch_size=16)  # More epochs, smaller batches

# More data
predictor.fetch_data(start_date='2019-01-01')  # 5 years instead of 2

# Better lookback
predictor = StockPriceLSTM('AAPL', lookback=90)
```

---

## Advanced: Deploy to Cloud

### Deploy on Streamlit Cloud (Free)

```bash
# 1. Push code to GitHub

# 2. Go to: https://streamlit.io/cloud

# 3. Click "New app" → Select repository

# 4. Fill in:
# - Repository: your-username/repo-name
# - Branch: main
# - Main file path: streamlit_app.py

# 5. Click "Deploy"
```

### Deploy on Heroku

```bash
# 1. Create Procfile
echo "web: streamlit run streamlit_app.py --logger.level=error" > Procfile

# 2. Deploy
git push heroku main
```

---

## Monitoring Model Over Time

```python
# Train once a week and compare
import pickle
from datetime import datetime

models = {}
history_records = []

for week in range(4):
    predictor = StockPriceLSTM('AAPL')
    predictor.fetch_data()
    predictor.prepare_data()
    predictor.build_model()
    predictor.train(epochs=50)
    
    metrics = predictor.evaluate()
    metrics['week'] = week
    metrics['timestamp'] = datetime.now()
    
    history_records.append(metrics)

# Analyze performance over time
df = pd.DataFrame(history_records)
print(df[['week', 'RMSE', 'MAPE']])
```

---

## Next Steps

1. ✅ Run the basic example
2. ✅ Try with your favorite stock
3. ✅ Tune parameters for better accuracy
4. ✅ Combine with other analysis
5. ✅ Deploy dashboard
6. ✅ Monitor predictions over time
7. ✅ Experiment with ensemble methods

---

## Resources

- **TensorFlow/Keras**: https://tensorflow.org/
- **Streamlit**: https://streamlit.io/
- **yfinance**: https://github.com/ranaroussi/yfinance
- **scikit-learn**: https://scikit-learn.org/

---

**Happy Predicting! 📈**
