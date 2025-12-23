# Stock Price LSTM - Testing & Validation Guide

## 🧪 Test Cases & Validation

### Test 1: Basic Functionality Test

```python
from stock_price_lstm import StockPriceLSTM

# Test initialization
def test_initialization():
    predictor = StockPriceLSTM('AAPL', lookback=60)
    assert predictor.stock_ticker == 'AAPL'
    assert predictor.lookback == 60
    assert predictor.model is None
    print("✓ Test 1: Initialization PASSED")

test_initialization()
```

### Test 2: Data Fetching Test

```python
# Test data fetching
def test_data_fetching():
    predictor = StockPriceLSTM('AAPL')
    data = predictor.fetch_data()
    
    assert data is not None
    assert len(data) > 0
    assert 'Close' in data.columns
    assert 'Volume' in data.columns
    assert data.index.name == 'Date'
    assert data.isnull().sum().sum() == 0  # No missing values
    
    print(f"✓ Test 2: Data Fetching PASSED")
    print(f"  - Rows: {len(data)}")
    print(f"  - Columns: {list(data.columns)}")

test_data_fetching()
```

### Test 3: Technical Indicators Test

```python
# Test indicator calculation
def test_indicators():
    predictor = StockPriceLSTM('AAPL')
    predictor.fetch_data()
    predictor.calculate_technical_indicators()
    
    assert 'SMA_20' in predictor.data.columns
    assert 'EMA_20' in predictor.data.columns
    assert 'RSI' in predictor.data.columns
    
    # Check RSI range
    assert predictor.data['RSI'].min() >= 0
    assert predictor.data['RSI'].max() <= 100
    
    print("✓ Test 3: Technical Indicators PASSED")
    print(f"  - SMA_20: {predictor.data['SMA_20'].iloc[-1]:.2f}")
    print(f"  - EMA_20: {predictor.data['EMA_20'].iloc[-1]:.2f}")
    print(f"  - RSI: {predictor.data['RSI'].iloc[-1]:.2f}")

test_indicators()
```

### Test 4: Data Preparation Test

```python
# Test data preparation
def test_data_preparation():
    predictor = StockPriceLSTM('AAPL', lookback=60)
    predictor.fetch_data()
    X, y = predictor.prepare_data(test_size=0.2)
    
    assert X.shape[1] == 60  # Lookback period
    assert X.shape[2] == 1   # Single feature
    assert X.shape[0] == y.shape[0]
    assert X.shape[0] > 0
    
    # Check train-test split
    train_len = len(predictor.train_data[0])
    test_len = len(predictor.test_data[0])
    assert train_len > test_len
    
    print("✓ Test 4: Data Preparation PASSED")
    print(f"  - Total sequences: {X.shape[0]}")
    print(f"  - Training samples: {train_len}")
    print(f"  - Testing samples: {test_len}")
    print(f"  - Shape: {X.shape}")

test_data_preparation()
```

### Test 5: Model Building Test

```python
# Test model building
def test_model_building():
    predictor = StockPriceLSTM('AAPL')
    predictor.fetch_data()
    predictor.prepare_data()
    model = predictor.build_model(units=50, dropout_rate=0.2)
    
    assert model is not None
    assert len(model.layers) == 8  # 3 LSTM + 3 Dropout + 2 Dense
    assert model.optimizer is not None
    assert model.loss is not None
    
    print("✓ Test 5: Model Building PASSED")
    print(f"  - Total parameters: {model.count_params()}")
    print(f"  - Layers: {len(model.layers)}")

test_model_building()
```

### Test 6: Model Training Test

```python
# Test model training
def test_model_training():
    predictor = StockPriceLSTM('AAPL')
    predictor.fetch_data()
    predictor.prepare_data()
    predictor.build_model()
    
    # Train for just 2 epochs for testing
    history = predictor.train(epochs=2, batch_size=32)
    
    assert history is not None
    assert 'loss' in history.history
    assert len(history.history['loss']) == 2
    assert history.history['loss'][0] > history.history['loss'][1]  # Loss should decrease
    
    print("✓ Test 6: Model Training PASSED")
    print(f"  - Initial loss: {history.history['loss'][0]:.4f}")
    print(f"  - Final loss: {history.history['loss'][1]:.4f}")

test_model_training()
```

### Test 7: Evaluation Test

```python
# Test evaluation
def test_evaluation():
    predictor = StockPriceLSTM('AAPL')
    predictor.fetch_data()
    predictor.prepare_data()
    predictor.build_model()
    predictor.train(epochs=5)
    
    metrics = predictor.evaluate()
    
    assert 'MAE' in metrics
    assert 'RMSE' in metrics
    assert 'MAPE' in metrics
    assert 'R2' in metrics
    
    assert metrics['MAE'] > 0
    assert metrics['RMSE'] > metrics['MAE']
    assert 0 <= metrics['MAPE'] <= 100
    assert -1 <= metrics['R2'] <= 1
    
    print("✓ Test 7: Evaluation PASSED")
    print(f"  - MAE: ${metrics['MAE']:.4f}")
    print(f"  - RMSE: ${metrics['RMSE']:.4f}")
    print(f"  - MAPE: {metrics['MAPE']:.2f}%")
    print(f"  - R²: {metrics['R2']:.4f}")

test_evaluation()
```

### Test 8: Prediction Test

```python
# Test predictions
def test_predictions():
    predictor = StockPriceLSTM('AAPL')
    predictor.fetch_data()
    predictor.prepare_data()
    predictor.build_model()
    predictor.train(epochs=5)
    
    train_pred, test_pred, y_test = predictor.predict()
    
    assert train_pred.shape[0] > 0
    assert test_pred.shape[0] > 0
    assert y_test.shape[0] == test_pred.shape[0]
    
    # Predictions should be positive (stock prices)
    assert all(test_pred > 0)
    assert all(y_test > 0)
    
    print("✓ Test 8: Predictions PASSED")
    print(f"  - Test predictions: {len(test_pred)}")
    print(f"  - Sample prediction: ${test_pred[0][0]:.2f}")

test_predictions()
```

### Test 9: Future Forecasting Test

```python
# Test future predictions
def test_future_prediction():
    predictor = StockPriceLSTM('AAPL')
    predictor.fetch_data()
    predictor.prepare_data()
    predictor.build_model()
    predictor.train(epochs=5)
    
    future = predictor.future_prediction(days=10)
    
    assert future is not None
    assert len(future) == 10
    assert 'Date' in future.columns
    assert 'Predicted_Price' in future.columns
    assert all(future['Predicted_Price'] > 0)
    
    print("✓ Test 9: Future Forecasting PASSED")
    print(f"  - Forecast days: {len(future)}")
    print(f"  - Date range: {future['Date'].iloc[0].date()} to {future['Date'].iloc[-1].date()}")

test_future_prediction()
```

### Test 10: Model Persistence Test

```python
import os

# Test model saving and loading
def test_model_persistence():
    predictor = StockPriceLSTM('AAPL')
    predictor.fetch_data()
    predictor.prepare_data()
    predictor.build_model()
    predictor.train(epochs=3)
    
    # Save model
    model_path = 'test_model.h5'
    predictor.save_model(model_path)
    assert os.path.exists(model_path)
    
    # Load model
    new_predictor = StockPriceLSTM('AAPL')
    new_predictor.fetch_data()
    new_predictor.prepare_data()
    new_predictor.load_model(model_path)
    
    assert new_predictor.model is not None
    
    # Cleanup
    os.remove(model_path)
    
    print("✓ Test 10: Model Persistence PASSED")
    print(f"  - Model saved and loaded successfully")

test_model_persistence()
```

---

## 📊 Validation Metrics

### Cross-Validation Test

```python
from sklearn.model_selection import KFold

def cross_validation_test():
    """Perform k-fold cross-validation"""
    
    predictor = StockPriceLSTM('AAPL')
    predictor.fetch_data()
    X, y = predictor.prepare_data()
    
    kfold = KFold(n_splits=5, shuffle=False)
    cv_scores = []
    
    for fold, (train_idx, test_idx) in enumerate(kfold.split(X)):
        print(f"Fold {fold + 1}:")
        
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        
        predictor.train_data = (X_train, y_train)
        predictor.test_data = (X_test, y_test)
        
        predictor.build_model()
        predictor.train(epochs=10)
        
        metrics = predictor.evaluate()
        cv_scores.append(metrics['MAPE'])
        print(f"  MAPE: {metrics['MAPE']:.2f}%")
    
    print(f"\nCross-Validation Results:")
    print(f"  Mean MAPE: {sum(cv_scores)/len(cv_scores):.2f}%")
    print(f"  Std Dev: {np.std(cv_scores):.2f}%")
```

### Robustness Test

```python
def robustness_test():
    """Test model with different stocks"""
    
    stocks = ['AAPL', 'GOOGL', 'MSFT', 'TSLA']
    results = {}
    
    for ticker in stocks:
        try:
            predictor = StockPriceLSTM(ticker)
            predictor.fetch_data()
            predictor.prepare_data()
            predictor.build_model()
            predictor.train(epochs=30)
            metrics = predictor.evaluate()
            
            results[ticker] = metrics['MAPE']
            print(f"✓ {ticker}: MAPE = {metrics['MAPE']:.2f}%")
        except Exception as e:
            print(f"✗ {ticker}: Error - {e}")
    
    avg_mape = sum(results.values()) / len(results)
    print(f"\nAverage MAPE across stocks: {avg_mape:.2f}%")
```

---

## 🔍 Performance Benchmarks

### Speed Test

```python
import time

def speed_test():
    """Measure training and prediction speed"""
    
    predictor = StockPriceLSTM('AAPL')
    
    # Data fetching time
    start = time.time()
    predictor.fetch_data()
    data_time = time.time() - start
    print(f"Data fetching: {data_time:.2f}s")
    
    # Preparation time
    start = time.time()
    predictor.prepare_data()
    prep_time = time.time() - start
    print(f"Data preparation: {prep_time:.2f}s")
    
    # Model building time
    start = time.time()
    predictor.build_model()
    build_time = time.time() - start
    print(f"Model building: {build_time:.2f}s")
    
    # Training time
    start = time.time()
    predictor.train(epochs=50)
    train_time = time.time() - start
    print(f"Training (50 epochs): {train_time:.2f}s")
    print(f"  Per epoch: {train_time/50:.3f}s")
    
    # Prediction time
    start = time.time()
    predictor.predict()
    pred_time = time.time() - start
    print(f"Predictions: {pred_time:.3f}s")
    
    total = data_time + prep_time + build_time + train_time + pred_time
    print(f"\nTotal time: {total:.2f}s")
```

### Memory Usage Test

```python
import psutil
import os

def memory_test():
    """Measure memory consumption"""
    
    process = psutil.Process(os.getpid())
    
    predictor = StockPriceLSTM('AAPL')
    mem1 = process.memory_info().rss / 1024 / 1024  # MB
    
    predictor.fetch_data()
    mem2 = process.memory_info().rss / 1024 / 1024
    print(f"After data fetch: {mem2 - mem1:.2f} MB")
    
    predictor.prepare_data()
    mem3 = process.memory_info().rss / 1024 / 1024
    print(f"After preparation: {mem3 - mem2:.2f} MB")
    
    predictor.build_model()
    mem4 = process.memory_info().rss / 1024 / 1024
    print(f"After model building: {mem4 - mem3:.2f} MB")
    
    print(f"Total memory used: {mem4 - mem1:.2f} MB")
```

---

## ✅ Validation Checklist

- [ ] **Functionality**: All methods work as expected
- [ ] **Data Integrity**: No data corruption or loss
- [ ] **Model Accuracy**: MAPE < 5% on test set
- [ ] **Error Handling**: Graceful handling of invalid inputs
- [ ] **Performance**: Training < 5 minutes
- [ ] **Memory**: Reasonable memory usage (< 2GB)
- [ ] **Robustness**: Works with different stocks
- [ ] **Reproducibility**: Results consistent across runs
- [ ] **Documentation**: Code well-commented
- [ ] **Edge Cases**: Handles outliers and anomalies

---

## 🐛 Common Issues & Fixes

| Issue | Cause | Fix |
|-------|-------|-----|
| **Low accuracy** | Insufficient training | Increase epochs |
| | Short lookback | Increase lookback=90 |
| | Bad stock | Try different ticker |
| **Memory error** | Large batch size | Reduce batch_size |
| **Slow training** | Many epochs | Use GPU or fewer epochs |
| **Diverging loss** | High learning rate | Adjust in model.compile() |

---

**All tests should pass before deployment! ✅**
