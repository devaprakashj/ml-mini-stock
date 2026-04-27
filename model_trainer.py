import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
import joblib
import os

def prepare_features(df):
    """Add technical indicators as features."""
    data = df[['Close']].copy()
    data['Lag_1'] = data['Close'].shift(1)
    data['Lag_2'] = data['Close'].shift(2)
    data['EMA_12'] = data['Close'].ewm(span=12, adjust=False).mean()
    data['EMA_26'] = data['Close'].ewm(span=26, adjust=False).mean()
    
    # RSI
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    data['RSI'] = 100 - (100 / (1 + rs))
    
    # Volatility
    data['Volatility'] = data['Close'].rolling(window=10).std()
    
    data.dropna(inplace=True)
    return data

def train_and_evaluate(df, ticker, model_type="Random Forest"):
    """Split data into train, test, and validation sets and train the model."""
    model_path = f"{ticker}_model.pkl"
    data = prepare_features(df)
    
    features = ['Lag_1', 'Lag_2', 'EMA_12', 'EMA_26', 'RSI', 'Volatility']
    X = data[features].values
    y = data['Close'].values
    
    # Split: 70% Train, 15% Test, 15% Validation
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, shuffle=False)
    X_test, X_val, y_test, y_val = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, shuffle=False)
    
    if model_type == "Random Forest":
        model = RandomForestRegressor(n_estimators=300, random_state=42, max_depth=12)
    else:
        model = LinearRegression()
        
    print(f"Training {model_type} model...")
    model.fit(X_train, y_train)
    
    # Evaluate on Test set
    y_pred = model.predict(X_test)
    accuracy = r2_score(y_test, y_pred) * 100
    mae = mean_absolute_error(y_test, y_pred)
    
    # Validate on Validation set
    val_pred = model.predict(X_val)
    val_accuracy = r2_score(y_val, val_pred) * 100
    
    print(f"Model Accuracy (Test): {accuracy:.2f}%")
    print(f"Model Accuracy (Val): {val_accuracy:.2f}%")
    
    # Final training on all available data before saving
    model.fit(X, y)
    
    # Save model
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    
    return model, accuracy, val_accuracy

def load_model(ticker):
    """Load a pre-trained ticker-specific model."""
    model_path = f"{ticker}_model.pkl"
    if os.path.exists(model_path):
        return joblib.load(model_path)
    return None

def predict_next(model, last_data_row):
    """Predict the next price using the model and the latest data row."""
    # last_data_row should be the result of prepare_features(df).iloc[-1]
    features = ['Lag_1', 'Lag_2', 'EMA_12', 'EMA_26', 'RSI', 'Volatility']
    X_input = np.array([last_data_row[features].values])
    return float(model.predict(X_input)[0])
