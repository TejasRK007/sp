# ------------------------------
# Install required packages
# ------------------------------
# pip install yfinance numpy pandas scikit-learn tensorflow matplotlib

import yfinance as yf
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import random, os
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import tensorflow as tf

# ------------------------------
# Fix Random Seeds (Reproducibility)
# ------------------------------
def set_seed(seed=42):
    """Sets seeds for reproducibility across different libraries."""
    np.random.seed(seed)
    random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

set_seed(42)

# ------------------------------
# Load Stock Data
# ------------------------------
def load_stock_data(symbol: str, start: str = '2015-01-01', end: str = '2025-09-01'):
    """
    Downloads stock data from Yahoo Finance and manually adds technical indicators.
    This version avoids the `ta` library to prevent compatibility errors.
    """
    df = yf.download(symbol, start=start, end=end)
    
    # Calculate MACD (Moving Average Convergence Divergence)
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['trend_macd_diff'] = exp1 - exp2

    # Calculate RSI (Relative Strength Index)
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.ewm(span=14, adjust=False).mean()
    avg_loss = loss.ewm(span=14, adjust=False).mean()
    rs = avg_gain / avg_loss
    df['momentum_rsi'] = 100 - (100 / (1 + rs))

    # Calculate VWAP (Volume Weighted Average Price)
    df['volume_vwap'] = (df['Close'] * df['Volume']).rolling(window=14).sum() / df['Volume'].rolling(window=14).sum()

    # Selecting the features for the model
    features_df = df[['Close', 'Volume', 'trend_macd_diff', 'momentum_rsi', 'volume_vwap']]
    
    # Drop rows with NaN values, which appear at the start of the data
    # after calculating some indicators.
    features_df = features_df.dropna()
    
    return features_df

# ------------------------------
# Prepare Data for LSTM
# ------------------------------
def prepare_data(data, lookback=60):
    """Converts multi-feature stock data into sequences for LSTM."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    X, y = [], []
    for i in range(lookback, len(scaled_data)):
        X.append(scaled_data[i - lookback:i])
        y.append(scaled_data[i, 0])  # Predict the 'Close' price (first column)

    X, y = np.array(X), np.array(y)
    return X, y, scaler

# ------------------------------
# Build Improved LSTM Model
# ------------------------------
def build_model(lookback=60, features=5):
    """Builds and compiles a more robust LSTM model with Dropout layers."""
    model = Sequential([
        LSTM(100, return_sequences=True, input_shape=(lookback, features)),
        Dropout(0.3),  # Add dropout to prevent overfitting
        LSTM(100, return_sequences=False),
        Dropout(0.3),  # Add dropout
        Dense(50),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

# ------------------------------
# Train and Predict
# ------------------------------
def train_and_predict(symbol: str):
    """Trains the improved LSTM model and predicts the next close price."""
    data = load_stock_data(symbol)
    X, y, scaler = prepare_data(data.values)

    # Split into training/testing sets
    split = int(len(X) * 0.8)
    X_train, y_train = X[:split], y[:split]
    X_test, y_test = X[split:], y[split:]

    # Train model
    model = build_model(lookback=X.shape[1], features=X.shape[2])
    model.fit(X_train, y_train, batch_size=64, epochs=50,
              validation_data=(X_test, y_test), verbose=1)

    # Predict the next day's price
    last_sequence = data.values[-60:]
    last_sequence_scaled = scaler.transform(last_sequence)
    X_input = np.reshape(last_sequence_scaled, (1, last_sequence_scaled.shape[0], last_sequence_scaled.shape[1]))
    prediction = model.predict(X_input)

    # Inverse transform the prediction to get the actual price
    dummy_array = np.zeros((1, X.shape[2]))
    dummy_array[0, 0] = prediction[0, 0]  # Place the predicted 'Close' in the first column
    next_price = scaler.inverse_transform(dummy_array)[0, 0]

    return model, data, next_price, split

# ------------------------------
# Example Run (Main Code)
# ------------------------------
if __name__ == "__main__":
    symbol = "ADANIENT.NS"
    model, data, next_price, split = train_and_predict(symbol)

    print(f"📈 Predicted next close price for {symbol}: {next_price:.2f}")

    # ------------------------------
    # Plotting the results
    # ------------------------------
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.figure(figsize=(14, 8))

    # Plot historical data
    plt.plot(data.index, data['Close'], label="Historical Close Price", color="lightskyblue", linewidth=2)
    
    # Add predicted next day price as a red dot
    predicted_date = data.index[-1] + pd.Timedelta(days=1)
    plt.scatter(predicted_date, next_price, color="red", marker="o", s=150, zorder=5, label=f"Predicted Next Close: {next_price:.2f}")
    
    # Corrected line to plot the connection using `.item()`
    plt.plot(
        [data.index[-1], predicted_date], 
        [data['Close'].iloc[-1].item(), next_price], 
        'r--', 
        linewidth=2, 
        alpha=0.7
    )

    # Add annotation for the predicted price
    plt.annotate(
        f"{next_price:.2f}",
        xy=(predicted_date, next_price),
        xytext=(predicted_date, next_price * 1.02),
        ha='center',
        arrowprops=dict(facecolor='black', shrink=0.05, width=1, headwidth=8),
        fontsize=12,
        fontweight='bold'
    )

    # Add shaded regions for train and test data
    split_date = data.index[split]
    plt.axvspan(data.index[0], split_date, color='green', alpha=0.1, label='Training Data')
    plt.axvspan(split_date, data.index[-1], color='orange', alpha=0.1, label='Testing Data')

    # Titles & labels
    plt.title(f"{symbol} Stock Closing Prices with LSTM Prediction", fontsize=20, fontweight="bold")
    plt.xlabel("Date", fontsize=14)
    plt.ylabel("Price (INR)", fontsize=14)

    # Format x-axis for better readability
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.gca().xaxis.set_major_locator(mdates.YearLocator())
    plt.gcf().autofmt_xdate()

    # Improve readability
    plt.legend(loc='upper left', fontsize=12)
    plt.tight_layout()

    plt.show()
