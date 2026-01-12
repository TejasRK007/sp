import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# ------------------------------
# Load CSV & Clean Data
# ------------------------------
def load_custom_stock_data(file_path):
    df = pd.read_csv(file_path)

    # Standardize column names (remove spaces, capitalize)
    df.rename(columns=lambda x: x.strip().capitalize(), inplace=True)

    # Ensure required columns exist
    required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column: {col} in CSV file")

    # Convert to numeric (fix "No numeric types to aggregate")
    for col in required_cols:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')

    # Drop rows with NaN after conversion
    df.dropna(inplace=True)

    return df


# ------------------------------
# Add Technical Indicators
# ------------------------------
def add_technical_features(df):
    df['MA5'] = df['Close'].rolling(window=5).mean()
    df['MA10'] = df['Close'].rolling(window=10).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()

    # RSI
    delta = df['Close'].diff()
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = pd.Series(gain).rolling(window=14).mean()
    avg_loss = pd.Series(loss).rolling(window=14).mean()
    rs = avg_gain / avg_loss
    df['RSI'] = 100 - (100 / (1 + rs))

    return df


# ------------------------------
# Clean Final Data
# ------------------------------
def clean_data(df):
    df = df.dropna()
    return df


# ------------------------------
# Prepare Features & Target
# ------------------------------
def prepare_model_data(df):
    features = ['Open', 'High', 'Low', 'Close', 'Volume', 'MA5', 'MA10', 'MA20', 'RSI']
    X = df[features]
    y = df['Close'].shift(-1)   # Next day's close as target
    df = df.dropna()
    return X[:-1], y[:-1]       # Drop last row (no target)


# ------------------------------
# Train & Predict with RF
# ------------------------------
def train_and_predict_rf(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = RandomForestRegressor(
        n_estimators=50,  # Faster training
        random_state=42,
        n_jobs=-1         # Use all CPU cores
    )

    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"📊 Model Evaluation: MSE={mse:.2f}, R²={r2:.2f}")

    # Predict next day
    last_features = X.iloc[[-1]]
    next_day_pred = model.predict(last_features)[0]
    return next_day_pred