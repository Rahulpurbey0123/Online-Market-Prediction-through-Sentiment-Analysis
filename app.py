import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR

import matplotlib.pyplot as plt
import seaborn as sns
import io
import os
import base64
from flask import Flask, render_template, request, url_for

app = Flask(__name__)

# --- Load Data Globally Once ---
# Ensure 'data.csv' is in the same folder as app.py
try:
    path = os.path.join(os.path.dirname(__file__), 'data.csv')
    df = pd.read_csv(path)
    # Convert 'Date' column to datetime objects
    df['Date'] = pd.to_datetime(df['Date'])
    # Get unique stock symbols
    stock_symbols = df['Symbol'].unique().tolist()
except FileNotFoundError:
    print("Error: data.csv not found. Make sure it's in the same directory as app.py")
    stock_symbols = ['MMM'] # Add a default in case file is missing
    df = pd.DataFrame() # Create empty dataframe

def preprocess_data(stock_symbol):
    df_stock = df[df['Symbol'] == stock_symbol].copy()
    df_stock.sort_values('Date', inplace=True)
    df_stock.reset_index(drop=True, inplace=True)

    # Fill missing values in sentiment columns with 0
    sentiment_cols = [col for col in df.columns if 'News -' in col]
    df_stock[sentiment_cols] = df_stock[sentiment_cols].fillna(0)

    # Create time-based features
    df_stock['Year'] = df_stock['Date'].dt.year
    df_stock['Month'] = df_stock['Date'].dt.month
    df_stock['Day'] = df_stock['Date'].dt.day
    df_stock['DayOfWeek'] = df_stock['Date'].dt.dayofweek

    # Create Lag Features (previous day's close)
    df_stock['Lag_1_Close'] = df_stock['Close'].shift(1)

    # Create Moving Averages
    df_stock['MA_7'] = df_stock['Close'].rolling(window=7).mean()
    df_stock['MA_30'] = df_stock['Close'].rolling(window=30).mean()

    # Create Rolling Volatility
    df_stock['Volatility_7'] = df_stock['Close'].rolling(window=7).std()

    epsilon = 1e-6
    df_stock['Positive_Sentiment_Ratio'] = df_stock['News - Positive Sentiment'] / (df_stock['News - Volume'] + epsilon)
    df_stock['Negative_Sentiment_Ratio'] = df_stock['News - Negative Sentiment'] / (df_stock['News - Volume'] + epsilon)

    # Drop rows with NaN values created by shifts and rolling windows
    df_stock.dropna(inplace=True)

    return df_stock

def train_model(df_stock):
    target = 'Close'
    features = [col for col in df_stock.columns if col not in ['Date', 'Symbol', 'Security', 'GICS Sector', 'GICS Sub-Industry', 'Close', 'Adj Close']]
    X = df_stock[features]
    y = df_stock[target]

    # Split chronologically
    split_index = int(len(X) * 0.8)
    X_train, X_test = X[:split_index], X[split_index:]
    y_train, y_test = y[:split_index], y[split_index:]
    date_test = df_stock['Date'][split_index:]

    # Train XGBoost
    xgb_regressor = xgb.XGBRegressor(
        objective='reg:squarederror',
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=13,  # <-- **** MATCHED JUPYTER NOTEBOOK ****
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    xgb_regressor.fit(X_train, y_train)

    y_pred = xgb_regressor.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mse)

    return date_test, y_test, y_pred, mse, mae, r2, rmse, features, xgb_regressor

@app.route('/', methods=['GET', 'POST'])
def index():
    selected_stock = request.form.get('stock', 'MMM')  # Default to MMM
    
    if df.empty:
        return render_template('index.html',
                               stock_symbols=stock_symbols,
                               selected_stock=selected_stock,
                               error="Error: Could not load data.csv")
        
    df_stock = preprocess_data(selected_stock)
    
    if df_stock.empty or len(df_stock) < 10: # Check for enough data after preprocessing
         return render_template('index.html',
                                stock_symbols=stock_symbols,
                                selected_stock=selected_stock,
                                error=f"Not enough data for stock '{selected_stock}' to train model.")

    date_test, y_test, y_pred, mse, mae, r2, rmse, features, model = train_model(df_stock)

    # --- Create Matplotlib Graph ---
    plt.figure(figsize=(18, 9))
    plt.plot(date_test, y_test.values, label='Actual Price', color='navy', marker='.', alpha=0.7)
    plt.plot(date_test, y_pred, label='Predicted Price', color='darkorange', linestyle='--', marker='.', alpha=0.8)
    plt.title(f'Stock Price Prediction vs. Actual for {selected_stock}', fontsize=18)
    plt.xlabel('Date', fontsize=14)
    plt.ylabel('Close Price (USD)', fontsize=14)
    plt.legend(fontsize=12)

    # Save plot to BytesIO buffer
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    buf.seek(0)
    plot_data = base64.b64encode(buf.getvalue()).decode('utf-8')
    buf.close()
    plt.close()

    return render_template('index.html',
                           stock_symbols=stock_symbols,
                           selected_stock=selected_stock,
                           plot_data=plot_data,
                           mse=f"{mse:.2f}",
                           mae=f"{mae:.2f}",
                           r2=f"{r2:.2f}",
                           rmse=f"{rmse:.2f}",
                           error=None)

if __name__ == '__main__':
    # Add os.path.join for reliability
    data_path = os.path.join(os.path.dirname(__file__), 'data.csv')
    if os.path.exists(data_path):
        df = pd.read_csv(data_path)
        df['Date'] = pd.to_datetime(df['Date'])
        stock_symbols = df['Symbol'].unique().tolist()
    else:
        print(f"FATAL ERROR: 'data.csv' not found in {os.path.dirname(__file__)}")
        df = pd.DataFrame()
        stock_symbols = []

    app.run(debug=True)