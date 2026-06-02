import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import matplotlib.pyplot as plt
import os

def get_stock_data(ticker="AAPL", period="5y"):
    print(f"Downloading {ticker} stock data...")
    df = yf.download(ticker, period=period)
    df = df[['Close']]
    df.dropna(inplace=True)
    return df

def prepare_data(df, sequence_length=60):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(df)
    X, y = [], []
    for i in range(sequence_length, len(scaled)):
        X.append(scaled[i-sequence_length:i])
        y.append(scaled[i])
    X, y = np.array(X), np.array(y)
    split = int(len(X) * 0.8)
    return X[:split], X[split:], y[:split], y[split:], scaler

def build_model(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def train_and_save(ticker="AAPL"):
    df = get_stock_data(ticker)
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    model = build_model((X_train.shape[1], 1))
    print("Training model... please wait")
    model.fit(X_train, y_train, epochs=10, batch_size=32, validation_split=0.1, verbose=1)
    os.makedirs("saved_model", exist_ok=True)
    model.save("saved_model/lstm_model.keras")
    np.save("saved_model/scaler_min.npy", scaler.data_min_)
    np.save("saved_model/scaler_max.npy", scaler.data_max_)
    print("Model saved successfully!")

    predicted = model.predict(X_test)
    predicted_prices = predicted * (scaler.data_max_ - scaler.data_min_) + scaler.data_min_
    actual_prices = y_test * (scaler.data_max_ - scaler.data_min_) + scaler.data_min_

    plt.figure(figsize=(12,5))
    plt.plot(actual_prices, label="Actual Price", color='blue')
    plt.plot(predicted_prices, label="Predicted Price", color='red')
    plt.title(f"{ticker} Stock Price Prediction")
    plt.xlabel("Days")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.savefig("saved_model/prediction_plot.png")
    print("Plot saved!")

if __name__ == "__main__":
    train_and_save("AAPL")