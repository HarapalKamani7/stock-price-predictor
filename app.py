import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import os
 
st.set_page_config(page_title="Stock Price Predictor", page_icon="📈", layout="wide")
 
st.markdown("""
    <style>
    .main { background-color: #f0f2f6; }
    .title { font-size: 42px; font-weight: bold; color: #1f4e79; text-align: center; }
    .subtitle { font-size: 18px; color: #555; text-align: center; margin-bottom: 30px; }
    </style>
""", unsafe_allow_html=True)
 
st.markdown('<p class="title">📈 Stock Price Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Predict future stock prices using LSTM Deep Learning Model</p>', unsafe_allow_html=True)
 
st.sidebar.title("⚙️ Settings")
ticker = st.sidebar.text_input("Enter Stock Ticker", value="AAPL").upper()
period = st.sidebar.selectbox("Select Data Period", ["1y", "2y", "3y", "5y"], index=3)
sequence_length = 60
 
st.sidebar.markdown("### Popular Tickers")
st.sidebar.markdown("🍎 AAPL — Apple")
st.sidebar.markdown("🔍 GOOGL — Google")
st.sidebar.markdown("💻 MSFT — Microsoft")
st.sidebar.markdown("🚗 TSLA — Tesla")
st.sidebar.markdown("📦 AMZN — Amazon")
 
if st.sidebar.button("🚀 Run Prediction"):
    with st.spinner("Downloading stock data..."):
        df = yf.download(ticker, period=period)
        df = df[['Close']]
        df.dropna(inplace=True)
 
    st.success(f"✅ Data loaded for {ticker} — {len(df)} trading days")
 
    close_prices = df['Close'].values.flatten()
 
    col1, col2, col3 = st.columns(3)
    col1.metric("Current Price", f"${close_prices[-1]:.2f}")
    col2.metric("Highest Price", f"${close_prices.max():.2f}")
    col3.metric("Lowest Price", f"${close_prices.min():.2f}")
 
    st.subheader(f"📊 {ticker} Historical Closing Price")
    fig1, ax1 = plt.subplots(figsize=(12, 4))
    ax1.plot(df.index, close_prices, color='#1f4e79', linewidth=1.5)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Price (USD)")
    ax1.set_title(f"{ticker} Closing Price Over Time")
    ax1.grid(True, alpha=0.3)
    st.pyplot(fig1)
 
    with st.spinner("Training LSTM model... please wait 2-3 minutes..."):
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(close_prices.reshape(-1, 1))
 
        X, y = [], []
        for i in range(sequence_length, len(scaled)):
            X.append(scaled[i-sequence_length:i])
            y.append(scaled[i])
        X, y = np.array(X), np.array(y)
 
        split = int(len(X) * 0.8)
        X_train, X_test = X[:split], X[split:]
        y_train, y_test = y[:split], y[split:]
 
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
 
        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(X_train.shape[1], 1)),
            Dropout(0.2),
            LSTM(64, return_sequences=False),
            Dropout(0.2),
            Dense(32, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mean_squared_error')
 
        progress = st.progress(0)
        for epoch in range(10):
            model.fit(X_train, y_train, epochs=1, batch_size=32, verbose=0)
            progress.progress((epoch + 1) * 10)
 
        st.success("✅ Model trained successfully!")
 
    predicted = model.predict(X_test)
    predicted_prices = scaler.inverse_transform(predicted)
    actual_prices = scaler.inverse_transform(y_test)
 
    st.subheader("🔮 Predicted vs Actual Price")
    fig2, ax2 = plt.subplots(figsize=(12, 5))
    ax2.plot(actual_prices, label="Actual Price", color='blue', linewidth=1.5)
    ax2.plot(predicted_prices, label="Predicted Price", color='red', linewidth=1.5, linestyle='--')
    ax2.set_xlabel("Days")
    ax2.set_ylabel("Price (USD)")
    ax2.set_title(f"{ticker} — Actual vs Predicted Stock Price")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)
 
    last_sequence = scaled[-sequence_length:].reshape(1, sequence_length, 1)
    next_price_scaled = model.predict(last_sequence)
    next_price = float(scaler.inverse_transform(next_price_scaled)[0][0])
    current_price = float(close_prices[-1])
    change = next_price - current_price
    change_pct = (change / current_price) * 100
 
    st.subheader("🔭 Next Day Prediction")
    col4, col5, col6 = st.columns(3)
    col4.metric("Current Price", f"${current_price:.2f}")
    col5.metric("Predicted Next Day", f"${next_price:.2f}")
    col6.metric("Expected Change", f"${change:.2f}", f"{change_pct:.2f}%")
 
    if change > 0:
        st.success(f"📈 The model predicts {ticker} will GO UP by ${change:.2f} tomorrow!")
    else:
        st.error(f"📉 The model predicts {ticker} will GO DOWN by ${abs(change):.2f} tomorrow!")
 
    st.markdown("---")
    st.markdown("### ⚠️ Disclaimer")
    st.warning("This prediction is for educational purposes only. Do not use this for real investment decisions.")
 
else:
    st.info("👈 Enter a stock ticker in the sidebar and click **Run Prediction** to start!")
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/1/1a/24701-nature-natural-beauty.jpg/1280px-24701-nature-natural-beauty.jpg", use_container_width=True)