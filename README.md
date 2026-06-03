-------------------------------------------> Stock Price Predictor using LSTM Deep Learning<---------------------------------------

----------------------------------------------------------- Overview-------------------------------------------------------------------------
A machine learning web application that predicts stock prices using LSTM (Long Short-Term Memory) neural networks trained on real historical market data.

==>> Features
- Real-time stock data fetching using Yahoo Finance API
- LSTM Deep Learning model for time-series prediction
- Interactive web app built with Streamlit
- Supports any stock ticker (AAPL, GOOGL, TSLA, MSFT, AMZN)
- Next-day price prediction with expected change percentage

==>> Technologies Used
- Python
- TensorFlow / Keras (LSTM Model)
- Streamlit (Web App)
- Yahoo Finance API (yfinance)
- Scikit-learn (MinMax Scaling)
- Pandas & NumPy (Data Processing)
- Matplotlib (Visualization)

==>> How to Run
pip install -r requirements.txt
streamlit run app.py

==>>How It Works
1. Downloads 5 years of historical stock data
2. Preprocesses and scales the data
3. Trains LSTM model on 80% of data
4. Predicts on remaining 20% and shows accuracy
5. Predicts next day's closing price

##  Disclaimer
This project is for educational purposes only. Do not use for real investment decisions.
