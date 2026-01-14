import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import time
import matplotlib.pyplot as plt

# --- Part 1: LSTM Model को ट्रेन करने और भविष्यवाणी करने का फंक्शन ---

def create_and_train_lstm_model(data, look_back=60):
    """LSTM मॉडल बनाता और ट्रेन करता है"""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data['Close'].values.reshape(-1, 1))

    X, y = [], []
    for i in range(look_back, len(scaled_data)):
        X.append(scaled_data[i-look_back:i, 0])
        y.append(scaled_data[i, 0])
    
    X, y = np.array(X), np.array(y)
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))

    # LSTM Model Architecture
    model = Sequential()
    model.add(LSTM(units=50, return_sequences=True, input_shape=(X.shape[1], 1)))
    model.add(Dropout(0.2))
    model.add(LSTM(units=50, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=25))
    model.add(Dense(units=1))

    model.compile(optimizer='adam', loss='mean_squared_error')
    model.fit(X, y, epochs=10, batch_size=32, verbose=0)  # ट्रेनिंग को चुपचाप रखने के लिए verbose=0
    
    return model, scaler

def predict_future_price(model, scaler, data, days_to_predict=1):
    """आने वाले दिनों के लिए भविष्यवाणी करता है"""
    predictions = []
    last_data = data['Close'][-60:].values.reshape(-1, 1)
    last_scaled = scaler.transform(last_data)

    for _ in range(days_to_predict):
        X_pred = np.reshape(last_scaled, (1, last_scaled.shape[0], 1))
        predicted_price_scaled = model.predict(X_pred)
        predicted_price = scaler.inverse_transform(predicted_price_scaled)[0][0]
        predictions.append(predicted_price)
        
        # नेक्स्ट प्रेडिक्शन के लिए लास्ट डेटा अपडेट
        last_scaled = np.append(last_scaled[1:], predicted_price_scaled, axis=0)
    
    return predictions

# --- Part 2: रियल-टाइम सिग्नल जनरेट करने का फंक्शन ---

def get_realtime_data(symbol, interval="1m"):
    """yfinance से रियल-टाइम डेटा लाता है"""
    try:
        stock = yf.Ticker(symbol + ".NS")
        data = stock.history(period="1d", interval=interval)
        if data.empty:
            return None
        return data
    except Exception as e:
        st.error(f"रियल-टाइम डेटा लाने में गलती: {e}")
        return None

def check_candle_pattern_and_signal(data, entry_price, target_price, stop_loss):
    """कैंडल पैटर्न और सिग्नल चेक करता है (एडवांस्ड: बुलिश/बियरिश एंगल्फिंग ऐड)"""
    if len(data) < 2:
        return {"status": "WAITING", "message": "डेटा अभी उपलब्ध नहीं है।"}

    latest_candle = data.iloc[-1]
    previous_candle = data.iloc[-2]
    current_price = latest_candle['Close']

    # Exit Conditions
    if current_price >= target_price:
        return {"status": "EXIT", "message": f"🎯 टारगेट हिट! {current_price:.2f} पर निकलें।", "action": "SELL"}
    if current_price <= stop_loss:
        return {"status": "EXIT", "message": f"⛔ स्टॉप लॉस हिट! {current_price:.2f} पर निकलें।", "action": "SELL"}

    # कैंडल पैटर्न चेक
    is_bullish = latest_candle['Close'] > latest_candle['Open']
    is_bearish = not is_bullish
    
    # बुलिश एंगल्फिंग (एडवांस्ड)
    bullish_engulfing = (previous_candle['Close'] < previous_candle['Open']) and \
                        (latest_candle['Open'] < previous_candle['Close']) and \
                        (latest_candle['Close'] > previous_candle['Open'])
    
    # बियरिश एंगल्फिंग
    bearish_engulfing = (previous_candle['Close'] > previous_candle['Open']) and \
                        (latest_candle['Open'] > previous_candle['Close']) and \
                        (latest_candle['Close'] < previous_candle['Open'])
    
    if bullish_engulfing:
        return {"status": "HOLD", "message": f"🟢🟢 बुलिश एंगल्फिंग! मजबूत होल्ड। करंट प्राइस: {current_price:.2f}", "action": "HOLD"}
    elif bearish_engulfing:
        return {"status": "HOLD", "message": f"🔴🔴 बियरिश एंगल्फिंग! सतर्क रहें। करंट प्राइस: {current_price:.2f}", "action": "HOLD"}
    elif is_bullish:
        return {"status": "HOLD", "message": f"🟢 बुलिश कैंडल। पकड़े रखें। करंट प्राइस: {current_price:.2f}", "action": "HOLD"}
    else:
        return {"status": "HOLD", "message": f"🔴 बियरिश कैंडल। सतर्क रहें। करंट प्राइस: {current_price:.2f}", "action": "HOLD"}

# --- Part 3: Streamlit UI और मुख्य लॉजिक ---

st.set_page_config(layout="wide", page_title="Advanced Intraday Predictor")

st.title("🚀 Advanced Intraday Future Predictor & Real-Time Monitor")
st.markdown("यह सिस्टम LSTM का उपयोग करके भविष्यवाणी करता है और रियल-टाइम कैंडल पैटर्न पर नज़र रखता है।")
st.warning("**डिस्क्लेमर:** यह एक शैक्षणिक मॉडल है। भविष्यवाणी सटीक नहीं हो सकती। निवेश जोखिम के अधीन है।")

# सेशन स्टेट को इनिशियलाइज़ करें
if 'prediction_made' not in st.session_state:
    st.session_state.prediction_made = False
if 'live_monitoring' not in st.session_state:
    st.session_state.live_monitoring = False
if 'trade_details' not in st.session_state:
    st.session_state.trade_details = {}

# --- यूजर इनपुट ---
st.sidebar.header("ट्रेडिंग सेटअप")
stock_symbol = st.sidebar.text_input("स्टॉक सिंबल", value="RELIANCE", key="symbol_input").upper().strip()
days_to_predict = st.sidebar.number_input("भविष्यवाणी के दिन", min_value=1, max_value=30, value=1)
start_button = st.sidebar.button("🚀 स्टार्ट प्रेडिक्शन & मॉनिटरिंग")

# --- स्टार्ट बटन लॉजिक ---
if start_button:
    with st.spinner(f"'{stock_symbol}' के लिए मॉडल ट्रेन किया जा रहा है... यह कुछ समय ले सकता है।"):
        # 1. हिस्टोरिकल डेटा लाना (ट्रेनिंग के लिए ज़्यादा डेटा चाहिए)
        historical_data = yf.download(stock_symbol + ".NS", period="5y", interval="1d")
        
        if historical_data.empty:
            st.error(f"'{stock_symbol}' के लिए डेटा नहीं मिला। सिंबल जांचें।")
        else:
            # 2. LSTM मॉडल को ट्रेन करना
            model, scaler = create_and_train_lstm_model(historical_data)
            
            # 3. भविष्यवाणी करना (मल्टी-डे)
            predicted_prices = predict_future_price(model, scaler, historical_data, days_to_predict)
            predicted_price = predicted_prices[0]  # पहला दिन का प्राइस यूज करें टारगेट के लिए
            current_price = historical_data['Close'][-1]
            
            # 4. Entry, Target, Stop Loss कैलकुलेट करना
            entry_price = current_price
            if predicted_price > entry_price:
                target_price = entry_price + (predicted_price - entry_price) * 0.8  # 80% तक का टारगेट
                stop_loss = entry_price * 0.985  # 1.5% स्टॉप लॉस
                action = "BUY"
            else:
                target_price = entry_price - (entry_price - predicted_price) * 0.8  # 80% तक का टारगेट
                stop_loss = entry_price * 1.015  # 1.5% स्टॉप लॉस
                action = "SELL"

            # सेशन स्टेट में डिटेल्स सेव करना
            st.session_state.prediction_made = True
            st.session_state.live_monitoring = True
            st.session_state.trade_details = {
                "symbol": stock_symbol,
                "action": action,
                "entry_price": entry_price,
                "target_price": target_price,
                "stop_loss": stop_loss,
                "predicted_prices": predicted_prices  # मल्टी-डे स्टोर
            }
    st.rerun()

# --- रिजल्ट्स और रियल-टाइम मॉनिटरिंग डिस्प्ले ---
if st.session_state.prediction_made:
    details = st.session_state.trade_details
    
    st.header("📊 प्रेडिक्शन रिजल्ट")
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("एंट्री प्राइस", f"₹{details['entry_price']:.2f}")
    with col2:
        st.metric("टारगेट प्राइस", f"₹{details['target_price']:.2f}")
    with col3:
        st.metric("स्टॉप लॉस", f"₹{details['stop_loss']:.2f}")
    with col4:
        st.metric("भविष्यवाणी (दिन 1)", f"₹{details['predicted_prices'][0]:.2f}")
    with col5:
        st.metric("सुझाया गया एक्शन", details['action'])
    
    # मल्टी-डे प्रेडिक्शन दिखाएं
    if len(details['predicted_prices']) > 1:
        st.subheader("मल्टी-डे प्रेडिक्शन")
        pred_df = pd.DataFrame({"Day": range(1, len(details['predicted_prices']) + 1), "Predicted Price": details['predicted_prices']})
        st.dataframe(pred_df)
    
    # हिस्टोरिकल डेटा का सिंपल चार्ट
    st.subheader("📉 हिस्टोरिकल प्राइस चार्ट")
    fig, ax = plt.subplots()
    historical_data = yf.download(details['symbol'] + ".NS", period="1y", interval="1d")
    ax.plot(historical_data['Close'], label='Close Price')
    ax.set_title(f"{details['symbol']} Price History")
    ax.legend()
    st.pyplot(fig)
    
    st.subheader("📈 रियल-टाइम मॉनिटरिंग")
    stop_monitoring_button = st.button("⏹️ मॉनिटरिंग रोकें")

    if stop_monitoring_button:
        st.session_state.live_monitoring = False
        st.success("मॉनिटरिंग रोक दी गई है।")
        st.rerun()

    if st.session_state.live_monitoring:
        # एक खाली प्लेसहोल्डर बनाएं जो हर 5 सेकंड में अपडेट होगा
        status_placeholder = st.empty()
        
        while st.session_state.live_monitoring:
            # रियल-टाइम डेटा लाना
            realtime_data = get_realtime_data(details['symbol'], interval="1m")
            
            if realtime_data is not None and not realtime_data.empty:
                # सिग्नल चेक करना
                signal_info = check_candle_pattern_and_signal(
                    realtime_data, 
                    details['entry_price'], 
                    details['target_price'], 
                    details['stop_loss']
                )
                
                # स्टेटस डिस्प्ले करना
                if signal_info['status'] == 'EXIT':
                    status_placeholder.error(signal_info['message'])
                    st.session_state.live_monitoring = False  # टारगेट/SL हिटने पर रुक जाओ
                    st.balloons()
                    break
                else:
                    status_placeholder.info(signal_info['message'])
            else:
                status_placeholder.warning("मार्केट क्लोज हो सकता है या डेटा उपलब्ध नहीं।")
            
            # 5 सेकंड के लिए रुकें
            time.sleep(5)
            # पेज को री-रन करने के लिए, ताकि UI अपडेट दिखे
            st.rerun()
