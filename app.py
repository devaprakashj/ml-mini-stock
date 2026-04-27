import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import matplotlib.pyplot as plt
from datetime import datetime
import time
import pytz
import os
import sys

# Ensure local modules are findable
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import local modules
import data_manager
import model_trainer

# --- Page Configuration ---
st.set_page_config(
    page_title="AI Stock Predictor Pro",
    page_icon="📈",
    layout="wide"
)

# --- Custom CSS ---
st.markdown("""
    <style>
    .main { background-color: #06090f; color: #e6edf3; }
    [data-testid="stMetric"] {
        background: rgba(30, 34, 45, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 20px;
        border-radius: 12px;
    }
    .live-pulse { color: #00ff00; animation: pulse 1s infinite; font-weight: bold; }
    @keyframes pulse { 0% { opacity: 1; } 50% { opacity: 0.3; } 100% { opacity: 1; } }
    </style>
    """, unsafe_allow_html=True)

# --- Session State ---
if 'history' not in st.session_state:
    st.session_state.history = []

# --- Helper Functions ---
def get_market_status(ticker):
    ist = pytz.timezone('Asia/Kolkata')
    now_ist = datetime.now(ist)
    
    # Crypto is 24/7
    if "-USD" in ticker:
        return ("OPEN (24/7)", "#00ff00"), now_ist.strftime("%I:%M:%S %p")
    
    # Indian Stock Market (9:15 AM - 3:30 PM IST)
    market_open = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
    market_close = now_ist.replace(hour=15, minute=30, second=0, microsecond=0)
    is_open = now_ist.weekday() < 5 and market_open <= now_ist <= market_close
    
    status = "OPEN" if is_open else "CLOSED"
    color = "#00ff00" if is_open else "#ff4b4b"
    return (status, color), now_ist.strftime("%I:%M:%S %p")

def generate_signal_details(current, predicted, df):
    # Get technical indicators for rationale
    feat_df = model_trainer.prepare_features(df)
    last_row = feat_df.iloc[-1]
    rsi = last_row['RSI']
    ema_12 = last_row['EMA_12']
    ema_26 = last_row['EMA_26']
    
    trend, signal = ("UP", "BUY") if predicted > current else ("DOWN", "SELL")
    
    # Entry, Target, Stop Loss
    entry = current
    target = predicted
    
    # Calculate Stop Loss (2% risk)
    risk_pct = 0.02
    if signal == "BUY":
        stop_loss = entry * (1 - risk_pct)
    else:
        stop_loss = entry * (1 + risk_pct)
        
    # Generate Rationale
    rationale = []
    if signal == "BUY":
        if rsi < 40: rationale.append("RSI Oversold")
        if current > ema_12: rationale.append("Bullish EMA Trend")
    else:
        if rsi > 60: rationale.append("RSI Overbought")
        if current < ema_12: rationale.append("Bearish EMA Trend")
    
    if not rationale: rationale.append("AI Forecast")
    
    return {
        "signal": signal,
        "trend": trend,
        "entry": entry,
        "target": target,
        "stop_loss": stop_loss,
        "rationale": " & ".join(rationale)
    }

# --- MAIN APP ---
def main():
    st.title("🚀 AI Stock Predictor Pro")
    
    # Sidebar Setup
    st.sidebar.header("🎛️ Settings")
    stock = st.sidebar.selectbox("Select Asset", [
        "RELIANCE.NS", "TCS.NS", "INFY.NS", 
        "BTC-USD", "ETH-USD", "SOL-USD", "DOGE-USD", "BNB-USD", "XRP-USD", "ADA-USD"
    ])
    model_type = st.sidebar.radio("Model Type", ["Linear Regression", "Random Forest"])

    (m_status, m_color), m_time = get_market_status(stock)
    st.markdown(f"""
        <div style="background-color: #1e2130; padding: 10px; border-radius: 5px; border-left: 5px solid {m_color}; margin-bottom: 20px;">
            <span class="live-pulse">● LIVE</span>
            <span style="color: white; font-weight: bold; margin-left: 10px;">Market Status for {stock}: {m_status}</span>
            <span style="color: #888; float: right;">Last Sync: {m_time}</span>
        </div>
    """, unsafe_allow_html=True)
    
    if st.sidebar.button("🔄 Retrain Model"):
        with st.spinner("Fetching data and training..."):
            df = data_manager.fetch_and_save_data(stock)
            if df is not None:
                model_trainer.train_and_evaluate(df, stock, model_type)
                st.sidebar.success(f"Model for {stock} Saved!")
            else:
                st.sidebar.error("Failed to fetch data.")

    # Load Data and Model
    df = data_manager.load_local_data(stock)
    # Check if data belongs to current stock, if not, fetch it
    if df is None:
         df = data_manager.fetch_and_save_data(stock)
    
    current_price = data_manager.get_current_price(stock)
    model = model_trainer.load_model(stock)
    
    if df is not None and current_price is not None:
        # Prepare features for prediction
        feat_df = model_trainer.prepare_features(df)
        
        # If model doesn't exist, train it once
        if model is None:
            with st.spinner(f"Initial Training for {stock}..."):
                model, acc, val_acc = model_trainer.train_and_evaluate(df, stock, model_type)
        
        pred_price = model_trainer.predict_next(model, feat_df.iloc[-1])
        sig_details = generate_signal_details(current_price, pred_price, df)
        
        # Layout
        m_col, s_col = st.columns([3, 1])
        
        with m_col:
            st.subheader(f"📡 {stock} Chart")
            fig = go.Figure()
            fig.add_trace(go.Candlestick(x=df.index, open=df['Open'], high=df['High'], low=df['Low'], close=df['Close'], name='Price'))
            fig.update_layout(template='plotly_dark', xaxis_rangeslider_visible=False, height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            with st.expander("📂 File & Model Info"):
                st.write(f"**Data File:** `{stock}_data.csv` ({len(df)} rows)")
                st.write(f"**Model File:** `{stock}_model.pkl`")
                st.write(f"**Features Used:** Lag_1, Lag_2, EMA_12, EMA_26, RSI, Volatility")

        with s_col:
            st.subheader("📋 Signal Center")
            s_color = "#00ff00" if sig_details['signal'] == "BUY" else "#ff4b4b"
            st.markdown(f"""
                <div style="background: rgba(30, 34, 45, 0.7); padding: 20px; border-radius: 12px; border: 2px solid {s_color}; text-align: center; margin-bottom: 20px;">
                    <span style="color: #888; font-size: 14px; font-weight: bold;">AI SIGNAL</span><br>
                    <span style="color: {s_color}; font-size: 42px; font-weight: bold; letter-spacing: 3px;">{sig_details['signal']}</span><br>
                    <span style="color: #888; font-size: 12px;">Rationale: <b>{sig_details['rationale']}</b></span>
                </div>
            """, unsafe_allow_html=True)

            # Detailed Levels
            st.markdown("### 🎯 Trade Levels")
            st.metric("ENTRY", f"₹{sig_details['entry']:.2f}")
            st.metric("TARGET", f"₹{sig_details['target']:.2f}", delta=f"{sig_details['target'] - sig_details['entry']:.2f}")
            st.metric("STOP LOSS", f"₹{sig_details['stop_loss']:.2f}", delta=f"{sig_details['stop_loss'] - sig_details['entry']:.2f}", delta_color="inverse")
            
            st.markdown("---")
            st.info(f"Model: {model_type}")
    else:
        st.error("Connection Error or Data missing. Please click 'Retrain Model' in the sidebar.")

    time.sleep(10) # Slower refresh for modular version
    st.rerun()

if __name__ == "__main__":
    main()
