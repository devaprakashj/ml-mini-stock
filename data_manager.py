import yfinance as yf
import pandas as pd
import os

def fetch_and_save_data(ticker, period="2y"):
    """Fetch data from Yahoo Finance and save it to a ticker-specific CSV file."""
    filename = f"{ticker}_data.csv"
    try:
        print(f"Fetching data for {ticker}...")
        data = yf.download(ticker, period=period, interval="1d", progress=False, auto_adjust=True)
        
        if data is None or data.empty:
            print(f"No data found for {ticker}")
            return None
            
        # Robust MultiIndex handling
        if isinstance(data.columns, pd.MultiIndex):
            # Try to get 'Price' level or level 0
            if 'Price' in data.columns.names:
                data.columns = data.columns.get_level_values('Price')
            else:
                data.columns = data.columns.get_level_values(0)
            
        # Clean up column names (remove any ticker names if still present)
        data.columns = [str(col).split(' ')[0] for col in data.columns]
            
        # Save to file
        data.to_csv(filename)
        print(f"Data saved to {filename}")
        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None

def load_local_data(ticker):
    """Load data from a ticker-specific CSV file."""
    filename = f"{ticker}_data.csv"
    if os.path.exists(filename):
        try:
            df = pd.read_csv(filename, index_col=0, parse_dates=True)
            return df
        except:
            return None
    return None

def get_current_price(ticker):
    """Get the latest live price."""
    try:
        tick_data = yf.Ticker(ticker)
        if hasattr(tick_data, 'fast_info'):
            return float(tick_data.fast_info['last_price'])
        
        # Fallback
        live_data = yf.download(ticker, period="1d", interval="1m", progress=False, auto_adjust=True)
        if not live_data.empty:
            if isinstance(live_data.columns, pd.MultiIndex):
                live_data.columns = live_data.columns.get_level_values(0)
            return float(live_data['Close'].iloc[-1])
        return None
    except:
        return None
