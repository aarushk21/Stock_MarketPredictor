from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import numpy as np
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

class StockPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def create_features(self, df):
        """Create technical indicators as features"""
        # Price-based features
        df['SMA_5'] = df['Close'].rolling(window=5).mean()
        df['SMA_20'] = df['Close'].rolling(window=20).mean()
        df['SMA_50'] = df['Close'].rolling(window=50).mean()
        
        # Volume features
        df['Volume_SMA_5'] = df['Volume'].rolling(window=5).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_SMA_5']
        
        # Price change features
        df['Price_Change'] = df['Close'].pct_change()
        df['Price_Change_5'] = df['Close'].pct_change(periods=5)
        df['Price_Change_20'] = df['Close'].pct_change(periods=20)
        
        # Volatility features
        df['Volatility'] = df['Price_Change'].rolling(window=20).std()
        
        # RSI (Relative Strength Index)
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))
        
        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['MACD_Signal'] = df['MACD'].ewm(span=9, adjust=False).mean()
        
        # Bollinger Bands
        df['BB_Upper'] = df['SMA_20'] + (df['Close'].rolling(window=20).std() * 2)
        df['BB_Lower'] = df['SMA_20'] - (df['Close'].rolling(window=20).std() * 2)
        df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
        
        return df
    
    def prepare_target(self, df, threshold=0.02):
        """Create target variable: 1 if price increases by threshold%, 0 otherwise"""
        df['Target'] = np.where(df['Close'].shift(-1) > df['Close'] * (1 + threshold), 1, 0)
        return df
    
    def train_model(self, symbol, period='2y'):
        """Train the Random Forest model on historical data"""
        try:
            # Fetch stock data
            stock = yf.Ticker(symbol)
            df = stock.history(period=period)
            
            if df.empty:
                # Fallback to demo data if Yahoo Finance fails
                return self._train_with_demo_data(symbol, period)
            
            # Create features
            df = self.create_features(df)
            df = self.prepare_target(df)
            
            # Remove rows with NaN values
            df = df.dropna()
            
            # Select feature columns
            feature_cols = ['SMA_5', 'SMA_20', 'SMA_50', 'Volume_Ratio', 'Price_Change', 
                          'Price_Change_5', 'Price_Change_20', 'Volatility', 'RSI', 
                          'MACD', 'MACD_Signal', 'BB_Position']
            
            self.feature_columns = feature_cols
            
            # Prepare features and target
            X = df[feature_cols]
            y = df['Target']
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train Random Forest
            self.model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            y_pred = self.model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            
            return {
                "message": "Model trained successfully with real data",
                "accuracy": round(accuracy * 100, 2),
                "training_samples": len(X_train),
                "testing_samples": len(X_test),
                "feature_importance": dict(zip(feature_cols, self.model.feature_importances_.tolist()))
            }
            
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "Too Many Requests" in error_msg:
                # Fallback to demo data when API is rate limited
                return self._train_with_demo_data(symbol, period)
            elif "No data available" in error_msg:
                # Fallback to demo data when no data available
                return self._train_with_demo_data(symbol, period)
            else:
                return {"error": f"Error training model: {error_msg}"}
    
    def _train_with_demo_data(self, symbol, period):
        """Train model using generated demo data when Yahoo Finance fails"""
        try:
            # Generate realistic demo data
            np.random.seed(42)
            n_days = 500 if period == '5y' else (300 if period == '2y' else 250)
            
            # Generate realistic stock price movements
            base_price = 100
            returns = np.random.normal(0.001, 0.02, n_days)
            prices = [base_price]
            
            for ret in returns[1:]:
                new_price = prices[-1] * (1 + ret)
                prices.append(max(new_price, 1))
            
            # Create DataFrame
            dates = pd.date_range(start='2022-01-01', periods=n_days, freq='D')
            df = pd.DataFrame({
                'Date': dates,
                'Open': prices,
                'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
                'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
                'Close': prices,
                'Volume': np.random.randint(1000000, 10000000, n_days)
            })
            
            # Create features
            df = self.create_features(df)
            df = self.prepare_target(df)
            
            # Remove rows with NaN values
            df = df.dropna()
            
            # Select feature columns
            feature_cols = ['SMA_5', 'SMA_20', 'SMA_50', 'Volume_Ratio', 'Price_Change', 
                          'Price_Change_5', 'Price_Change_20', 'Volatility', 'RSI', 
                          'MACD', 'MACD_Signal', 'BB_Position']
            
            self.feature_columns = feature_cols
            
            # Prepare features and target
            X = df[feature_cols]
            y = df['Target']
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            # Scale features
            X_train_scaled = self.scaler.fit_transform(X_train)
            X_test_scaled = self.scaler.transform(X_test)
            
            # Train Random Forest
            self.model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate model
            y_pred = self.model.predict(X_test_scaled)
            accuracy = accuracy_score(y_test, y_pred)
            
            return {
                "message": "Model trained successfully with demo data (Yahoo Finance unavailable)",
                "accuracy": round(accuracy * 100, 2),
                "training_samples": len(X_train),
                "testing_samples": len(X_test),
                "feature_importance": dict(zip(feature_cols, self.model.feature_importances_.tolist())),
                "note": "Using generated demo data due to API limitations"
            }
            
        except Exception as e:
            return {"error": f"Error training with demo data: {str(e)}"}
    
    def predict(self, symbol):
        """Make prediction for the next trading day"""
        if self.model is None:
            return {"error": "Model not trained. Please train the model first."}
        
        try:
            # Fetch recent data
            stock = yf.Ticker(symbol)
            df = stock.history(period='60d')
            
            if df.empty:
                # Use demo data for prediction if Yahoo Finance fails
                return self._predict_with_demo_data(symbol)
            
            # Create features
            df = self.create_features(df)
            
            # Get latest data point
            latest_data = df.iloc[-1:][self.feature_columns]
            
            # Scale features
            latest_data_scaled = self.scaler.transform(latest_data)
            
            # Make prediction
            prediction = self.model.predict(latest_data_scaled)[0]
            prediction_proba = self.model.predict_proba(latest_data_scaled)[0]
            
            # Get current price
            current_price = df['Close'].iloc[-1]
            
            return {
                "symbol": symbol,
                "current_price": round(current_price, 2),
                "prediction": "BUY" if prediction == 1 else "SELL",
                "confidence": round(max(prediction_proba) * 100, 2),
                "buy_probability": round(prediction_proba[1] * 100, 2),
                "sell_probability": round(prediction_proba[0] * 100, 2),
                "timestamp": datetime.now().isoformat(),
                "data_source": "Yahoo Finance"
            }
            
        except Exception as e:
            # Fallback to demo data
            return self._predict_with_demo_data(symbol)
    
    def _predict_with_demo_data(self, symbol):
        """Make prediction using demo data when Yahoo Finance fails"""
        try:
            # Generate recent demo data for prediction
            np.random.seed(42)
            n_days = 60
            
            # Generate realistic recent price movements
            base_price = 150
            returns = np.random.normal(0.001, 0.02, n_days)
            prices = [base_price]
            
            for ret in returns[1:]:
                new_price = prices[-1] * (1 + ret)
                prices.append(max(new_price, 1))
            
            # Create DataFrame
            dates = pd.date_range(start='2024-01-01', periods=n_days, freq='D')
            df = pd.DataFrame({
                'Date': dates,
                'Open': prices,
                'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
                'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
                'Close': prices,
                'Volume': np.random.randint(1000000, 10000000, n_days)
            })
            
            # Create features
            df = self.create_features(df)
            
            # Get latest data point
            latest_data = df.iloc[-1:][self.feature_columns]
            
            # Scale features
            latest_data_scaled = self.scaler.transform(latest_data)
            
            # Make prediction
            prediction = self.model.predict(latest_data_scaled)[0]
            prediction_proba = self.model.predict_proba(latest_data_scaled)[0]
            
            # Get current price
            current_price = df['Close'].iloc[-1]
            
            return {
                "symbol": symbol,
                "current_price": round(current_price, 2),
                "prediction": "BUY" if prediction == 1 else "SELL",
                "confidence": round(max(prediction_proba) * 100, 2),
                "buy_probability": round(prediction_proba[1] * 100, 2),
                "sell_probability": round(prediction_proba[0] * 100, 2),
                "timestamp": datetime.now().isoformat(),
                "data_source": "Demo Data (API unavailable)",
                "note": "Using generated demo data due to API limitations"
            }
            
        except Exception as e:
            return {"error": f"Error making prediction with demo data: {str(e)}"}

# Initialize predictor
predictor = StockPredictor()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/train', methods=['POST'])
def train_model():
    data = request.get_json()
    symbol = data.get('symbol', 'AAPL').upper()
    
    result = predictor.train_model(symbol)
    return jsonify(result)

@app.route('/predict', methods=['POST'])
def predict_stock():
    data = request.get_json()
    symbol = data.get('symbol', 'AAPL').upper()
    
    result = predictor.predict(symbol)
    return jsonify(result)

@app.route('/stock-data/<symbol>')
def get_stock_data(symbol):
    try:
        stock = yf.Ticker(symbol.upper())
        df = stock.history(period='1y')
        
        if df.empty:
            # Fallback to demo data for chart
            return get_demo_stock_data(symbol)
        
        # Convert to JSON-serializable format
        data = {
            "dates": df.index.strftime('%Y-%m-%d').tolist(),
            "prices": df['Close'].tolist(),
            "volumes": df['Volume'].tolist(),
            "highs": df['High'].tolist(),
            "lows": df['Low'].tolist(),
            "opens": df['Open'].tolist()
        }
        
        return jsonify(data)
        
    except Exception as e:
        # Fallback to demo data for chart
        return get_demo_stock_data(symbol)

def get_demo_stock_data(symbol):
    """Generate demo stock data for charts when Yahoo Finance fails"""
    try:
        # Generate realistic demo data for chart display
        np.random.seed(42)
        n_days = 365  # 1 year of data
        
        # Generate realistic stock price movements
        base_price = 150
        returns = np.random.normal(0.001, 0.02, n_days)
        prices = [base_price]
        
        for ret in returns[1:]:
            new_price = prices[-1] * (1 + ret)
            prices.append(max(new_price, 1))
        
        # Create dates for the last year
        end_date = datetime.now()
        start_date = end_date - timedelta(days=n_days)
        dates = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # Generate OHLC data
        opens = [p * (1 + np.random.normal(0, 0.005)) for p in prices]
        highs = [max(o, p) * (1 + abs(np.random.normal(0, 0.01))) for o, p in zip(opens, prices)]
        lows = [min(o, p) * (1 - abs(np.random.normal(0, 0.01))) for o, p in zip(opens, prices)]
        volumes = np.random.randint(1000000, 10000000, n_days)
        
        # Convert to JSON-serializable format
        data = {
            "dates": [d.strftime('%Y-%m-%d') for d in dates],
            "prices": [round(p, 2) for p in prices],
            "volumes": volumes.tolist(),
            "highs": [round(h, 2) for h in highs],
            "lows": [round(l, 2) for l in lows],
            "opens": [round(o, 2) for o in opens]
        }
        
        return jsonify(data)
        
    except Exception as e:
        return jsonify({"error": f"Error generating demo data: {str(e)}"})

@app.route('/search/<query>')
def search_stocks(query):
    try:
        # Simple stock search using yfinance
        # In a production app, you might want to use a more comprehensive search API
        suggestions = []
        
        # Common stock symbols to search through
        common_stocks = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'META', 'NVDA', 'NFLX', 'AMD', 'INTC']
        
        for stock in common_stocks:
            if query.upper() in stock:
                suggestions.append({
                    "symbol": stock,
                    "name": f"{stock} Stock"
                })
        
        return jsonify({"suggestions": suggestions})
        
    except Exception as e:
        return jsonify({"error": f"Error searching stocks: {str(e)}"})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)
