#!/usr/bin/env python3
"""
Demo script for Stock Market Predictor
This script demonstrates the functionality with sample data
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

def create_sample_stock_data(n_days=500):
    """Create realistic sample stock data for demonstration"""
    np.random.seed(42)
    
    # Generate realistic stock price movements
    base_price = 100
    returns = np.random.normal(0.001, 0.02, n_days)  # Daily returns with volatility
    prices = [base_price]
    
    for ret in returns[1:]:
        new_price = prices[-1] * (1 + ret)
        prices.append(max(new_price, 1))  # Ensure price doesn't go below 1
    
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
    
    return df

def create_features(df):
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

def prepare_target(df, threshold=0.02):
    """Create target variable: 1 if price increases by threshold%, 0 otherwise"""
    df['Target'] = np.where(df['Close'].shift(-1) > df['Close'] * (1 + threshold), 1, 0)
    return df

def demo_stock_predictor():
    """Main demonstration function"""
    print("Stock Market Predictor Demo")
    print("=" * 50)
    
    # Create sample data
    print("Generating sample stock data...")
    df = create_sample_stock_data(500)
    print(f"   Generated {len(df)} days of stock data")
    print(f"   Price range: ${df['Close'].min():.2f} - ${df['Close'].max():.2f}")
    
    # Create features
    print("\nCreating technical indicators...")
    df = create_features(df)
    df = prepare_target(df)
    
    # Remove rows with NaN values
    df_clean = df.dropna()
    print(f"   Clean data points: {len(df_clean)}")
    
    # Select feature columns
    feature_cols = ['SMA_5', 'SMA_20', 'SMA_50', 'Volume_Ratio', 'Price_Change', 
                    'Price_Change_5', 'Price_Change_20', 'Volatility', 'RSI', 
                    'MACD', 'MACD_Signal', 'BB_Position']
    
    print(f"   Features created: {len(feature_cols)}")
    
    # Prepare features and target
    X = df_clean[feature_cols]
    y = df_clean['Target']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"\nTraining data: {len(X_train)} samples")
    print(f"Testing data: {len(X_test)} samples")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    print("\n Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"Model trained successfully!")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    
    # Feature importance
    feature_importance = dict(zip(feature_cols, model.feature_importances_))
    print(f"\nTop 5 Most Important Features:")
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    for i, (feature, importance) in enumerate(sorted_features[:5]):
        print(f"   {i+1}. {feature}: {importance * 100:.1f}%")
    
    # Make a sample prediction
    print(f"\nMaking sample prediction...")
    latest_data = df_clean.iloc[-1:][feature_cols]
    latest_data_scaled = scaler.transform(latest_data)
    
    prediction = model.predict(latest_data_scaled)[0]
    prediction_proba = model.predict_proba(latest_data_scaled)[0]
    
    current_price = df_clean['Close'].iloc[-1]
    
    print(f"Current Price: ${current_price:.2f}")
    print(f"Prediction: {'BUY' if prediction == 1 else 'SELL'}")
    print(f"Confidence: {max(prediction_proba) * 100:.1f}%")
    print(f"Buy Probability: {prediction_proba[1] * 100:.1f}%")
    print(f"Sell Probability: {prediction_proba[0] * 100:.1f}%")
    
    # Show some sample data
    print(f"\nSample of generated data:")
    print(df_clean[['Date', 'Close', 'Volume', 'RSI', 'MACD']].tail().to_string(index=False))
    
    print(f"\nDemo completed successfully!")
    print(f"To use the web interface, run: python3 app.py")
    print(f"Then open: http://localhost:5001")

if __name__ == "__main__":
    try:
        demo_stock_predictor()
    except Exception as e:
        print(f"Error during demo: {e}")
        import traceback
        traceback.print_exc()
