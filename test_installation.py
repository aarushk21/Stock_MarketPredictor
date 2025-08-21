#!/usr/bin/env python3
"""
Test script to verify the Stock Market Predictor installation
"""

def test_imports():
    """Test if all required packages can be imported"""
    print("Testing package imports...")
    
    try:
        import flask
        print("✓ Flask imported successfully")
    except ImportError as e:
        print(f"✗ Flask import failed: {e}")
        return False
    
    try:
        import pandas as pd
        print("✓ Pandas imported successfully")
    except ImportError as e:
        print(f"✗ Pandas import failed: {e}")
        return False
    
    try:
        import numpy as np
        print("✓ NumPy imported successfully")
    except ImportError as e:
        print(f"✗ NumPy import failed: {e}")
        return False
    
    try:
        import yfinance as yf
        print("✓ yfinance imported successfully")
    except ImportError as e:
        print(f"✗ yfinance import failed: {e}")
        return False
    
    try:
        from sklearn.ensemble import RandomForestClassifier
        print("✓ scikit-learn imported successfully")
    except ImportError as e:
        print(f"✗ scikit-learn import failed: {e}")
        return False
    
    return True

def test_yfinance_connection():
    """Test if yfinance can fetch data"""
    print("\nTesting yfinance connection...")
    
    try:
        import yfinance as yf
        
        # Try to fetch a simple stock quote
        ticker = yf.Ticker("AAPL")
        info = ticker.info
        
        if info and 'regularMarketPrice' in info:
            print("✓ yfinance connection successful")
            print(f"  AAPL current price: ${info['regularMarketPrice']}")
            return True
        else:
            print("✗ yfinance connection failed - no data received")
            return False
            
    except Exception as e:
        print(f"✗ yfinance connection failed: {e}")
        return False

def test_ml_model():
    """Test if we can create a simple ML model"""
    print("\nTesting machine learning model creation...")
    
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.preprocessing import StandardScaler
        import numpy as np
        
        # Create dummy data
        X = np.random.rand(100, 5)
        y = np.random.randint(0, 2, 100)
        
        # Test scaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        print("✓ StandardScaler working")
        
        # Test model
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X_scaled, y)
        prediction = model.predict(X_scaled[:1])
        print("✓ RandomForestClassifier working")
        
        return True
        
    except Exception as e:
        print(f"✗ ML model test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("Stock Market Predictor - Installation Test")
    print("=" * 50)
    
    all_tests_passed = True
    
    # Test imports
    if not test_imports():
        all_tests_passed = False
    
    # Test yfinance
    if not test_yfinance_connection():
        all_tests_passed = False
    
    # Test ML model
    if not test_ml_model():
        all_tests_passed = False
    
    print("\n" + "=" * 50)
    if all_tests_passed:
        print("All tests passed! Your installation is ready.")
        print("\nTo run the application:")
        print("  python app.py")
        print("\nThen open http://localhost:5000 in your browser")
    else:
        print("Some tests failed. Please check the errors above.")
        print("\nTry reinstalling dependencies:")
        print("  pip install -r requirements.txt --force-reinstall")

if __name__ == "__main__":
    main()
