#!/usr/bin/env python3
"""
Startup script for Stock Market Predictor
"""

import sys
import os

def check_dependencies():
    """Check if required packages are installed"""
    required_packages = [
        'flask', 'pandas', 'numpy', 'yfinance', 'sklearn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("Missing required packages:")
        for package in missing_packages:
            print(f"   - {package}")
        print("\nPlease install dependencies first:")
        print("   pip install -r requirements.txt")
        return False
    
    return True

def main():
    """Main startup function"""
    print("Starting Stock Market Predictor...")
    
    # Check dependencies
    if not check_dependencies():
        sys.exit(1)
    
    try:
        # Import and run the Flask app
        from app import app
        
        print("Dependencies loaded successfully")
        print("Starting Flask server...")
        print("Open your browser and go to: http://localhost:5001")
        print("Press Ctrl+C to stop the server")
        print("-" * 50)
        
        # Run the Flask app
        app.run(debug=True, host='0.0.0.0', port=5001)
        
    except KeyboardInterrupt:
        print("\n\nServer stopped by user")
    except Exception as e:
        print(f"\nError starting server: {e}")
        print("\nTry running the test script first:")
        print("   python test_installation.py")
        sys.exit(1)

if __name__ == "__main__":
    main()
