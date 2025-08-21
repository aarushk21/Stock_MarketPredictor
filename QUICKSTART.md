# Quick Start Guide

Get your Stock Market Predictor running in 3 simple steps!

## Quick Setup

### 1. Install Dependencies
```bash
pip3 install -r requirements.txt
```

### 2. Run the Application
```bash
python3 app.py
```

### 3. Open Your Browser
Navigate to: **http://localhost:5001**

## What You'll See

- **Beautiful Web Interface** with modern design
- **Train Model** section to build your ML predictor
- **Make Prediction** section for stock recommendations
- **Interactive Charts** showing stock price history
- **Model Performance** metrics and feature importance

## Try It Out

1. **Train the Model**: Enter "AAPL" and click "Train Model"
2. **Make a Prediction**: Enter any stock symbol and get BUY/SELL advice
3. **View Results**: See confidence scores and probabilities

## Troubleshooting

### Port Already in Use?
If you see "port already in use" error:
- The app automatically uses port 5001
- If that's also busy, edit `app.py` and change the port number

### Dependencies Issues?
Run the test script:
```bash
python3 test_installation.py
```

### Want to See the ML Model in Action?
Run the demo:
```bash
python3 demo.py
```

## Features at a Glance

- **Random Forest ML Model** with 12 technical indicators
- **Real-time Stock Data** via Yahoo Finance API
- **Responsive Web UI** that works on all devices
- **Model Training** with customizable time periods
- **Prediction Confidence** scores for informed decisions

## Supported Stocks

Works with any stock symbol available on Yahoo Finance:
- **Tech**: AAPL, GOOGL, MSFT, TSLA, META
- **Finance**: JPM, BAC, WFC, GS
- **Healthcare**: JNJ, PFE, UNH
- **And many more!**

---

**Ready to predict the market? Start with step 1 above!**
