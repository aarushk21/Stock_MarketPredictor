# Stock Market Predictor

A full-stack machine learning application that predicts stock market movements using Random Forest classification and technical indicators.

## Features

- **Machine Learning Model**: Random Forest Classifier trained on historical stock data
- **Technical Indicators**: RSI, MACD, Bollinger Bands, Moving Averages, Volume Analysis
- **Real-time Data**: Yahoo Finance API integration for live stock data
- **Beautiful UI**: Modern, responsive web interface with interactive charts
- **Model Training**: Customizable training periods (1y, 2y, 5y)
- **Prediction Confidence**: Probability scores for buy/sell recommendations
- **Feature Importance**: Analysis of which indicators most influence predictions

## Technology Stack

### Backend
- **Python 3.8+**
- **Flask**: Web framework
- **scikit-learn**: Machine learning library
- **pandas & numpy**: Data manipulation
- **yfinance**: Stock data API

### Frontend
- **HTML5/CSS3**: Modern, responsive design
- **JavaScript**: Interactive functionality
- **Chart.js**: Data visualization
- **Axios**: HTTP client

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Modern web browser

## Installation & Setup

### 1. Clone the Repository
```bash
git clone <your-repo-url>
cd Stock_MarketPredictor
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
python app.py
```

The application will be available at `http://localhost:5001`

## Usage Guide

### 1. Training the Model
1. Enter a stock symbol (e.g., AAPL, GOOGL, MSFT)
2. Select training period (1 year, 2 years, or 5 years)
3. Click "Train Model" and wait for completion
4. View model accuracy and feature importance

### 2. Making Predictions
1. Ensure the model is trained first
2. Enter the stock symbol you want to predict
3. Click "Predict Stock"
4. View prediction results (BUY/SELL) with confidence scores

### 3. Understanding Results
- **Prediction**: BUY or SELL recommendation
- **Confidence**: Overall model confidence in the prediction
- **Buy/Sell Probability**: Specific probabilities for each action
- **Current Price**: Latest stock price
- **Feature Importance**: Which technical indicators most influenced the prediction

## Technical Indicators Used

### Price-Based Features
- **Simple Moving Averages**: 5-day, 20-day, 50-day
- **Price Changes**: 1-day, 5-day, 20-day percentage changes
- **Volatility**: 20-day rolling standard deviation

### Volume Features
- **Volume Ratio**: Current volume vs. 5-day average
- **Volume SMA**: 5-day volume moving average

### Technical Indicators
- **RSI (Relative Strength Index)**: Momentum oscillator
- **MACD**: Trend-following momentum indicator
- **Bollinger Bands**: Volatility and trend indicators

## Model Architecture

### Random Forest Classifier
- **Ensemble Method**: Combines multiple decision trees
- **Hyperparameters**: 100 estimators, optimized for stock prediction
- **Feature Scaling**: StandardScaler for normalized inputs
- **Target Variable**: Binary classification (price increase >2% = 1, else = 0)

### Data Processing
- **Feature Engineering**: 12 technical indicators
- **Data Cleaning**: Handles missing values and outliers
- **Train/Test Split**: 80/20 split for model validation

## API Endpoints

### Web Interface
- `GET /` - Main application interface

### API Endpoints
- `POST /train` - Train the ML model
- `POST /predict` - Make stock predictions
- `GET /stock-data/<symbol>` - Get historical stock data
- `GET /search/<query>` - Search for stock symbols

## Application Features

### Responsive Design
- Mobile-friendly interface
- Modern gradient backgrounds
- Interactive hover effects
- Clean, professional appearance

### Real-time Updates
- Live stock data fetching
- Dynamic chart updates
- Real-time prediction results

### User Experience
- Loading states and progress indicators
- Error handling and user feedback
- Intuitive navigation and controls

## Important Notes

### Disclaimer
- This application is for educational purposes only
- Stock predictions are not financial advice
- Always do your own research before making investment decisions
- Past performance doesn't guarantee future results

### Limitations
- Model accuracy varies by stock and market conditions
- Technical analysis has inherent limitations
- Market sentiment and news can override technical signals
- Requires sufficient historical data for accurate predictions

## Deployment

### Local Development
```bash
python app.py
```

### Production Deployment
```bash
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### Environment Variables
Create a `.env` file for production settings:
```env
FLASK_ENV=production
FLASK_DEBUG=False
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **YouTube Tutorial**: Inspired by [Stock Market Predictor Tutorial](https://www.youtube.com/watch?v=1O_BenficgE)
- **Yahoo Finance**: For providing stock market data
- **scikit-learn**: For the machine learning framework
- **Chart.js**: For beautiful data visualization

## Support

If you encounter any issues or have questions:
1. Check the troubleshooting section below
2. Review the error logs
3. Open an issue on GitHub
4. Check the documentation

## Troubleshooting

### Common Issues

#### 1. Installation Errors
```bash
# Update pip
pip install --upgrade pip

# Install with specific versions
pip install -r requirements.txt --force-reinstall
```

#### 2. Model Training Issues
- Ensure sufficient historical data exists for the stock
- Check internet connection for data fetching
- Verify stock symbol is valid

#### 3. Chart Display Issues
- Clear browser cache
- Check browser console for JavaScript errors
- Ensure Chart.js is loading properly

#### 4. API Errors
- Verify Flask server is running
- Check CORS settings
- Review network requests in browser dev tools

### Performance Tips
- Use shorter training periods for faster model training
- Limit concurrent API requests
- Consider caching frequently accessed data
- Monitor memory usage with large datasets

---

**Happy Trading!**
