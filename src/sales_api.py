"""
Sales Prediction API
=====================
Flask API for serving sales predictions from the trained model.

Run with: python src/sales_api.py
API will be available at: http://localhost:5000

Endpoints:
    GET  /health        - Health check
    POST /predict       - Single date prediction
    POST /predict_range - Multi-day prediction
    GET  /metrics       - Model performance metrics
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import sqlite3

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_DIR = Path(__file__).parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "sales_forecast_model.pkl"
DATABASE_PATH = PROJECT_DIR / "data" / "processed" / "sales.db"

# ============================================================================
# FLASK APP SETUP
# ============================================================================

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

# Global model storage
model_data = None
historical_data = None

# ============================================================================
# MODEL LOADING
# ============================================================================

def load_model():
    """Load the trained forecasting model."""
    global model_data
    
    if not MODEL_PATH.exists():
        print(f"Warning: Model file not found at {MODEL_PATH}")
        return False
    
    try:
        model_data = joblib.load(MODEL_PATH)
        print(f"Model loaded successfully: {model_data.get('model_name', 'Unknown')}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def load_historical_data():
    """Load historical data for generating predictions."""
    global historical_data
    
    if not DATABASE_PATH.exists():
        print(f"Warning: Database not found at {DATABASE_PATH}")
        return False
    
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        historical_data = pd.read_sql(
            "SELECT * FROM daily_summary ORDER BY Date", 
            conn
        )
        conn.close()
        
        historical_data['Date'] = pd.to_datetime(historical_data['Date'])
        print(f"Loaded {len(historical_data)} days of historical data")
        return True
    except Exception as e:
        print(f"Error loading historical data: {e}")
        return False

# ============================================================================
# PREDICTION FUNCTIONS
# ============================================================================

def generate_prediction(target_date, revenue_history):
    """Generate prediction for a single date."""
    if model_data is None:
        raise ValueError("Model not loaded")
    
    model = model_data['model']
    scaler = model_data.get('scaler')
    feature_cols = model_data['feature_cols']
    
    # Get reference data
    last_data = historical_data.iloc[-1]
    base_date = historical_data['Date'].min()
    
    # Build features
    features = {}
    
    # Time features
    features['DayOfWeek'] = target_date.weekday()
    features['Month'] = target_date.month
    features['DayOfMonth'] = target_date.day
    features['WeekOfYear'] = target_date.isocalendar()[1]
    features['Quarter'] = (target_date.month - 1) // 3 + 1
    features['IsWeekend'] = 1 if target_date.weekday() >= 5 else 0
    features['DaysSinceStart'] = (target_date - base_date).days
    
    # Lag features (use historical data)
    features['Revenue_Lag1'] = revenue_history[-1] if len(revenue_history) >= 1 else 0
    features['Revenue_Lag7'] = revenue_history[-7] if len(revenue_history) >= 7 else revenue_history[0]
    features['Revenue_Lag14'] = revenue_history[-14] if len(revenue_history) >= 14 else revenue_history[0]
    features['Revenue_Lag30'] = revenue_history[-30] if len(revenue_history) >= 30 else revenue_history[0]
    
    # Rolling stats
    last_7 = revenue_history[-7:] if len(revenue_history) >= 7 else revenue_history
    features['Revenue_MA7'] = np.mean(last_7)
    features['Revenue_MA30'] = np.mean(revenue_history[-30:]) if len(revenue_history) >= 30 else np.mean(revenue_history)
    features['Revenue_Std7'] = np.std(last_7) if len(last_7) > 1 else 0
    features['Revenue_Min7'] = np.min(last_7)
    features['Revenue_Max7'] = np.max(last_7)
    
    # Other features
    features['Orders_Lag1'] = last_data['Orders']
    features['Customers_Lag1'] = last_data['Customers']
    features['Quantity'] = last_data['Quantity']
    features['Orders'] = last_data['Orders']
    features['Customers'] = last_data['Customers']
    features['Products'] = last_data['Products']
    
    # Cyclical features
    features['DayOfWeek_Sin'] = np.sin(2 * np.pi * features['DayOfWeek'] / 7)
    features['DayOfWeek_Cos'] = np.cos(2 * np.pi * features['DayOfWeek'] / 7)
    features['Month_Sin'] = np.sin(2 * np.pi * features['Month'] / 12)
    features['Month_Cos'] = np.cos(2 * np.pi * features['Month'] / 12)
    
    # Create DataFrame with correct column order
    X = pd.DataFrame([features])[feature_cols]
    
    # Apply scaler if needed
    if scaler is not None:
        X = scaler.transform(X)
    
    # Predict
    prediction = max(0, model.predict(X)[0])
    
    return round(prediction, 2)

def predict_range(start_date, days):
    """Generate predictions for a range of dates."""
    predictions = []
    
    # Initialize with historical revenue
    revenue_history = historical_data['Revenue'].values.tolist()
    
    for i in range(days):
        target_date = start_date + timedelta(days=i)
        pred = generate_prediction(target_date, revenue_history)
        
        predictions.append({
            'date': target_date.strftime('%Y-%m-%d'),
            'predicted_sales': pred,
            'day_of_week': target_date.strftime('%A')
        })
        
        # Update history for next prediction
        revenue_history.append(pred)
    
    return predictions

# ============================================================================
# API ENDPOINTS
# ============================================================================

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_data is not None,
        'model_name': model_data.get('model_name') if model_data else None,
        'historical_data_loaded': historical_data is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict_single():
    """Predict sales for a single date."""
    try:
        # Validate model is loaded
        if model_data is None:
            return jsonify({
                'error': 'Model not loaded',
                'message': 'Please ensure the model file exists at models/sales_forecast_model.pkl'
            }), 500
        
        # Parse input
        data = request.get_json()
        
        if not data or 'date' not in data:
            return jsonify({
                'error': 'Invalid input',
                'message': 'Request body must include "date" field (format: YYYY-MM-DD)'
            }), 400
        
        # Parse date
        try:
            target_date = datetime.strptime(data['date'], '%Y-%m-%d')
        except ValueError:
            return jsonify({
                'error': 'Invalid date format',
                'message': 'Date must be in YYYY-MM-DD format'
            }), 400
        
        # Generate prediction
        revenue_history = historical_data['Revenue'].values.tolist()
        predicted_sales = generate_prediction(target_date, revenue_history)
        
        return jsonify({
            'date': data['date'],
            'predicted_sales': predicted_sales,
            'day_of_week': target_date.strftime('%A'),
            'model_used': model_data.get('model_name', 'Unknown')
        })
        
    except Exception as e:
        return jsonify({
            'error': 'Prediction failed',
            'message': str(e)
        }), 500

@app.route('/predict_range', methods=['POST'])
def predict_multiple():
    """Predict sales for a range of dates."""
    try:
        # Validate model is loaded
        if model_data is None:
            return jsonify({
                'error': 'Model not loaded',
                'message': 'Please ensure the model file exists'
            }), 500
        
        # Parse input
        data = request.get_json()
        
        if not data or 'start_date' not in data:
            return jsonify({
                'error': 'Invalid input',
                'message': 'Request body must include "start_date" field'
            }), 400
        
        # Parse date
        try:
            start_date = datetime.strptime(data['start_date'], '%Y-%m-%d')
        except ValueError:
            return jsonify({
                'error': 'Invalid date format',
                'message': 'Date must be in YYYY-MM-DD format'
            }), 400
        
        # Get number of days (default: 7)
        days = data.get('days', 7)
        
        if not isinstance(days, int) or days < 1 or days > 365:
            return jsonify({
                'error': 'Invalid days parameter',
                'message': 'Days must be an integer between 1 and 365'
            }), 400
        
        # Generate predictions
        predictions = predict_range(start_date, days)
        
        # Calculate summary statistics
        total = sum(p['predicted_sales'] for p in predictions)
        average = total / len(predictions)
        
        return jsonify({
            'start_date': data['start_date'],
            'end_date': (start_date + timedelta(days=days-1)).strftime('%Y-%m-%d'),
            'days': days,
            'predictions': predictions,
            'summary': {
                'total_predicted_sales': round(total, 2),
                'average_daily_sales': round(average, 2),
                'min_daily_sales': min(p['predicted_sales'] for p in predictions),
                'max_daily_sales': max(p['predicted_sales'] for p in predictions)
            },
            'model_used': model_data.get('model_name', 'Unknown')
        })
        
    except Exception as e:
        return jsonify({
            'error': 'Prediction failed',
            'message': str(e)
        }), 500

@app.route('/metrics', methods=['GET'])
def get_metrics():
    """Get model performance metrics."""
    if model_data is None:
        return jsonify({
            'error': 'Model not loaded',
            'message': 'Please ensure the model file exists'
        }), 500
    
    metrics = model_data.get('metrics', {})
    
    return jsonify({
        'model_name': model_data.get('model_name', 'Unknown'),
        'performance': {
            'validation': {
                'r2_score': round(metrics.get('validation_r2', 0), 4),
                'mae': round(metrics.get('validation_mae', 0), 2),
                'accuracy_interpretation': f"{metrics.get('validation_r2', 0)*100:.1f}% variance explained"
            },
            'test': {
                'r2_score': round(metrics.get('test_r2', 0), 4),
                'mae': round(metrics.get('test_mae', 0), 2),
                'accuracy_interpretation': f"{metrics.get('test_r2', 0)*100:.1f}% variance explained"
            }
        },
        'feature_count': len(model_data.get('feature_cols', [])),
        'features': model_data.get('feature_cols', [])
    })

@app.route('/historical', methods=['GET'])
def get_historical():
    """Get historical sales data summary."""
    if historical_data is None:
        return jsonify({
            'error': 'Historical data not loaded'
        }), 500
    
    # Get query parameters
    limit = request.args.get('limit', 30, type=int)
    
    recent = historical_data.tail(limit).copy()
    recent['Date'] = recent['Date'].dt.strftime('%Y-%m-%d')
    
    return jsonify({
        'total_days': len(historical_data),
        'date_range': {
            'start': historical_data['Date'].min().strftime('%Y-%m-%d'),
            'end': historical_data['Date'].max().strftime('%Y-%m-%d')
        },
        'recent_data': recent[['Date', 'Revenue', 'Orders', 'Customers']].to_dict('records'),
        'statistics': {
            'average_daily_revenue': round(historical_data['Revenue'].mean(), 2),
            'total_revenue': round(historical_data['Revenue'].sum(), 2),
            'max_daily_revenue': round(historical_data['Revenue'].max(), 2),
            'min_daily_revenue': round(historical_data['Revenue'].min(), 2)
        }
    })

@app.route('/', methods=['GET'])
def index():
    """API documentation endpoint."""
    return jsonify({
        'name': 'Sales Prediction API',
        'version': '1.0.0',
        'description': 'API for sales forecasting using machine learning',
        'endpoints': {
            'GET /': 'API documentation',
            'GET /health': 'Health check and model status',
            'POST /predict': 'Predict sales for a single date',
            'POST /predict_range': 'Predict sales for a range of dates',
            'GET /metrics': 'Get model performance metrics',
            'GET /historical': 'Get historical sales data'
        },
        'examples': {
            '/predict': {
                'method': 'POST',
                'body': {'date': '2025-01-15'},
                'response': {'date': '2025-01-15', 'predicted_sales': 15234.56}
            },
            '/predict_range': {
                'method': 'POST',
                'body': {'start_date': '2025-01-15', 'days': 7},
                'response': 'Array of daily predictions'
            }
        }
    })

# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.errorhandler(404)
def not_found(e):
    return jsonify({
        'error': 'Not found',
        'message': 'The requested endpoint does not exist',
        'available_endpoints': ['/', '/health', '/predict', '/predict_range', '/metrics', '/historical']
    }), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({
        'error': 'Internal server error',
        'message': str(e)
    }), 500

# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("=" * 60)
    print("SALES PREDICTION API")
    print("=" * 60)
    
    # Load model and data
    print("\nLoading model...")
    model_loaded = load_model()
    
    print("\nLoading historical data...")
    data_loaded = load_historical_data()
    
    if not model_loaded:
        print("\n⚠️  Warning: Model not loaded. Run sales_forecast.py first.")
    
    if not data_loaded:
        print("\n⚠️  Warning: Historical data not loaded. Run etl_pipeline.py first.")
    
    print("\n" + "=" * 60)
    print("Starting Flask server...")
    print("API available at: http://localhost:5000")
    print("=" * 60)
    print("\nEndpoints:")
    print("  GET  /           - API documentation")
    print("  GET  /health     - Health check")
    print("  POST /predict    - Single date prediction")
    print("  POST /predict_range - Multi-day prediction")
    print("  GET  /metrics    - Model metrics")
    print("  GET  /historical - Historical data")
    print("\n" + "=" * 60)
    
    # Run the server
    app.run(host='0.0.0.0', port=5000, debug=True)
