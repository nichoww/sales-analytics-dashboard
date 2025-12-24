"""
Sales Forecasting Model
========================
Trains machine learning models to forecast daily sales revenue.

Usage: python src/sales_forecast.py
"""

import pandas as pd
import numpy as np
import sqlite3
import joblib
import warnings
from pathlib import Path
from datetime import datetime, timedelta

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

warnings.filterwarnings('ignore')

# ============================================================================
# CONFIGURATION
# ============================================================================

PROJECT_DIR = Path(__file__).parent.parent
DATABASE_PATH = PROJECT_DIR / "data" / "processed" / "sales.db"
MODELS_DIR = PROJECT_DIR / "models"
FIGURES_DIR = PROJECT_DIR / "figures"

# Ensure directories exist
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# DATA LOADING
# ============================================================================

def load_daily_sales():
    """Load daily sales data from SQLite database."""
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)
    
    conn = sqlite3.connect(DATABASE_PATH)
    
    query = """
        SELECT Date, Revenue, Quantity, Orders, Customers, Products,
               Revenue_MA7, Revenue_MA30
        FROM daily_summary
        ORDER BY Date
    """
    
    df = pd.read_sql(query, conn)
    conn.close()
    
    # Convert date
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    print(f"Loaded {len(df)} days of sales data")
    print(f"Date range: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}")
    print(f"Average daily revenue: ${df['Revenue'].mean():,.2f}")
    
    return df

# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def engineer_features(df):
    """Create features for the forecasting model."""
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)
    
    df = df.copy()
    
    # Time-based features
    df['DayOfWeek'] = df['Date'].dt.dayofweek  # 0=Monday, 6=Sunday
    df['Month'] = df['Date'].dt.month
    df['DayOfMonth'] = df['Date'].dt.day
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
    df['Quarter'] = df['Date'].dt.quarter
    df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)
    
    # Trend feature (days since start)
    df['DaysSinceStart'] = (df['Date'] - df['Date'].min()).dt.days
    
    # Lag features
    df['Revenue_Lag1'] = df['Revenue'].shift(1)
    df['Revenue_Lag7'] = df['Revenue'].shift(7)
    df['Revenue_Lag14'] = df['Revenue'].shift(14)
    df['Revenue_Lag30'] = df['Revenue'].shift(30)
    
    # Rolling statistics (already have MA7 and MA30 from ETL)
    df['Revenue_Std7'] = df['Revenue'].rolling(window=7, min_periods=1).std()
    df['Revenue_Min7'] = df['Revenue'].rolling(window=7, min_periods=1).min()
    df['Revenue_Max7'] = df['Revenue'].rolling(window=7, min_periods=1).max()
    
    # Lag for other metrics
    df['Orders_Lag1'] = df['Orders'].shift(1)
    df['Customers_Lag1'] = df['Customers'].shift(1)
    
    # Day of week encoding (cyclical)
    df['DayOfWeek_Sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
    df['DayOfWeek_Cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
    
    # Month encoding (cyclical)
    df['Month_Sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_Cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    
    # Drop rows with NaN from lag features
    initial_len = len(df)
    df = df.dropna()
    
    print(f"Created {len([c for c in df.columns if c not in ['Date', 'Revenue']])} features")
    print(f"Dropped {initial_len - len(df)} rows due to lag features")
    print(f"Final dataset: {len(df)} samples")
    
    return df

# ============================================================================
# DATA SPLITTING
# ============================================================================

def split_data(df, train_ratio=0.70, val_ratio=0.15):
    """Split data chronologically into train/validation/test sets."""
    print("\n" + "=" * 60)
    print("DATA SPLITTING")
    print("=" * 60)
    
    # Define feature columns (exclude Date and target)
    feature_cols = [col for col in df.columns if col not in ['Date', 'Revenue']]
    
    X = df[feature_cols]
    y = df['Revenue']
    dates = df['Date']
    
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    # Split
    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_val, y_val = X.iloc[train_end:val_end], y.iloc[train_end:val_end]
    X_test, y_test = X.iloc[val_end:], y.iloc[val_end:]
    
    dates_train = dates.iloc[:train_end]
    dates_val = dates.iloc[train_end:val_end]
    dates_test = dates.iloc[val_end:]
    
    print(f"Train set: {len(X_train)} samples ({dates_train.min().strftime('%Y-%m-%d')} to {dates_train.max().strftime('%Y-%m-%d')})")
    print(f"Validation set: {len(X_val)} samples ({dates_val.min().strftime('%Y-%m-%d')} to {dates_val.max().strftime('%Y-%m-%d')})")
    print(f"Test set: {len(X_test)} samples ({dates_test.min().strftime('%Y-%m-%d')} to {dates_test.max().strftime('%Y-%m-%d')})")
    
    return {
        'X_train': X_train, 'y_train': y_train, 'dates_train': dates_train,
        'X_val': X_val, 'y_val': y_val, 'dates_val': dates_val,
        'X_test': X_test, 'y_test': y_test, 'dates_test': dates_test,
        'feature_cols': feature_cols
    }

# ============================================================================
# MODEL TRAINING
# ============================================================================

def calculate_mape(y_true, y_pred):
    """Calculate Mean Absolute Percentage Error."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    # Avoid division by zero
    mask = y_true != 0
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

def evaluate_model(model, X, y, set_name=""):
    """Evaluate model and return metrics."""
    y_pred = model.predict(X)
    
    mae = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2 = r2_score(y, y_pred)
    mape = calculate_mape(y, y_pred)
    
    return {
        'set': set_name,
        'MAE': mae,
        'RMSE': rmse,
        'R2': r2,
        'MAPE': mape,
        'predictions': y_pred
    }

def train_models(data):
    """Train and evaluate multiple models."""
    print("\n" + "=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)
    
    X_train, y_train = data['X_train'], data['y_train']
    X_val, y_val = data['X_val'], data['y_val']
    X_test, y_test = data['X_test'], data['y_test']
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Define models
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42
        )
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Use scaled data for Linear Regression, original for tree-based
        if name == 'Linear Regression':
            model.fit(X_train_scaled, y_train)
            val_metrics = evaluate_model(model, X_val_scaled, y_val, 'Validation')
            test_metrics = evaluate_model(model, X_test_scaled, y_test, 'Test')
            train_metrics = evaluate_model(model, X_train_scaled, y_train, 'Train')
        else:
            model.fit(X_train, y_train)
            val_metrics = evaluate_model(model, X_val, y_val, 'Validation')
            test_metrics = evaluate_model(model, X_test, y_test, 'Test')
            train_metrics = evaluate_model(model, X_train, y_train, 'Train')
        
        results[name] = {
            'model': model,
            'scaler': scaler if name == 'Linear Regression' else None,
            'train': train_metrics,
            'validation': val_metrics,
            'test': test_metrics
        }
        
        print(f"  Train      - R²: {train_metrics['R2']:.4f}, MAE: ${train_metrics['MAE']:,.2f}")
        print(f"  Validation - R²: {val_metrics['R2']:.4f}, MAE: ${val_metrics['MAE']:,.2f}")
        print(f"  Test       - R²: {test_metrics['R2']:.4f}, MAE: ${test_metrics['MAE']:,.2f}")
    
    return results, scaler

# ============================================================================
# MODEL SELECTION
# ============================================================================

def select_best_model(results):
    """Select the best model based on validation R² score."""
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    
    print("\n{:<20} {:>12} {:>12} {:>12} {:>12}".format(
        "Model", "Val R²", "Val MAE", "Val RMSE", "Val MAPE"
    ))
    print("-" * 70)
    
    best_model_name = None
    best_r2 = -float('inf')
    
    for name, result in results.items():
        val = result['validation']
        print("{:<20} {:>12.4f} {:>12,.0f} {:>12,.0f} {:>11.2f}%".format(
            name, val['R2'], val['MAE'], val['RMSE'], val['MAPE']
        ))
        
        if val['R2'] > best_r2:
            best_r2 = val['R2']
            best_model_name = name
    
    print("\n" + "-" * 70)
    print(f"Best Model: {best_model_name} (Validation R² = {best_r2:.4f})")
    
    return best_model_name, results[best_model_name]

# ============================================================================
# FORECASTING
# ============================================================================

def generate_forecast(model, last_data, feature_cols, scaler=None, days=30):
    """Generate forecast for the next N days."""
    print("\n" + "=" * 60)
    print(f"GENERATING {days}-DAY FORECAST")
    print("=" * 60)
    
    # Get last known values
    last_date = last_data['Date'].max()
    last_row = last_data.iloc[-1].copy()
    
    # Historical values for lag features
    revenue_history = last_data['Revenue'].values.tolist()
    orders_history = last_data['Orders'].values.tolist()
    customers_history = last_data['Customers'].values.tolist()
    
    forecasts = []
    
    for i in range(days):
        next_date = last_date + timedelta(days=i+1)
        
        # Create feature row
        features = {}
        
        # Time features
        features['DayOfWeek'] = next_date.weekday()
        features['Month'] = next_date.month
        features['DayOfMonth'] = next_date.day
        features['WeekOfYear'] = next_date.isocalendar()[1]
        features['Quarter'] = (next_date.month - 1) // 3 + 1
        features['IsWeekend'] = 1 if next_date.weekday() >= 5 else 0
        features['DaysSinceStart'] = (next_date - last_data['Date'].min()).days
        
        # Lag features (use historical + forecasted values)
        features['Revenue_Lag1'] = revenue_history[-1] if len(revenue_history) >= 1 else 0
        features['Revenue_Lag7'] = revenue_history[-7] if len(revenue_history) >= 7 else revenue_history[0]
        features['Revenue_Lag14'] = revenue_history[-14] if len(revenue_history) >= 14 else revenue_history[0]
        features['Revenue_Lag30'] = revenue_history[-30] if len(revenue_history) >= 30 else revenue_history[0]
        
        # Rolling stats from last 7 days
        last_7 = revenue_history[-7:] if len(revenue_history) >= 7 else revenue_history
        features['Revenue_MA7'] = np.mean(last_7)
        features['Revenue_MA30'] = np.mean(revenue_history[-30:]) if len(revenue_history) >= 30 else np.mean(revenue_history)
        features['Revenue_Std7'] = np.std(last_7) if len(last_7) > 1 else 0
        features['Revenue_Min7'] = np.min(last_7)
        features['Revenue_Max7'] = np.max(last_7)
        
        # Other lag features
        features['Orders_Lag1'] = orders_history[-1] if len(orders_history) >= 1 else 0
        features['Customers_Lag1'] = customers_history[-1] if len(customers_history) >= 1 else 0
        
        # Use last known values for other features
        features['Quantity'] = last_row['Quantity']
        features['Orders'] = last_row['Orders']
        features['Customers'] = last_row['Customers']
        features['Products'] = last_row['Products']
        
        # Cyclical features
        features['DayOfWeek_Sin'] = np.sin(2 * np.pi * features['DayOfWeek'] / 7)
        features['DayOfWeek_Cos'] = np.cos(2 * np.pi * features['DayOfWeek'] / 7)
        features['Month_Sin'] = np.sin(2 * np.pi * features['Month'] / 12)
        features['Month_Cos'] = np.cos(2 * np.pi * features['Month'] / 12)
        
        # Create DataFrame with correct column order
        X_forecast = pd.DataFrame([features])[feature_cols]
        
        # Apply scaler if needed
        if scaler is not None:
            X_forecast = scaler.transform(X_forecast)
        
        # Predict
        pred = model.predict(X_forecast)[0]
        
        # Ensure non-negative
        pred = max(0, pred)
        
        forecasts.append({
            'Date': next_date,
            'Forecast': pred
        })
        
        # Update history for next iteration
        revenue_history.append(pred)
    
    forecast_df = pd.DataFrame(forecasts)
    
    print(f"Forecast period: {forecast_df['Date'].min().strftime('%Y-%m-%d')} to {forecast_df['Date'].max().strftime('%Y-%m-%d')}")
    print(f"Average forecasted daily revenue: ${forecast_df['Forecast'].mean():,.2f}")
    print(f"Total forecasted revenue (30 days): ${forecast_df['Forecast'].sum():,.2f}")
    
    return forecast_df

# ============================================================================
# VISUALIZATION
# ============================================================================

def create_visualizations(data, results, best_model_name, forecast_df, feature_cols):
    """Create and save visualization plots."""
    print("\n" + "=" * 60)
    print("CREATING VISUALIZATIONS")
    print("=" * 60)
    
    best_result = results[best_model_name]
    
    # Set style
    plt.style.use('seaborn-v0_8-whitegrid')
    
    # -------------------------------------------------------------------------
    # Figure 1: Actual vs Predicted
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    
    # Plot 1a: Full timeline
    ax1 = axes[0]
    
    # Combine all dates and actuals
    all_dates = pd.concat([data['dates_train'], data['dates_val'], data['dates_test']])
    all_actuals = pd.concat([data['y_train'], data['y_val'], data['y_test']])
    
    # Get predictions for each set
    model = best_result['model']
    scaler = best_result['scaler']
    
    if scaler:
        train_pred = model.predict(scaler.transform(data['X_train']))
        val_pred = model.predict(scaler.transform(data['X_val']))
        test_pred = model.predict(scaler.transform(data['X_test']))
    else:
        train_pred = model.predict(data['X_train'])
        val_pred = model.predict(data['X_val'])
        test_pred = model.predict(data['X_test'])
    
    all_predictions = np.concatenate([train_pred, val_pred, test_pred])
    
    ax1.plot(all_dates, all_actuals, label='Actual', color='#2E86AB', linewidth=1.5, alpha=0.8)
    ax1.plot(all_dates, all_predictions, label='Predicted', color='#E94F37', linewidth=1.5, alpha=0.8)
    
    # Mark train/val/test splits
    ax1.axvline(data['dates_train'].max(), color='gray', linestyle='--', alpha=0.5, label='Train/Val Split')
    ax1.axvline(data['dates_val'].max(), color='gray', linestyle=':', alpha=0.5, label='Val/Test Split')
    
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Revenue ($)')
    ax1.set_title(f'Actual vs Predicted Revenue - {best_model_name}', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    # Plot 1b: Test set detail
    ax2 = axes[1]
    ax2.plot(data['dates_test'], data['y_test'], label='Actual', color='#2E86AB', linewidth=2, marker='o', markersize=4)
    ax2.plot(data['dates_test'], test_pred, label='Predicted', color='#E94F37', linewidth=2, marker='s', markersize=4)
    ax2.fill_between(data['dates_test'], data['y_test'], test_pred, alpha=0.3, color='gray')
    
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Revenue ($)')
    ax2.set_title('Test Set: Actual vs Predicted (Detail View)', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper left')
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / 'actual_vs_predicted.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {FIGURES_DIR / 'actual_vs_predicted.png'}")
    plt.close()
    
    # -------------------------------------------------------------------------
    # Figure 2: 30-Day Forecast
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(14, 6))
    
    # Plot last 60 days of historical data
    historical = pd.DataFrame({
        'Date': all_dates,
        'Revenue': all_actuals
    }).tail(60)
    
    ax.plot(historical['Date'], historical['Revenue'], 
            label='Historical', color='#2E86AB', linewidth=2)
    ax.plot(forecast_df['Date'], forecast_df['Forecast'], 
            label='Forecast', color='#E94F37', linewidth=2, linestyle='--', marker='o', markersize=4)
    
    # Add confidence band (simple +/- 20% for visualization)
    lower = forecast_df['Forecast'] * 0.8
    upper = forecast_df['Forecast'] * 1.2
    ax.fill_between(forecast_df['Date'], lower, upper, alpha=0.2, color='#E94F37', label='Confidence Band (±20%)')
    
    ax.axvline(historical['Date'].max(), color='green', linestyle='--', linewidth=2, label='Forecast Start')
    
    ax.set_xlabel('Date')
    ax.set_ylabel('Revenue ($)')
    ax.set_title('30-Day Sales Forecast', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left')
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=1))
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / 'forecast_30day.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {FIGURES_DIR / 'forecast_30day.png'}")
    plt.close()
    
    # -------------------------------------------------------------------------
    # Figure 3: Feature Importance (for tree-based models)
    # -------------------------------------------------------------------------
    if hasattr(model, 'feature_importances_'):
        fig, ax = plt.subplots(figsize=(10, 8))
        
        importance_df = pd.DataFrame({
            'Feature': feature_cols,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=True).tail(15)
        
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(importance_df)))
        ax.barh(importance_df['Feature'], importance_df['Importance'], color=colors)
        ax.set_xlabel('Importance')
        ax.set_title(f'Top 15 Feature Importances - {best_model_name}', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        fig.savefig(FIGURES_DIR / 'feature_importance.png', dpi=150, bbox_inches='tight')
        print(f"  Saved: {FIGURES_DIR / 'feature_importance.png'}")
        plt.close()
    
    # -------------------------------------------------------------------------
    # Figure 4: Model Comparison
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    model_names = list(results.keys())
    val_r2 = [results[m]['validation']['R2'] for m in model_names]
    val_mae = [results[m]['validation']['MAE'] for m in model_names]
    test_r2 = [results[m]['test']['R2'] for m in model_names]
    test_mae = [results[m]['test']['MAE'] for m in model_names]
    
    x = np.arange(len(model_names))
    width = 0.35
    
    # R² comparison
    ax1 = axes[0]
    bars1 = ax1.bar(x - width/2, val_r2, width, label='Validation', color='#2E86AB')
    bars2 = ax1.bar(x + width/2, test_r2, width, label='Test', color='#E94F37')
    ax1.set_ylabel('R² Score')
    ax1.set_title('Model Comparison: R² Score', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(model_names, rotation=15)
    ax1.legend()
    ax1.set_ylim(0, 1)
    
    # Add value labels
    for bar in bars1 + bars2:
        height = bar.get_height()
        ax1.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9)
    
    # MAE comparison
    ax2 = axes[1]
    bars1 = ax2.bar(x - width/2, val_mae, width, label='Validation', color='#2E86AB')
    bars2 = ax2.bar(x + width/2, test_mae, width, label='Test', color='#E94F37')
    ax2.set_ylabel('MAE ($)')
    ax2.set_title('Model Comparison: Mean Absolute Error', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(model_names, rotation=15)
    ax2.legend()
    
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / 'model_comparison.png', dpi=150, bbox_inches='tight')
    print(f"  Saved: {FIGURES_DIR / 'model_comparison.png'}")
    plt.close()
    
    print("\nAll visualizations saved to: figures/")

# ============================================================================
# SAVE MODEL
# ============================================================================

def save_model(model, scaler, feature_cols, best_model_name, metrics):
    """Save the best model and metadata."""
    print("\n" + "=" * 60)
    print("SAVING MODEL")
    print("=" * 60)
    
    model_path = MODELS_DIR / "sales_forecast_model.pkl"
    
    model_data = {
        'model': model,
        'scaler': scaler,
        'feature_cols': feature_cols,
        'model_name': best_model_name,
        'metrics': {
            'validation_r2': metrics['validation']['R2'],
            'validation_mae': metrics['validation']['MAE'],
            'test_r2': metrics['test']['R2'],
            'test_mae': metrics['test']['MAE']
        },
        'trained_at': datetime.now().isoformat()
    }
    
    joblib.dump(model_data, model_path)
    print(f"Model saved to: {model_path}")
    print(f"Model type: {best_model_name}")
    print(f"File size: {model_path.stat().st_size / 1024:.1f} KB")

# ============================================================================
# MAIN
# ============================================================================

def main():
    """Run the complete forecasting pipeline."""
    start_time = datetime.now()
    
    print("\n" + "=" * 60)
    print("SALES FORECASTING MODEL")
    print(f"Started: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)
    
    # 1. Load data
    df = load_daily_sales()
    
    # 2. Engineer features
    df_featured = engineer_features(df)
    
    # 3. Split data
    data = split_data(df_featured)
    
    # 4. Train models
    results, scaler = train_models(data)
    
    # 5. Select best model
    best_model_name, best_result = select_best_model(results)
    
    # 6. Generate forecast
    forecast_df = generate_forecast(
        best_result['model'],
        df_featured,
        data['feature_cols'],
        best_result['scaler'],
        days=30
    )
    
    # 7. Create visualizations
    create_visualizations(data, results, best_model_name, forecast_df, data['feature_cols'])
    
    # 8. Save model
    save_model(
        best_result['model'],
        best_result['scaler'],
        data['feature_cols'],
        best_model_name,
        best_result
    )
    
    # Final summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()
    
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    
    print(f"\nBest Model: {best_model_name}")
    print("\nPerformance Metrics:")
    print("-" * 40)
    print(f"  Validation R²:   {best_result['validation']['R2']:.4f}")
    print(f"  Validation MAE:  ${best_result['validation']['MAE']:,.2f}")
    print(f"  Validation MAPE: {best_result['validation']['MAPE']:.2f}%")
    print(f"  Test R²:         {best_result['test']['R2']:.4f}")
    print(f"  Test MAE:        ${best_result['test']['MAE']:,.2f}")
    print(f"  Test MAPE:       {best_result['test']['MAPE']:.2f}%")
    
    print(f"\n30-Day Forecast Summary:")
    print("-" * 40)
    print(f"  Total Forecasted Revenue: ${forecast_df['Forecast'].sum():,.2f}")
    print(f"  Average Daily Revenue:    ${forecast_df['Forecast'].mean():,.2f}")
    print(f"  Min Daily Revenue:        ${forecast_df['Forecast'].min():,.2f}")
    print(f"  Max Daily Revenue:        ${forecast_df['Forecast'].max():,.2f}")
    
    print(f"\nFiles Created:")
    print("-" * 40)
    print(f"  Model: models/sales_forecast_model.pkl")
    print(f"  Figures: figures/actual_vs_predicted.png")
    print(f"           figures/forecast_30day.png")
    print(f"           figures/feature_importance.png")
    print(f"           figures/model_comparison.png")
    
    print(f"\nTotal execution time: {duration:.2f} seconds")
    print("=" * 60)

if __name__ == "__main__":
    main()
