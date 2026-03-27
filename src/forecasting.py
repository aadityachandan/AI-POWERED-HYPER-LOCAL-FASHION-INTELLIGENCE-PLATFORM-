import os
import datetime
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from sklearn.model_selection import train_test_split

# Global model instance
_xgb_model = None
_mape = 0.0
_rmse = 0.0

def generate_synthetic_training_data(n_samples=5000):
    """
    Generates realistic historical features for training the ML forecaster.
    """
    np.random.seed(42)
    
    # Feature 1: Hourofday (0-23)
    hours = np.random.randint(0, 24, n_samples)
    
    # Feature 2: Day of week (0-6)
    dows = np.random.randint(0, 7, n_samples)
    
    # Feature 3/4: Weather proxies
    temps = np.random.normal(25.0, 5.0, n_samples)
    precips = np.random.exponential(1.5, n_samples) * (np.random.rand(n_samples) > 0.7)
    
    # Feature 5: Event indicator (1=Sale/Fest, 0=None)
    events = np.random.choice([0, 1], p=[0.85, 0.15], size=n_samples)
    
    # Feature 6: Historical 7d rolling demand proxy
    hist_demand = np.random.poisson(15, n_samples)
    
    # Feature 7: Return rate
    return_rates = np.random.uniform(0.01, 0.15, n_samples)
    
    # Base synthetic function + noise
    # Demand peaks at around 18-20h (6-8pm)
    hour_effect = np.sin((hours - 8) * (np.pi / 24)) * 5 
    dow_effect = np.where(dows >= 5, 4.0, 0.0) # Weekend boost
    event_effect = events * 12.0
    weather_effect = np.where(precips > 5.0, -3.0, 0) + np.where(temps > 35.0, -2.0, 0)
    
    target_demand = (
        hist_demand * 0.4 + 
        hour_effect + 
        dow_effect + 
        event_effect + 
        weather_effect + 
        np.random.normal(0, 2, n_samples)
    )
    # Ensure no negative demand
    target_demand = np.maximum(0, target_demand).round()
    
    df = pd.DataFrame({
        "hour": hours,
        "dow": dows,
        "temp": temps,
        "precip": precips,
        "event_indicator": events,
        "hist_demand_7d_avg": hist_demand,
        "return_rate": return_rates,
        "target_demand": target_demand
    })
    
    return df

def train_forecasting_model():
    """
    Trains the XGBoost demand forecasting model.
    """
    global _xgb_model, _mape, _rmse
    print("Training ML Demand Forecaster (XGBoost)...")
    
    df = generate_synthetic_training_data(10000)
    X = df.drop(columns=["target_demand"])
    y = df["target_demand"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    _xgb_model = xgb.XGBRegressor(
        objective='reg:squarederror', 
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )
    
    _xgb_model.fit(X_train, y_train)
    
    # Evaluate
    preds = _xgb_model.predict(X_test)
    preds = np.maximum(0, preds)  # Relu style clip
    
    _rmse = np.sqrt(mean_squared_error(y_test, preds))
    # Replace zeros to prevent divide by zero in MAPE
    y_test_safe = np.where(y_test == 0, 1, y_test)
    _mape = mean_absolute_percentage_error(y_test_safe, preds)
    
    print(f"Model Trained! RMSE: {_rmse:.2f} | MAPE: {_mape:.2%}")

def predict_demand(sku: str, pincode: str, timestamp: datetime.datetime, weather_ctx: dict, event: int, hist_avg: float = 10.0, return_rate: float = 0.05, hours_ahead: int = 12):
    """
    Predicts hourly demand using the trained XGBoost model.
    """
    global _xgb_model, _rmse, _mape
    if _xgb_model is None:
        train_forecasting_model()
        
    temp = weather_ctx.get('temperature_celsius', 25.0)
    precip = weather_ctx.get('precipitation_mm', 0.0)
    
    forecasts = []
    
    # Generate prediction vector for future hours
    for h in range(hours_ahead):
        target_ts = timestamp + datetime.timedelta(hours=h)
        features = pd.DataFrame([{
            "hour": target_ts.hour,
            "dow": target_ts.weekday(),
            "temp": temp,
            "precip": precip,
            "event_indicator": event,
            "hist_demand_7d_avg": hist_avg,
            "return_rate": return_rate
        }])
        
        pred_val = float(_xgb_model.predict(features)[0])
        pred_val = max(0.0, pred_val)
        
        # Simple Confidence Intervals based on global RMSE assumption
        ci_lower = max(0.0, pred_val - (_rmse * 1.96 * 0.5))
        ci_upper = pred_val + (_rmse * 1.96 * 0.5)
        
        forecasts.append({
            "hour": target_ts.hour,
            "timestamp": target_ts.isoformat(),
            "predicted_demand": round(pred_val, 2),
            "ci_lower": round(ci_lower, 2),
            "ci_upper": round(ci_upper, 2)
        })
        
    evaluation_metrics = {
        "rmse": round(_rmse, 2),
        "mape": round(_mape * 100, 2)
    }
        
    return forecasts, evaluation_metrics
