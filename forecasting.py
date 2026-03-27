# src/forecasting.py

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

_model = None
_mape = 0
_rmse = 0


def generate_data(n=5000):
    np.random.seed(42)

    hours = np.random.randint(0, 24, n)
    dows = np.random.randint(0, 7, n)
    temp = np.random.normal(25, 5, n)
    rain = np.random.exponential(1.5, n)
    event = np.random.choice([0, 1], size=n)
    hist = np.random.poisson(15, n)

    demand = (
        hist * 0.4
        + np.sin(hours / 24 * np.pi) * 10
        + (dows >= 5) * 5
        + event * 12
        + np.random.normal(0, 2, n)
    )

    demand = np.maximum(0, demand)

    df = pd.DataFrame({
        "hour": hours,
        "dow": dows,
        "temp": temp,
        "rain": rain,
        "event": event,
        "hist": hist,
        "target": demand
    })

    return df


def train_forecasting_model():
    global _model, _mape, _rmse

    df = generate_data(10000)

    X = df.drop("target", axis=1)
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    _model = xgb.XGBRegressor(n_estimators=100)
    _model.fit(X_train, y_train)

    preds = _model.predict(X_test)

    _rmse = np.sqrt(mean_squared_error(y_test, preds))
    _mape = mean_absolute_percentage_error(y_test, preds)

    print("Forecast Model Ready")


def predict_demand(sku, pincode, timestamp, weather_ctx, event, hist_avg, hours_ahead=12):
    global _model

    results = []

    for i in range(hours_ahead):
        hour = (timestamp.hour + i) % 24
        dow = timestamp.weekday()

        features = np.array([[ 
            hour,
            dow,
            weather_ctx.get("temperature_celsius", 25),
            weather_ctx.get("precipitation_mm", 0),
            event,
            hist_avg
        ]])

        pred = _model.predict(features)[0]

        results.append({
            "hour": int(hour),
            "demand": float(max(0, pred))
        })

    metrics = {
        "RMSE": float(_rmse),
        "MAPE": float(_mape)
    }

    return results, metrics