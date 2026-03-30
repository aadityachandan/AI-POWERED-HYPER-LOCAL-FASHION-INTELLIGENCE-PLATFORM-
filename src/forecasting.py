import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error

_model = None
_mape = 0
_rmse = 0


def train_forecasting_model():
    global _model, _mape, _rmse

    df = pd.read_csv("data/transactions_train.csv", on_bad_lines='skip').sample(50000)

    df["t_dat"] = pd.to_datetime(df["t_dat"])
    df["hour"] = df["t_dat"].dt.hour
    df["dow"] = df["t_dat"].dt.dayofweek

    df["temp"] = np.random.normal(25, 5, len(df))
    df["rain"] = np.random.exponential(1.5, len(df))
    df["event"] = (df["dow"] >= 5).astype(int)
    df["hist"] = 10

    df["target"] = 1

    df = df.groupby(["article_id", "dow", "hour"]).agg({
        "temp": "mean",
        "rain": "mean",
        "event": "mean",
        "hist": "mean",
        "target": "sum"
    }).reset_index()

    df["article_id"] = df["article_id"].astype(int) % 1000

    X = df[["article_id", "hour", "dow", "temp", "rain", "event", "hist"]]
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

    if _model is None:
        train_forecasting_model()

    results = []

    for i in range(hours_ahead):
        hour = (timestamp.hour + i) % 24
        dow = timestamp.weekday()

        try:
            article_feature = int(sku) % 1000
        except:
            article_feature = 0

        features = pd.DataFrame([{
            "article_id": article_feature,
            "hour": hour,
            "dow": dow,
            "temp": weather_ctx.get("temperature_celsius", 25),
            "rain": weather_ctx.get("precipitation_mm", 0),
            "event": event,
            "hist": hist_avg
        }])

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