import pandas as pd
import pickle
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from routes import ROUTES


def load_and_prepare_data():
    all_data = []

    for route in ROUTES:
        dataset = ROUTES[route]["dataset"]
        df = pd.read_csv(dataset)
        df["route"] = route
        all_data.append(df)

    data = pd.concat(all_data, ignore_index=True)

    # convert date
    data["date"] = pd.to_datetime(data["date"])

    # sort chronologically per route — critical for lag correctness
    data = data.sort_values(["route", "date", "hour"]).reset_index(drop=True)

    # --- time features ---
    data["day_of_week"]  = data["date"].dt.dayofweek
    data["month"]        = data["date"].dt.month
    data["day_of_year"]  = data["date"].dt.dayofyear
    data["weekend"]      = (data["day_of_week"] >= 5).astype(int)

    # days since start — captures long-term growth trend
    data["trend"] = (data["date"] - data["date"].min()).dt.days

    # explicit seasonal signals
    data["seasonal_sin"] = np.sin(2 * np.pi * data["day_of_year"] / 365)
    data["seasonal_cos"] = np.cos(2 * np.pi * data["day_of_year"] / 365)

    # temperature interaction features
    data["temp_x_rain"] = data["temperature"] * data["rain"]
    data["high_temp"]   = (data["temperature"] > 33).astype(int)

    # --- short-term lag features only (no lag24/48/72) ---
    data["lag1"] = data.groupby("route")["passengers"].shift(1)
    data["lag2"] = data.groupby("route")["passengers"].shift(2)
    data["lag3"] = data.groupby("route")["passengers"].shift(3)
    data["lag6"] = data.groupby("route")["passengers"].shift(6)

    # rolling stats — short-term momentum
    data["rolling_mean_3h"] = (
        data.groupby("route")["passengers"]
        .transform(lambda x: x.shift(1).rolling(window=3, min_periods=1).mean())
    )
    data["rolling_mean_6h"] = (
        data.groupby("route")["passengers"]
        .transform(lambda x: x.shift(1).rolling(window=6, min_periods=1).mean())
    )
    data["rolling_std_3h"] = (
        data.groupby("route")["passengers"]
        .transform(lambda x: x.shift(1).rolling(window=3, min_periods=1).std())
    ).fillna(0)

    # encode route as integer
    data["route_encoded"] = pd.factorize(data["route"])[0]

    # drop rows with NaN from lag features
    data = data.dropna()

    return data


def build_features(data):
    feature_cols = [
        # time
        "hour",
        "day_of_week",
        "month",
        "day_of_year",
        "weekend",
        "trend",
        "seasonal_sin",
        "seasonal_cos",
        # external
        "event",
        "temperature",
        "rain",
        "temp_x_rain",
        "high_temp",
        # short-term lags only
        "lag1",
        "lag2",
        "lag3",
        "lag6",
        "rolling_mean_3h",
        "rolling_mean_6h",
        "rolling_std_3h",
        # route identity
        "route_encoded",
    ]
    X = data[feature_cols]
    y = data["passengers"]
    return X, y


def evaluate_model(model, X_test, y_test, feature_cols):
    preds = model.predict(X_test)
    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)

    # print("\n--- Model Evaluation ---")
    # print(f"  MAE  : {mae:.2f} passengers")
    # print(f"  RMSE : {rmse:.2f} passengers")
    # print(f"  R²   : {r2:.4f}")

    # importances = pd.Series(model.feature_importances_, index=feature_cols)
    # print("\n--- Feature Importances (top 15) ---")
    # print(importances.sort_values(ascending=False).head(15).to_string())

    return mae, rmse, r2


def train():
    print("Loading and preparing data...")
    data = load_and_prepare_data()
    print(f"Total samples after preprocessing: {len(data)}")

    X, y = build_features(data)
    feature_cols = X.columns.tolist()

    # temporal split — shuffle=False prevents future data leaking into training
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    print("\nTraining GradientBoostingRegressor...")
    model = GradientBoostingRegressor(
        n_estimators=300,
        learning_rate=0.05,  # slow learning — more robust generalisation
        max_depth=5,         # shallow trees — less overfitting
        min_samples_leaf=10, # leaves must cover at least 10 samples
        subsample=0.8,       # 80% of data per tree — reduces feature dominance
        random_state=42,
    )
    model.fit(X_train, y_train)

    evaluate_model(model, X_test, y_test, feature_cols)

    # save model
    with open("model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("\nModel saved to model.pkl")


if __name__ == "__main__":
    train()