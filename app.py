import math
import logging
from datetime import datetime, timedelta

import pandas as pd
import pickle
import numpy as np
from flask import Flask, render_template, request, jsonify

from routes import ROUTES
from stop_weights import STOP_WEIGHTS
from weather import get_weather

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

try:
    model = pickle.load(open("model.pkl", "rb"))
    logger.info("Model loaded successfully")
except FileNotFoundError:
    logger.error("model.pkl not found — run train_model.py first")
    raise

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEDULE_WINDOWS = {
    "morning": (6,  18),   # 06:00 – 18:00
    "night":   (19, 29),   # 19:00 – 05:00 (next day, hours go 19..28 then mod 24)
}

# ---------------------------------------------------------------------------
# Feature engineering (must match train_model.py exactly)
# ---------------------------------------------------------------------------

def build_features(hour: int, dow: int, date: pd.Timestamp,
                   event: int, temp: float, rain: int,
                   lag1: float, lag2: float, lag3: float, lag6: float,
                   rolling_mean_3h: float, rolling_mean_6h: float,
                   rolling_std_3h: float, route_encoded: int,
                   trend: int) -> pd.DataFrame:
    """Build a single-row feature DataFrame that matches the training schema."""
    day_of_year = date.dayofyear
    return pd.DataFrame([{
        "hour":             hour,
        "day_of_week":      dow,
        "month":            date.month,
        "day_of_year":      day_of_year,
        "weekend":          int(dow >= 5),
        "trend":            trend,
        "seasonal_sin":     np.sin(2 * np.pi * day_of_year / 365),
        "seasonal_cos":     np.cos(2 * np.pi * day_of_year / 365),
        "event":            event,
        "temperature":      temp,
        "rain":             rain,
        "temp_x_rain":      temp * rain,
        "high_temp":        int(temp > 33),
        "lag1":             lag1,
        "lag2":             lag2,
        "lag3":             lag3,
        "lag6":             lag6,
        "rolling_mean_3h":  rolling_mean_3h,
        "rolling_mean_6h":  rolling_mean_6h,
        "rolling_std_3h":   rolling_std_3h,
        "route_encoded":    route_encoded,
    }])

# ---------------------------------------------------------------------------
# Stop distribution
# ---------------------------------------------------------------------------

def distribute_stops(route: str, passengers: int) -> list[int]:
    weights = STOP_WEIGHTS[route]
    return [int(passengers * w) for w in weights]

# ---------------------------------------------------------------------------
# Schedule generation
# ---------------------------------------------------------------------------

def generate_schedule(route: str, date_str: str, event: int,
                      start_hour: int, end_hour: int) -> tuple[pd.DataFrame, float, int]:

    info         = ROUTES[route]
    capacity     = info["capacity"]
    round_trip   = info["round_trip"]
    dataset_path = info["dataset"]
    route_encoded = list(ROUTES.keys()).index(route)

    # seed lags from historical tail
    df_hist = pd.read_csv(dataset_path)
    hist_passengers = df_hist["passengers"].tolist()

    # pre-fill a rolling buffer with the last 6 historical values
    buffer = hist_passengers[-6:]  # oldest … newest

    date      = pd.to_datetime(date_str)
    dow       = date.dayofweek
    trend     = (date - pd.Timestamp("2025-01-01")).days

    weather   = get_weather()
    temp      = weather["temperature"]
    rain      = weather["rain"]

    rows = []

    for hour in range(start_hour, end_hour):

        # lags from rolling buffer (buffer[-1] = most recent)
        lag1 = buffer[-1]
        lag2 = buffer[-2] if len(buffer) >= 2 else lag1
        lag3 = buffer[-3] if len(buffer) >= 3 else lag2
        lag6 = buffer[-6] if len(buffer) >= 6 else buffer[0]

        # rolling stats over last 3 / 6 predictions
        win3 = buffer[-3:] if len(buffer) >= 3 else buffer
        win6 = buffer[-6:] if len(buffer) >= 6 else buffer
        rolling_mean_3h = float(np.mean(win3))
        rolling_mean_6h = float(np.mean(win6))
        rolling_std_3h  = float(np.std(win3)) if len(win3) > 1 else 0.0

        features   = build_features(
            hour, dow, date, event, temp, rain,
            lag1, lag2, lag3, lag6,
            rolling_mean_3h, rolling_mean_6h, rolling_std_3h,
            route_encoded, trend
        )

        prediction = max(0, int(model.predict(features)[0]))
        buses      = max(1, math.ceil(prediction / capacity))
        headway    = round(round_trip / buses, 2) if buses > 0 else 0

        # dispatch times
        actual_hour = hour % 24
        base_time = datetime.strptime(f"{actual_hour:02d}:00", "%H:%M")
        dispatch  = [
            (base_time + timedelta(minutes=i * headway)).strftime("%H:%M")
            for i in range(buses)
        ]

        # stop-level distribution
        #stop_dist = distribute_stops(route, prediction)

        rows.append({
            "hour": f"{hour % 24:02d}:00",
            "passengers": prediction,
            "buses":      buses,
            "headway":    headway,
            "dispatch":   ", ".join(dispatch),
            #"stop_dist":  stop_dist
        })

        # advance buffer
        buffer.append(prediction)

    df = pd.DataFrame(rows)
    return df, temp, rain

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():
    table    = None
    temp     = None
    rain     = None
    error    = None
    selected = {}

    if request.method == "POST":
        try:
            route    = request.form["route"]
            date_str = request.form["date"]
            event    = int(request.form.get("event", 0))
            schedule = request.form.get("schedule", "morning")

            selected = {"route": route, "date": date_str,
                        "event": event, "schedule": schedule}

            start_hour, end_hour = SCHEDULE_WINDOWS.get(schedule, (6, 18))

            df, temp, rain = generate_schedule(
                route, date_str, event, start_hour, end_hour
            )

            logger.info(
                "Schedule generated — route=%s date=%s event=%d hours=%d-%d",
                route, date_str, event, start_hour, end_hour
            )

            table = df.to_html(index=False, classes="dispatch-table", border=0)

        except Exception as exc:
            logger.exception("Schedule generation failed")
            error = str(exc)

    return render_template(
        "index.html",
        routes=list(ROUTES.keys()),
        table=table,
        temp=temp,
        rain=rain,
        error=error,
        selected=selected,
    )


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model": "loaded"})


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True)