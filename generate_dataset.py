import pandas as pd
import random
import math
from datetime import datetime, timedelta


def generate_route_dataset(output_path, seed=None):
    if seed is not None:
        random.seed(seed)

    start_date = datetime(2025, 1, 1)
    end_date = datetime(2026, 12, 31)

    total_days = (end_date - start_date).days
    rows = []
    current = start_date
    day_index = 0
    prev_rain = 0

    while current <= end_date:
        weekday = current.weekday()
        weekend = weekday >= 5

        # long-term growth trend: +25% over the full 2-year period
        trend_factor = 1 + (day_index / total_days) * 0.25

        # seasonal variation: peaks in summer, dips in winter
        day_of_year = current.timetuple().tm_yday
        seasonal_factor = 1 + 0.10 * math.sin(2 * math.pi * day_of_year / 365)

        # weekend effect varies slightly each week
        weekend_multiplier = random.uniform(0.70, 0.88) if weekend else 1.0

        # slow weekly drift — 6-month sine wave so week-over-week patterns break down
        week_number = day_index // 7
        weekly_drift = 1 + 0.05 * math.sin(2 * math.pi * week_number / 26)

        for hour in range(24):

            # base demand by hour
            if 7 <= hour <= 9:
                base = 220
            elif 17 <= hour <= 20:
                base = 260
            elif 10 <= hour <= 16:
                base = 150
            elif 0 <= hour <= 5:
                base = 40
            else:
                base = 80

            # apply day-level multipliers
            base *= weekend_multiplier
            base *= seasonal_factor

            # hourly mood — varies every single hour, not per day
            # this breaks the mechanical repetition that makes lag24 too dominant
            hourly_mood = random.uniform(0.88, 1.12)
            base *= hourly_mood

            # temperature with midday heat peak
            temperature = random.uniform(24, 36)
            if 10 <= hour <= 15:
                temperature += random.uniform(1, 3)

            # high temperature slightly reduces transit use
            if temperature > 33:
                base *= random.uniform(0.88, 0.96)

            # rain with autocorrelation — rain tends to persist hour to hour
            if prev_rain:
                rain = 1 if random.random() < 0.50 else 0
            else:
                rain = 1 if random.random() < 0.10 else 0
            prev_rain = rain

            # rain reduces passengers — stronger and more variable effect
            if rain:
                base *= random.uniform(0.70, 0.88)
                base -= random.uniform(5, 25)

            # event — rare, variable surge
            event = 1 if random.random() < 0.03 else 0
            if event:
                base *= random.uniform(1.15, 1.60)
                base += random.randint(20, 80)

            # noise scales with demand level (12% relative noise)
            noise_scale = max(5, int(base * 0.12))
            passengers = max(0, int(base * trend_factor * weekly_drift + random.randint(-noise_scale, noise_scale)))

            rows.append({
                "date": current.strftime("%Y-%m-%d"),
                "hour": hour,
                "event": event,
                "temperature": round(temperature, 2),
                "rain": rain,
                "passengers": passengers
            })

        current += timedelta(days=1)
        day_index += 1

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    print(f"Dataset created: {output_path} ({len(df)} rows)")
    return df


if __name__ == "__main__":
    import os
    os.makedirs("datasets", exist_ok=True)
    generate_route_dataset("datasets/21G.csv", seed=42)