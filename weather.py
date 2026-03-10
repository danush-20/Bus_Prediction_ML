import requests
from dotenv import load_dotenv
import os

load_dotenv()

api_key = os.getenv("API_KEY")
API_KEY = api_key
CITY = "Chennai"


def get_weather():

    url = f"https://api.openweathermap.org/data/2.5/weather?q={CITY}&appid={API_KEY}&units=metric"

    try:

        response = requests.get(url, timeout=5)
        data = response.json()

        temp = data["main"]["temp"]
        humidity = data["main"]["humidity"]
        wind_speed = data["wind"]["speed"]

        weather_type = data["weather"][0]["main"].lower()

        rain = 1 if weather_type in ["rain", "drizzle", "thunderstorm"] else 0

        return {
            "temperature": temp,
            "humidity": humidity,
            "wind_speed": wind_speed,
            "rain": rain
        }

    except Exception:

        # fallback values if API fails
        return {
            "temperature": 30,
            "humidity": 60,
            "wind_speed": 3,
            "rain": 0
        }