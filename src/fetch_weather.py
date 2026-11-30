"""Download daily Istanbul (Tuzla) weather from Open-Meteo and save to data/external/weather.csv.

Run on your own computer:  python src/fetch_weather.py
No API key needed.
"""
import csv
import json
import os
import urllib.request

LAT, LON = 40.89, 29.38          # Sabanci University, Tuzla. Change if you lived elsewhere.
START, END = "2018-01-01", "2026-11-29"
URL = (
    "https://archive-api.open-meteo.com/v1/archive"
    f"?latitude={LAT}&longitude={LON}&start_date={START}&end_date={END}"
    "&daily=precipitation_sum,rain_sum,temperature_2m_mean,temperature_2m_max,"
    "daylight_duration,wind_speed_10m_max&timezone=Europe%2FIstanbul"
)

with urllib.request.urlopen(URL, timeout=60) as resp:
    daily = json.load(resp)["daily"]

os.makedirs("data/external", exist_ok=True)
cols = list(daily.keys())
with open("data/external/weather.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["date" if c == "time" else c for c in cols])
    w.writerows(zip(*(daily[c] for c in cols)))

print(f"Saved {len(daily['time'])} days to data/external/weather.csv")
