"""Step 3 - Join steps + academic calendar + weather + housing into one analysis table.

Output: data/processed/analysis_table.csv (Fall 2023 onward, one row per day)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MOVE_DATE = "2025-09-01"   # moved from the campus dorm to a house (drives to campus)
MAX_STEPS = 30_000         # days above this are treated as sensor glitches


def main():
    steps = pd.read_csv(ROOT / "data/processed/daily_steps.csv", index_col=0, parse_dates=True)
    cal = pd.read_csv(ROOT / "data/external/academic_calendar.csv", index_col=0, parse_dates=True)
    w = pd.read_csv(ROOT / "data/external/weather.csv", index_col=0, parse_dates=True)
    w = w.rename(columns={"precipitation_sum": "precip_mm", "rain_sum": "rain_mm",
                          "temperature_2m_mean": "temp_mean", "temperature_2m_max": "temp_max",
                          "daylight_duration": "daylight_s", "wind_speed_10m_max": "wind_max"})

    d = cal.join(steps, how="inner").join(w)
    n0 = len(d)
    d = d[d.steps.notna() & (d.steps <= MAX_STEPS)]
    print(f"dropped {n0 - len(d)} days (missing or > {MAX_STEPS} steps)")

    d["dow"] = d.index.dayofweek
    d["weekend"] = d.dow >= 5
    d["daytype"] = np.where(d.weekend, "weekend", "weekday")
    d["rainy"] = d.precip_mm >= 1
    d["housing"] = np.where(d.index >= MOVE_DATE, "house", "dorm")
    d["log_steps"] = np.log(d.steps)
    d.index.name = "date"
    d.round(3).to_csv(ROOT / "data/processed/analysis_table.csv")
    print(f"{len(d)} days, {d.index.min().date()} -> {d.index.max().date()}")


if __name__ == "__main__":
    main()
