"""Step 1 - Parse the Apple Health export into daily features.

Input : data/raw/export.xml            (Apple Health > profile > Export All Health Data; NOT committed)
Output: data/interim/step_records.csv  (raw step records with timestamps; NOT committed)
        data/processed/daily_steps.csv (one row per day; committed)

The export is ~300 MB, so it is streamed with iterparse instead of loaded at once.
"""
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/export.xml"
INTERIM = ROOT / "data/interim/step_records.csv"
OUT = ROOT / "data/processed/daily_steps.csv"

METRICS = {
    "HKQuantityTypeIdentifierStepCount": "steps",
    "HKQuantityTypeIdentifierDistanceWalkingRunning": "dist_km",
    "HKQuantityTypeIdentifierFlightsClimbed": "flights",
    "HKQuantityTypeIdentifierWalkingSpeed": "walk_speed",
}


def stream_records(path):
    for _, el in ET.iterparse(path, events=("end",)):
        if el.tag == "Record":
            metric = METRICS.get(el.get("type"))
            if metric:
                yield metric, el.get("startDate"), float(el.get("value"))
            el.clear()
        elif el.tag in ("Workout", "ActivitySummary"):
            el.clear()


def main():
    rec = pd.DataFrame(stream_records(RAW), columns=["metric", "start", "value"])
    # timestamps look like "2024-01-06 13:05:16 +0300"; keep local wall-clock time
    rec["ts"] = pd.to_datetime(rec.start.str[:19])
    rec["date"] = rec.ts.dt.normalize()
    INTERIM.parent.mkdir(parents=True, exist_ok=True)
    rec[rec.metric == "steps"][["ts", "value"]].to_csv(INTERIM, index=False)

    daily = rec[rec.metric != "walk_speed"].pivot_table(
        index="date", columns="metric", values="value", aggfunc="sum")
    daily["walk_speed"] = rec[rec.metric == "walk_speed"].groupby("date").value.mean()
    daily.index.name = "date"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    daily.round(3).to_csv(OUT)
    print(f"{len(daily)} days, {daily.index.min().date()} -> {daily.index.max().date()} -> {OUT.name}")


if __name__ == "__main__":
    main()
