"""Step 2 - Daily academic calendar, Fall 2023 -> Nov 2026.
Class / break dates and spring + Fall 2023 finals: official Sabanci calendar.
Fall finals 2024 & 2025: first two weeks of January (Kerem).
Midterm timing: Kerem's own exam pattern (exams are on weekends)."""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data/external/academic_calendar.csv"

OFFICIAL = [  # (classes start, classes end, finals start, finals end)
    ("2023-10-02", "2024-01-05", "2024-01-06", "2024-01-19"),  # Fall 2023
    ("2024-02-15", "2024-05-29", "2024-05-30", "2024-06-09"),  # Spring 2024
    ("2024-09-23", "2024-12-31", "2025-01-01", "2025-01-14"),  # Fall 2024 (Kerem: first two weeks of Jan)
    ("2025-02-05", "2025-05-23", "2025-05-24", "2025-06-04"),  # Spring 2025
    ("2025-09-29", "2025-12-31", "2026-01-01", "2026-01-14"),  # Fall 2025 (Kerem: first two weeks of Jan)
    ("2026-02-16", "2026-05-22", "2026-06-01", "2026-06-10"),  # Spring 2026
    ("2026-09-28", "2026-12-31", "2027-01-04", "2027-01-13"),  # Fall 2026
]
SPRING_BREAKS = [("2024-04-08", "2024-04-12"), ("2025-03-31", "2025-04-04"), ("2026-03-19", "2026-03-22")]
HOLIDAYS = ["2023-10-29", "2024-01-01", "2024-04-23", "2024-05-01", "2024-05-19", "2024-10-29",
            "2025-01-01", "2025-04-23", "2025-05-01", "2025-05-19", "2025-10-29", "2026-01-01",
            "2026-04-23", "2026-05-01", "2026-05-19", "2026-10-29"]

days = pd.DataFrame(index=pd.date_range("2023-09-01", "2026-11-29", name="date"))
days["period"] = "break"

def mark(dates, label):
    idx = pd.DatetimeIndex(dates)
    days.loc[idx[idx.isin(days.index)], "period"] = label

def weekends(year, month, n):
    d = pd.date_range(f"{year}-{month:02d}-01", f"{year}-{month:02d}-28")
    sats = d[d.dayofweek == 5][:n]
    return sats, [x for s in sats for x in (s, s + pd.Timedelta(days=1))]

for cs, ce, fs, fe in OFFICIAL:
    mark(pd.date_range(cs, ce), "class")
    if pd.Timestamp(cs).month == 2:                       # spring: crowded March
        y = pd.Timestamp(cs).year
        mark(pd.date_range(f"{y}-03-01", f"{y}-03-31"), "spring_mt")
    mark(pd.date_range(fs, fe), "final")

for y in (2023, 2024, 2025, 2026):
    for month, n, label in ((11, 3, "mt1"), (12, 2, "mt2")):
        sats, wk = weekends(y, month, n)
        # weekdays Mon-Fri right before each exam weekend = study days
        mark([s - pd.Timedelta(days=k) for s in sats for k in range(1, 6)], f"{label}_prep")
        mark(wk, label)

for a, b in SPRING_BREAKS:
    mark(pd.date_range(a, b), "break")
mark(HOLIDAYS, "break")

days["is_exam"] = days.period.isin(["mt1", "mt2", "spring_mt", "final"])
days.to_csv(OUT)
print(days.period.value_counts())
