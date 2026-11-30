# Exams, Rain and My Feet 👟

**What really controls how much I walk at university?**
A DSA210 project on 3+ years of my own iPhone step data (Fall 2023 – Nov 2026), combined with my exam calendar, daily weather and the day I moved out of the dorm.

![Daily steps timeline](figures/01_timeline.png)

---

## TL;DR

| Hypothesis | Result |
|---|---|
| **H1 – Exams make me walk less** | ❌ **Mostly rejected.** No drop before or during finals overall. Only my *first* semester (Fall 2023) shows a significant drop (−23%, p = 0.03). Spring midterm season (March) actually *raises* my steps by **+19%** (p = 0.002). |
| **H2 – Rain makes me walk less** | ❌ **Rejected.** Rainy days: +1% (p = 0.76). |
| **H3 – Moving out of the dorm and driving to campus cut my steps** | ✅ **Supported.** −8% on term-time days (p = 0.02), concentrated in lunchtime and evening hours. |
| **H4 – Breaks make me walk less** | ⚠️ **Weak.** −8% (p = 0.08). The large drop 2–3 weeks after finals (−35%) comes from a single summer: my **ACL injury in June 2025**. Without it, −7% (p = 0.35). |

**Bottom line:** my step count follows **how much time I spend on campus**, not how stressful the period is or what the weather is like.

---

## 1. Motivation

Exam season *feels* like the time I sit still the most: library, desk, repeat. I wanted to check that feeling against data I have been collecting without trying to, since my iPhone has been counting my steps for nine years.

## 2. Data

All data are either **my own** or **public**.

| Source | What | Period | How it was collected |
|---|---|---|---|
| **Apple Health export** (mine) | step count, distance, flights climbed, walking speed – recorded by my iPhone | 2017 – 2026 (analysis uses Sept 2023 →) | Health app → profile → *Export All Health Data* |
| **Academic calendar** | class weeks, finals, breaks, national holidays | Fall 2023 – Fall 2026 | Official [Sabancı University academic calendar](https://www.sabanciuniv.edu/en/academic-calendar) + my own exam pattern (see below) |
| **Weather** | daily precipitation, mean/max temperature, wind, daylight in Tuzla | 2018 – 2026 | [Open-Meteo historical weather API](https://open-meteo.com/) (`src/fetch_weather.py`) |
| **Housing** | dorm (Fall 2023 – Spring 2025) vs. house + driving to campus (Fall 2025 →) | — | my own record |

**How exam periods are defined**
- **Fall finals:** official dates for Fall 2023 (6–19 Jan 2024); the first two weeks of January for Fall 2024 and Fall 2025.
- **Spring finals:** official dates (30 May–9 Jun 2024, 24 May–4 Jun 2025, 1–10 Jun 2026).
- **MT1:** my midterms fall on the first three weekends of November. **MT2:** first two weekends of December.
- **Study weekdays:** Monday–Friday right before each MT1/MT2 weekend.
- **Spring midterms:** March is my busiest month; spring breaks are excluded from it.

**Cleaning:** days above 30,000 steps would be treated as sensor glitches; none occur in the analysis window. The final table has **1,186 days**.

**Privacy:** the raw Apple Health export (`export.xml`, exact timestamps) is *not* in this repository. Only daily totals are committed.

## 3. Methods

- **Comparisons:** Mann-Whitney U tests, because daily steps are right-skewed. Every period is compared with *the same day type* (weekday vs. weekday, weekend vs. weekend) in regular class weeks, because I walk much less on normal weekends.
- **Main model:** OLS regression on `log(steps)` (coefficients read as % change), with controls for day of week, rain, temperature and, where relevant, semester. Robust (HC3) standard errors.
- **Finals windows:** each day is labeled by its distance from the start of finals (4–3 weeks before, 2 weeks before, during, 1 week after, 2–3 weeks after) and compared with mid-semester days of the same semester.
- **Robustness:** re-running without Spring 2025, whose post-finals weeks overlap with my ACL injury (see *Life events*). The number of tests is reported, and single p ≈ 0.04 results are treated as borderline.

## 4. Results

### H1 – Exams
![Effects of periods](figures/04_period_effects.png)

No exam period significantly lowers my steps. **Spring March is the one significant effect, and it goes *up*** (+19%, p = 0.002). Weekends in March are +35% compared with normal weekends (p = 0.04). My spring midterms are on weekends, so exam weekends get me out of the house and onto campus.

![Steps around finals](figures/02_finals_windows.png)

Around finals there is no drop before or during the exam period. The −35% two to three weeks *after* finals disappears once Spring 2025 is removed (see H4).

![Per semester](figures/03_finals_by_semester.png)

The per-semester picture is the most interesting part. In my **first semester (Fall 2023)**, finals season cut my steps by 23% (p = 0.03). From Spring 2025 on, the sign flips (+36%, +43%), and I walk *more* near finals than mid-semester, probably from studying on campus instead of in my room.
*(These are six separate tests on about 25–45 days each, so treat this as a pattern, not proof.)*

### H2 – Rain
Rainy days (≥ 1 mm): **+1%, p = 0.76**. Rain does not change my steps, and it does not interact with exam periods either.

### H3 – Dorm vs. house
| Term time | Dorm | House + driving | Change | p |
|---|---|---|---|---|
| Weekdays (median) | 6,320 | 5,793 | **−8%** | 0.03 |
| Weekends (median) | 5,505 | 5,136 | −7% | 0.39 |
| Regression (period, weekday, weather controlled) | | | **−8.4%** | 0.02 |

![Hourly dorm vs house](figures/05_hourly_dorm_vs_house.png)

The steps I lost are the **lunchtime (12–14h) and evening (18–23h)** walking I used to do around campus. With a car, there is a single spike at 10:00 (walking from the parking lot), and the rest of the day is flatter.

### H4 – Breaks
Break days are −8% vs. class days (p = 0.08), so the effect is weak. In June 2025 I **tore my ACL**. My steps fell below 1,000 a day for several weeks and only slowly recovered over the summer (visible in the timeline). That injury, not the break itself, creates the dramatic "post-finals" drop. It is a good example of a life event the calendar can't see.

## 5. Machine learning: can my steps be predicted?
![ML results](figures/06_ml_prediction.png)

- **Task:** predict a day's step count from the academic calendar (period, weekday, month), weather (rain, temperature, wind, daylight), housing, and my recent steps (yesterday, same day last week, last 7 and 28 days).
- **Time-based split:** train on Sept 2023 – Dec 2025 (853 days), test on unseen Jan – Nov 2026 (333 days). The model is never trained on the future.

| Model | MAE (steps) | R² |
|---|---|---|
| Baseline: same day last week | 3,547 | −1.01 |
| Baseline: average of last 7 days | 2,689 | −0.11 |
| **Linear regression (ridge)** | **2,447** | **0.07** |
| Random forest | 2,500 | 0.04 |
| Gradient boosting | 2,551 | 0.00 |

The best model beats the strongest baseline by about **9%**. Permutation importance shows *yesterday's steps* matters most, followed by the 7-day average, daylight and temperature. Exam-period features add very little, which matches the hypothesis tests. More complex models do not help: there isn't enough signal in the data to use.

## 6. Life events that affect the data
Step counts reflect my life, not just my calendar. These are the personal changes I know of that affect the data, and how the analysis handles them:

| When | Event | Effect on steps | How it's handled |
|---|---|---|---|
| Fall 2023 | Started at Sabancı, living in the campus dorm | High mid-semester activity as a new student | Part of the per-semester comparison |
| June 2025 | **ACL injury** | Below 1,000 steps/day for several weeks, slow recovery through July–August 2025 | Robustness check excluding Spring 2025 (H4, finals windows) |
| Sept 2025 | Moved out of the dorm into a house; drive to campus | −8% on term days | Tested as H3 (`housing` variable) |

*This list is ongoing. Other personal-life changes that affect the data (e.g. travel, illness, schedule changes) will be added here as I identify them, and the analysis will be updated to account for them.*

## 7. Limitations
- **Phone only, no watch:** steps are counted only when the phone is on me, so a day at the desk with the phone on the table looks like a lazy day.
- **Exam dates partly self-reported:** midterm timing comes from my own exam pattern, not per-course records.
- **Life events not yet recorded:** periods like the ACL injury distort the data until they are identified (see section 6).
- **Small samples** for MT1/MT2 weekends (24 and 12 days), so those effects can't be detected even if they exist.
- **Low R² (~3%):** day-to-day steps are mostly driven by things not in the data (plans, friends, errands).

## 8. Planned additions
- [ ] More personal-life events affecting the data (section 6), and handling for the ACL recovery period in all analyses
- [ ] Real midterm dates instead of the weekend rule
- [ ] Walking speed and flights climbed as extra outcomes
- [ ] Multiple-testing correction and confidence intervals
- [ ] Classifier for "active vs. lazy day"; exam-countdown features
- [ ] Fresh data export after Fall 2026 finals (a 7th semester)

## 9. Reproduce

```bash
pip install -r requirements.txt
# put your Apple Health export at data/raw/export.xml
python src/parse_health.py      # export.xml -> data/processed/daily_steps.csv
python src/exam_calendar.py     # -> data/external/academic_calendar.csv
python src/fetch_weather.py     # -> data/external/weather.csv
python src/build_table.py       # -> data/processed/analysis_table.csv
python src/hypothesis_tests.py  # -> results/*.csv
python src/make_figures.py      # -> figures/*.png
python src/ml_model.py          # -> results/ml_*.csv, figures/06_ml_prediction.png
```

```
├── data/
│   ├── raw/          # Apple Health export (git-ignored)
│   ├── interim/      # timestamped step records (git-ignored)
│   ├── external/     # weather + academic calendar
│   └── processed/    # daily tables used in the analysis
├── src/              # pipeline scripts, run in the order above
├── results/          # test, regression & ML tables
├── figures/
└── presentation/     # slides.pdf (+ slides.html source)
```

## AI use
AI assistance (Claude) was used for writing code, running the analysis and drafting the README and slides, as allowed in the course. The research question, data collection, exam calendar and interpretation of my own life events are mine.
