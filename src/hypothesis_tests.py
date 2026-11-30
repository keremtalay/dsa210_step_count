"""Step 4 - Hypothesis tests. Prints results and saves tables to results/.

H1  Exams reduce my steps            (exam periods + the weeks around finals)
H2  Rain reduces my steps
H3  Moving out of the dorm (driving to campus) reduces my steps
H4  Breaks reduce my steps

Main method: OLS on log(steps) so coefficients read as % changes, controlling for
day of week and weather; HC3 robust standard errors. Mann-Whitney U tests are used
for simple two-group comparisons because daily steps are right-skewed.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

# finals used for the before/during/after windows (same as exam_calendar.py)
FINALS = {"Fall23": ("2024-01-06", "2024-01-19"), "Spr24": ("2024-05-30", "2024-06-09"),
          "Fall24": ("2025-01-01", "2025-01-14"), "Spr25": ("2025-05-24", "2025-06-04"),
          "Fall25": ("2026-01-01", "2026-01-14"), "Spr26": ("2026-06-01", "2026-06-10")}
CLASS_START = {"Fall23": "2023-10-02", "Spr24": "2024-02-15", "Fall24": "2024-09-23",
               "Spr25": "2025-02-05", "Fall25": "2025-09-29", "Spr26": "2026-02-16"}
EXAMISH = ["mt1", "mt2", "spring_mt", "mt1_prep", "mt2_prep", "break"]


def pct(coef):
    return (np.exp(coef) - 1) * 100


def mwu(label, a, b):
    return {"comparison": label, "median_a": a.median(), "median_b": b.median(),
            "pct_diff": (a.median() / b.median() - 1) * 100, "n_a": len(a), "n_b": len(b),
            "p": mannwhitneyu(a, b).pvalue}


def show(df):
    print(df.round({"median_a": 0, "median_b": 0, "pct_diff": 1, "pct": 1, "p": 4}).to_string(index=False))


def period_tests(d):
    print("\n=== H1/H2/H4: each period vs regular class weeks (same weekday/weekend type) ===")
    cls = d[d.period == "class"]
    base = {False: cls[~cls.weekend].steps, True: cls[cls.weekend].steps}
    sel = lambda p, wk: d[(d.period == p) & (d.weekend == wk)].steps
    rows = [
        mwu("MT1+MT2 study weekdays vs class weekdays",
            d[d.period.isin(["mt1_prep", "mt2_prep"]) & ~d.weekend].steps, base[False]),
        mwu("MT1 exam weekends vs class weekends", sel("mt1", True), base[True]),
        mwu("MT2 exam weekends vs class weekends", sel("mt2", True), base[True]),
        mwu("Finals weekdays vs class weekdays", sel("final", False), base[False]),
        mwu("Finals weekends vs class weekends", sel("final", True), base[True]),
        mwu("March weekdays vs class weekdays", sel("spring_mt", False), base[False]),
        mwu("March weekends vs class weekends", sel("spring_mt", True), base[True]),
        mwu("Break weekdays vs class weekdays", sel("break", False), base[False]),
        mwu("Rainy vs dry days", d[d.rainy].steps, d[~d.rainy].steps),
    ]
    t = pd.DataFrame(rows)
    show(t)
    t.to_csv(RES / "period_tests.csv", index=False)

    m = smf.ols("log_steps ~ C(period, Treatment('class')) + C(housing) + rainy + temp_mean + C(dow)",
                data=d).fit(cov_type="HC3")
    rows = []
    for k in m.params.index:
        if "period" in k or k in ("rainy[T.True]", "temp_mean", "C(housing)[T.house]"):
            name = k.replace("C(period, Treatment('class'))[T.", "").replace("C(housing)[T.", "").rstrip("]")
            rows.append({"term": name, "pct": pct(m.params[k]), "p": m.pvalues[k]})
    t = pd.DataFrame(rows)
    print(f"\nRegression log(steps) ~ period + housing + rain + temp + weekday   (R2 = {m.rsquared:.3f})")
    show(t)
    t.to_csv(RES / "regression_periods.csv", index=False)


def finals_windows(d):
    print("\n=== H1: weeks before / during / after finals vs mid-semester ===")
    rows = []
    for sem, (fs, fe) in FINALS.items():
        fs, fe = pd.Timestamp(fs), pd.Timestamp(fe)
        for day in pd.date_range(CLASS_START[sem], fe + pd.Timedelta(days=21)):
            if day not in d.index:
                continue
            rel = (day - fs).days
            if rel < -28:
                w = "baseline"
            elif rel < -14:
                w = "4-3 wks before"
            elif rel < 0:
                w = "2 wks before"
            elif day <= fe:
                w = "finals"
            elif (day - fe).days <= 7:
                w = "1 wk after"
            else:
                w = "2-3 wks after"
            rows.append((day, sem, rel, w))
    e = pd.DataFrame(rows, columns=["date", "semester", "rel", "window"]).set_index("date").join(d)
    e = e[~((e.window == "baseline") & e.period.isin(EXAMISH))]   # clean mid-semester baseline

    order = ["4-3 wks before", "2 wks before", "finals", "1 wk after", "2-3 wks after"]
    for name, data in (("all", e), ("without_Spr25", e[e["semester"] != "Spr25"])):
        # robustness: late June 2025 has an unusual multi-week low (~600 steps/day)
        m = smf.ols("log_steps ~ C(window, Treatment('baseline')) + C(semester) + C(dow) + rainy + temp_mean",
                    data=data).fit(cov_type="HC3")
        t = pd.DataFrame([{"window": w, "pct": pct(m.params[f"C(window, Treatment('baseline'))[T.{w}]"]),
                           "p": m.pvalues[f"C(window, Treatment('baseline'))[T.{w}]"]} for w in order])
        print(f"Pooled regression, {name} (semester, weekday, weather controlled)")
        show(t)
        t.to_csv(RES / ("finals_windows_pooled.csv" if name == "all" else f"finals_windows_{name}.csv"),
                 index=False)

    rows = []
    for sem in FINALS:
        x = e[e["semester"] == sem]
        r = mwu(sem, x[x.window.isin(["2 wks before", "finals"])].steps, x[x.window == "baseline"].steps)
        r["housing"] = x.housing.iloc[-1]
        rows.append(r)
    t = pd.DataFrame(rows)
    print("\nPer semester: last 2 class weeks + finals vs that semester's mid-semester")
    show(t)
    t.to_csv(RES / "finals_by_semester.csv", index=False)


def housing_tests(d):
    print("\n=== H3: dorm vs house (term time only) ===")
    term = d[d.period != "break"]
    rows = [mwu(f"house vs dorm, {dt}s", term[(term.housing == "house") & (term.daytype == dt)].steps,
                term[(term.housing == "dorm") & (term.daytype == dt)].steps) for dt in ("weekday", "weekend")]
    m = smf.ols("log_steps ~ C(housing) + C(period, Treatment('class')) + C(dow) + rainy + temp_mean",
                data=term).fit(cov_type="HC3")
    k = "C(housing)[T.house]"
    rows.append({"comparison": "regression, term time (period/weekday/weather controlled)",
                 "pct_diff": pct(m.params[k]), "p": m.pvalues[k], "n_a": len(term)})
    t = pd.DataFrame(rows)
    show(t)
    t.to_csv(RES / "housing_tests.csv", index=False)


def main():
    d = pd.read_csv(ROOT / "data/processed/analysis_table.csv", index_col=0, parse_dates=True)
    print(f"{len(d)} days, {d.index.min().date()} -> {d.index.max().date()}")
    period_tests(d)
    finals_windows(d)
    housing_tests(d)


if __name__ == "__main__":
    main()
