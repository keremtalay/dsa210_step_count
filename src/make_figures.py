"""Step 5 - Figures for the README (figures/*.png)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG, RES = ROOT / "figures", ROOT / "results"
FIG.mkdir(exist_ok=True)

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlelocation": "left",
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": TEXT,
    "figure.dpi": 150, "savefig.bbox": "tight", "legend.frameon": False,
})


def spans(mask):
    """Contiguous True runs of a boolean Series -> list of (start, end)."""
    runs, start = [], None
    for day, v in mask.items():
        if v and start is None:
            start = day
        if not v and start is not None:
            runs.append((start, prev)); start = None
        prev = day
    if start is not None:
        runs.append((start, prev))
    return runs


def timeline(d):
    fig, ax = plt.subplots(figsize=(11, 4))
    for a, b in spans(d.period == "break"):
        ax.axvspan(a, b + pd.Timedelta(days=1), color="#efefef", lw=0)
    for a, b in spans(d.period == "final"):
        ax.axvspan(a, b + pd.Timedelta(days=1), color=ORANGE, alpha=0.25, lw=0)
    weekly = d.steps.rolling(7, center=True, min_periods=4).mean()
    ax.plot(weekly.index, weekly, color=BLUE, lw=2, label="7-day average steps")
    ax.axvline(pd.Timestamp("2025-09-01"), color=TEXT2, lw=1, ls="--")
    ax.text(pd.Timestamp("2025-09-08"), ax.get_ylim()[1] * 0.95, "moved out of dorm\n(drive to campus)",
            color=TEXT2, fontsize=9, va="top")
    ax.fill_between([], [], color=ORANGE, alpha=0.25, label="finals")
    ax.fill_between([], [], color="#efefef", label="breaks")
    ax.set_ylabel("steps per day")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_title("My daily steps at Sabancı, Fall 2023 – Nov 2026")
    ax.legend(loc="upper left", ncol=3)
    fig.savefig(FIG / "01_timeline.png"); plt.close(fig)


def effect_bars(df, label_col, fname, title, color_by=None):
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(df) + 1.2))
    y = np.arange(len(df))[::-1]
    colors = [BLUE if p < 0.05 else GRAY for p in df.p] if color_by is None else color_by
    ax.barh(y, df.pct, color=colors, height=0.6)
    ax.axvline(0, color=TEXT2, lw=1)
    for yi, v, p in zip(y, df.pct, df.p):
        star = " *" if p < 0.05 else ""
        ax.text(v + (1 if v >= 0 else -1), yi, f"{v:+.0f}%  (p={p:.3f}){star}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9, color=TEXT)
    ax.set_yticks(y, df[label_col])
    lim = max(abs(df.pct).max() * 1.9, 20)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("% change in daily steps")
    ax.grid(axis="y", visible=False)
    ax.set_title(title)
    return fig, ax


def main():
    d = pd.read_csv(ROOT / "data/processed/analysis_table.csv", index_col=0, parse_dates=True)
    timeline(d)

    w = pd.read_csv(RES / "finals_windows_pooled.csv")
    w2 = pd.read_csv(RES / "finals_windows_without_Spr25.csv")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(w))
    for off, df, col, lab in ((-0.2, w, BLUE, "all 6 semesters"),
                              (0.2, w2, ORANGE, "without Spring 2025 (unusual summer)")):
        ax.bar(x + off, df.pct, width=0.38, color=col, label=lab)
        for xi, v, pv in zip(x + off, df.pct, df.p):
            ax.text(xi, v + (1 if v >= 0 else -1), f"{v:+.0f}%" + ("*" if pv < 0.05 else ""),
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=9, color=TEXT)
    ax.axhline(0, color=TEXT2, lw=1)
    ax.set_xticks(x, w.window)
    ax.set_ylim(-45, 15)
    ax.set_ylabel("% change in daily steps")
    ax.grid(axis="x", visible=False)
    ax.set_title("Steps around finals vs. mid-semester")
    ax.legend(loc="lower left")
    ax.text(0, -0.17, "* p < 0.05. Controls: semester, weekday, rain, temperature.",
            transform=ax.transAxes, fontsize=9, color=TEXT2)
    fig.savefig(FIG / "02_finals_windows.png"); plt.close(fig)

    s = pd.read_csv(RES / "finals_by_semester.csv").rename(columns={"pct_diff": "pct"})
    fig, ax = effect_bars(s, "comparison", None, "Last 2 class weeks + finals vs. mid-semester, per semester",
                          color_by=[BLUE if h == "dorm" else ORANGE for h in s.housing])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="living in dorm"), Patch(color=ORANGE, label="living in house")],
              loc="lower right")
    fig.savefig(FIG / "03_finals_by_semester.png"); plt.close(fig)

    r = pd.read_csv(RES / "regression_periods.csv")
    names = {"mt1_prep": "MT1 study weekdays", "mt1": "MT1 exam weekends", "mt2_prep": "MT2 study weekdays",
             "mt2": "MT2 exam weekends", "spring_mt": "Spring March (midterms)", "final": "Finals",
             "break": "Breaks", "rainy[T.True": "Rainy day (≥1 mm)"}
    r = r[r.term.isin(names)].assign(term=lambda x: x.term.map(names))
    fig, ax = effect_bars(r, "term", None, "What changes my steps? (vs. a regular dry class day)")
    ax.text(0, -0.17, "Blue = significant (p < 0.05). One regression, also controlling weekday and temperature.",
            transform=ax.transAxes, fontsize=9, color=TEXT2)
    fig.savefig(FIG / "04_period_effects.png"); plt.close(fig)

    rec = pd.read_csv(ROOT / "data/interim/step_records.csv", parse_dates=["ts"])
    rec["date"], rec["hour"] = rec.ts.dt.normalize(), rec.ts.dt.hour
    h = rec.groupby(["date", "hour"]).value.sum().unstack(fill_value=0)
    term_wd = d[(d.period != "break") & ~d.weekend]
    h = h.loc[h.index.isin(term_wd.index)]
    prof = h.groupby(np.where(h.index >= "2025-09-01", "house", "dorm")).mean().T.loc[7:23]
    prof.round(1).to_csv(RES / "hourly_profile_housing.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(prof.index, prof["dorm"], color=BLUE, lw=2, marker="o", ms=4, label="dorm (Fall 23 – Spring 25)")
    ax.plot(prof.index, prof["house"], color=ORANGE, lw=2, marker="o", ms=4, label="house + driving (Fall 25 →)")
    ax.set_xticks(range(7, 24, 2), [f"{x:02d}:00" for x in range(7, 24, 2)])
    ax.set_ylabel("average steps in that hour")
    ax.set_title("A term weekday, hour by hour: dorm vs. house")
    ax.legend(loc="upper left")
    fig.savefig(FIG / "05_hourly_dorm_vs_house.png"); plt.close(fig)
    print("figures written:", sorted(p.name for p in FIG.glob("*.png")))


if __name__ == "__main__":
    main()
