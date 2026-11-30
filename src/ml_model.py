"""Step 6 - Machine learning: how predictable is my daily step count?

Task   : predict today's steps from the calendar, weather and my recent steps.
Split  : time-based - train on Sept 2023 - Dec 2025, test on Jan - Nov 2026
         (never train on the future).
Compare: two naive baselines vs. linear regression, random forest and gradient boosting.
Metric : mean absolute error (MAE) in steps - "how many steps is the prediction off, on average".
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
SPLIT = "2026-01-01"
BLUE, ORANGE, GRAY, TEXT2 = "#257de0", "#f47230", "#9c9c9c", "#666666"


def build_features():
    d = pd.read_csv(ROOT / "data/processed/analysis_table.csv", index_col=0, parse_dates=True)
    allsteps = pd.read_csv(ROOT / "data/processed/daily_steps.csv", index_col=0, parse_dates=True).steps
    allsteps = allsteps.reindex(pd.date_range(allsteps.index.min(), allsteps.index.max()))
    # recent history (only information available before the day starts)
    d["lag1"] = allsteps.shift(1).reindex(d.index)
    d["lag7"] = allsteps.shift(7).reindex(d.index)
    d["mean7"] = allsteps.shift(1).rolling(7, min_periods=4).mean().reindex(d.index)
    d["mean28"] = allsteps.shift(1).rolling(28, min_periods=14).mean().reindex(d.index)
    d["house"] = (d.housing == "house").astype(int)
    d["month"] = d.index.month
    X = pd.concat([d[["dow", "month", "house", "precip_mm", "temp_mean", "daylight_s", "wind_max",
                      "lag1", "lag7", "mean7", "mean28"]].astype(float),
                   pd.get_dummies(d.period, prefix="period", dtype=float)], axis=1)
    keep = X.notna().all(axis=1)
    return X[keep], d.steps[keep]


def main():
    X, y = build_features()
    tr, te = X.index < SPLIT, X.index >= SPLIT
    print(f"train {tr.sum()} days ({X.index[tr].min().date()} -> {X.index[tr].max().date()}), "
          f"test {te.sum()} days ({X.index[te].min().date()} -> {X.index[te].max().date()})")

    preds = {
        "Baseline: same day last week": X.lag7[te],
        "Baseline: average of last 7 days": X.mean7[te],
    }
    models = {
        "Linear regression (ridge)": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))),
        "Random forest": RandomForestRegressor(n_estimators=500, min_samples_leaf=5, random_state=42, n_jobs=-1),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=3,
                                                       subsample=0.8, random_state=42),
    }
    for name, m in models.items():
        m.fit(X[tr], y[tr])
        preds[name] = pd.Series(m.predict(X[te]), index=X.index[te])

    rows = [{"model": k, "MAE_steps": mean_absolute_error(y[te], p), "R2": r2_score(y[te], p)}
            for k, p in preds.items()]
    t = pd.DataFrame(rows)
    t.round(3).to_csv(RES / "ml_results.csv", index=False)
    print(t.round({"MAE_steps": 0, "R2": 3}).to_string(index=False))

    best = t.iloc[2:].sort_values("MAE_steps").iloc[0].model
    imp = permutation_importance(models[best], X[te], y[te], n_repeats=20, random_state=42,
                                 scoring="neg_mean_absolute_error")
    fi = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
    fi.round(1).to_csv(RES / "ml_feature_importance.csv", header=["MAE_increase_steps"])
    print(f"\nbest model: {best}\nmost useful features (MAE increase when shuffled):")
    print(fi.head(8).round(0).to_string())

    # figure: model comparison + actual vs predicted
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    tt = t.iloc[::-1]
    a1.barh(tt.model, tt.MAE_steps, color=[GRAY if k.startswith("Baseline") else BLUE for k in tt.model],
            height=0.6)
    for i, v in enumerate(tt.MAE_steps):
        a1.text(v + 30, i, f"{v:,.0f}", va="center", fontsize=9)
    a1.set_xlabel("mean absolute error (steps) - lower is better")
    a1.set_title("Prediction error on 2026 (unseen)", loc="left", fontweight="bold")
    a1.spines[["top", "right"]].set_visible(False)
    wk = pd.DataFrame({"actual": y[te], "pred": preds[best]}).resample("W").mean()
    a2.plot(wk.index, wk.actual, color=BLUE, lw=2, label="actual (weekly avg)")
    a2.plot(wk.index, wk.pred, color=ORANGE, lw=2, ls="--", label=f"{best.lower()}")
    a2.set_ylabel("steps per day")
    a2.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    a2.set_title("Actual vs. predicted, 2026", loc="left", fontweight="bold")
    a2.legend(frameon=False)
    a2.spines[["top", "right"]].set_visible(False)
    a2.grid(color="#eeeeee")
    fig.tight_layout()
    fig.savefig(FIG / "06_ml_prediction.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
