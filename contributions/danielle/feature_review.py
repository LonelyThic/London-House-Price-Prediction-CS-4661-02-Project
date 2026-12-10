"""Run from the repository root: python -m contributions.danielle.feature_review

Re-runs Danielle's feature tests. Each new feature is added on its own to the
team's gradient-boosting baseline (src/baseline.py), trained on sales before
2023 and scored with MAE on all 2023 sales. Results are saved to
contributions/danielle/reports/feature_results.csv. Takes about 5 minutes.

The historical average price per outcode test is not included: its original
code is not in the repository, so its result (£211,441.56) cannot be
re-created here.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

from src.baseline import NUM_COLS, gradient_boosting
from src.data import load_train, time_split

OUT = Path(__file__).resolve().parent / "reports"
CENTRAL_LAT, CENTRAL_LON = 51.5074, -0.1278  # Charing Cross


def distance_central_km(frame):
    """Haversine distance from Charing Cross, in kilometres."""
    lat1, lon1 = np.radians(frame["latitude"]), np.radians(frame["longitude"])
    lat2, lon2 = np.radians(CENTRAL_LAT), np.radians(CENTRAL_LON)
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def add_area_per_bedroom(frame):
    frame = frame.copy()
    frame["area_per_bedroom"] = frame["floorAreaSqM"] / frame["bedrooms"].replace(0, np.nan)
    return frame, NUM_COLS + ["area_per_bedroom"]


def add_distance(frame):
    frame = frame.copy()
    frame["distance_central_km"] = distance_central_km(frame)
    return frame, NUM_COLS + ["distance_central_km"]


def add_seasonal(frame):
    """Replace the month number with sine and cosine so December sits next to January."""
    frame = frame.copy()
    frame["month_sin"] = np.sin(2 * np.pi * frame["sale_month"] / 12)
    frame["month_cos"] = np.cos(2 * np.pi * frame["sale_month"] / 12)
    cols = [c for c in NUM_COLS if c != "sale_month"] + ["month_sin", "month_cos"]
    return frame, cols


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, valid = time_split(load_train(), valid_from_year=2023)
    baseline = mean_absolute_error(valid["price"], gradient_boosting(train, valid))
    rows = [{"feature_test": "Original baseline", "mae_gbp": round(baseline, 2)}]
    print(f"{'Original baseline':<30} MAE £{baseline:,.2f}", flush=True)

    for name, add in [("Area per bedroom", add_area_per_bedroom),
                      ("Distance to Central London", add_distance),
                      ("Seasonal features", add_seasonal)]:
        tr, cols = add(train)
        va, _ = add(valid)
        mae = mean_absolute_error(valid["price"], gradient_boosting(tr, va, num_cols=cols))
        rows.append({"feature_test": name, "mae_gbp": round(mae, 2)})
        print(f"{name:<30} MAE £{mae:,.2f}  (change {baseline - mae:+,.2f})", flush=True)

    results = pd.DataFrame(rows)
    results["difference_from_baseline"] = (baseline - results["mae_gbp"]).round(2) + 0.0  # avoid "-0.0"
    results.to_csv(OUT / "feature_results.csv", index=False)
    print(f"Saved {OUT / 'feature_results.csv'}")


if __name__ == "__main__":
    main()