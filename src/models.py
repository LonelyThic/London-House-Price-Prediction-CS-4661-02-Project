"""Final model comparison. Run from the repository root:  python -m src.models

Compares several machine learning algorithms on the team's time split
(train on sales before 2023, validate on all 2023 sales). Every model uses
the same inputs: the raw property, location and date columns plus the
leak-free previous-sale features from src/features.py.

Performance is reported two ways:
1. Regression, the competition task: MAE (the Kaggle metric), RMSE, R^2 and
   median percentage error.
2. Classification, so models can be compared with ROC curves and AUC:
   is a sale "high value", meaning at or above the median 2022 training price?

Also saves permutation feature importance and an error breakdown for the
best model. Results and figures go to reports/final/. Takes 15-30 minutes.

Add --feature-check to also re-run the distance-to-central-London check
(6 extra gradient-boosting fits).
"""
import logging
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from src.baseline import CAT_COLS, NUM_COLS, PREV_SALE_COLS, encode, median_baseline
from src.data import load_train, time_split
from src.features import add_previous_sale

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "final"
FIG = OUT / "figures"
SEED = 42

# Tree models get raw columns; linear and KNN models get log-scaled sizes and prices.
TREE_NUM = NUM_COLS + PREV_SALE_COLS
LINEAR_NUM = ["latitude", "longitude", "bathrooms", "bedrooms", "log_floor_area",
              "livingRooms", "sale_month", "sale_year", "log_prev_price_adjusted",
              "months_since_prev_sale"]
KNN_NUM = ["latitude", "longitude", "log_floor_area", "bedrooms", "bathrooms",
           "sale_year", "log_prev_price_adjusted"]

# Chart styling. Single-series charts use the deck's navy, with the best model in brick.
# Multi-series charts use a colorblind-checked palette plus line styles.
NAVY, BRICK, INK, MUTED, GRID = "#1f3a4d", "#b5523b", "#1b2a38", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
DASHES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
plt.rcParams.update({"font.family": ["Calibri", "Carlito", "DejaVu Sans"], "font.size": 11})
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # quiet missing-font notices


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(INK)


def add_model_columns(frame):
    """Log versions of skewed columns, used by the linear and KNN models."""
    frame = frame.copy()
    frame["log_floor_area"] = np.log(frame["floorAreaSqM"])
    frame["log_prev_price_adjusted"] = np.log(frame["prev_price_adjusted"])
    return frame


def linear_preprocessor():
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    categorical = make_pipeline(SimpleImputer(strategy="constant", fill_value="Missing"),
                                OneHotEncoder(handle_unknown="ignore", min_frequency=20))
    return ColumnTransformer([("num", numeric, LINEAR_NUM), ("cat", categorical, CAT_COLS)])


def knn_preprocessor():
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return ColumnTransformer([("num", numeric, KNN_NUM)])


def regressors():
    """name -> (model, input type). All are trained on log(price)."""
    return {
        "Ridge regression": (make_pipeline(linear_preprocessor(), Ridge(alpha=1.0)), "frame"),
        "K-nearest neighbors": (make_pipeline(knn_preprocessor(),
                                KNeighborsRegressor(n_neighbors=20, weights="distance")), "frame"),
        "Decision tree": (DecisionTreeRegressor(min_samples_leaf=20, random_state=SEED), "codes"),
        "Random forest": (RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=0.5,
                                                n_jobs=-1, random_state=SEED), "codes"),
        "Gradient boosting": (HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.08, max_leaf_nodes=127,
            categorical_features=list(range(len(CAT_COLS))), random_state=SEED), "codes"),
    }


def classifiers():
    """name -> (model, input type). All predict P(high-value sale)."""
    return {
        "Logistic regression": (make_pipeline(linear_preprocessor(),
                                LogisticRegression(max_iter=2000)), "frame"),
        "K-nearest neighbors": (make_pipeline(knn_preprocessor(),
                                KNeighborsClassifier(n_neighbors=20, weights="distance")), "frame"),
        "Decision tree": (DecisionTreeClassifier(min_samples_leaf=20, random_state=SEED), "codes"),
        "Random forest": (RandomForestClassifier(n_estimators=100, min_samples_leaf=3, max_features=0.5,
                                                 n_jobs=-1, random_state=SEED), "codes"),
        "Gradient boosting": (HistGradientBoostingClassifier(
            max_iter=500, learning_rate=0.08, max_leaf_nodes=127,
            categorical_features=list(range(len(CAT_COLS))), random_state=SEED), "codes"),
    }


def inputs(kind, train_f, valid_f, codes):
    if kind == "codes":
        return codes
    return train_f, valid_f


def distance_km(frame):
    """Haversine distance from Charing Cross (Danielle's feature)."""
    lat1, lon1 = np.radians(frame["latitude"]), np.radians(frame["longitude"])
    lat2, lon2 = np.radians(51.5074), np.radians(-0.1278)
    h = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def feature_check(train_f, valid_f, y_valid):
    """Does distance to central London still help on top of previous-sale features?"""
    rows = []
    a, b = train_f.copy(), valid_f.copy()
    a["distance_central_km"], b["distance_central_km"] = distance_km(a), distance_km(b)
    for name, cols in [("Previous sale", TREE_NUM),
                       ("Previous sale + distance", TREE_NUM + ["distance_central_km"])]:
        xa, xb = encode(a, b, cols)
        for seed in (42, 1, 7):
            model = HistGradientBoostingRegressor(
                max_iter=800, learning_rate=0.08, max_leaf_nodes=127,
                categorical_features=list(range(len(CAT_COLS))), random_state=seed)
            model.fit(xa, np.log(a["price"]))
            mae = mean_absolute_error(y_valid, np.exp(model.predict(xb)))
            rows.append({"features": name, "seed": seed, "mae_gbp": round(mae, 2)})
            print(f"  feature check: {name:<26} seed {seed:<3} MAE £{mae:,.0f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "feature_check_distance.csv", index=False)


def permutation_importance_gbp(model, X, y, n_rows=10000, repeats=3):
    """Increase in MAE (GBP) when each input column is shuffled."""
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), size=min(n_rows, len(X)), replace=False)
    Xs, ys = X.iloc[idx].reset_index(drop=True), np.asarray(y)[idx]
    base = mean_absolute_error(ys, np.exp(model.predict(Xs)))
    rows = []
    for col in Xs.columns:
        increases = []
        for _ in range(repeats):
            shuffled = Xs.copy()
            shuffled[col] = rng.permutation(shuffled[col].to_numpy())
            increases.append(mean_absolute_error(ys, np.exp(model.predict(shuffled))) - base)
        rows.append({"feature": col, "mae_increase_gbp": round(float(np.mean(increases)), 2)})
    return pd.DataFrame(rows).sort_values("mae_increase_gbp", ascending=False)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    train, valid = time_split(load_train(), valid_from_year=2023)
    train_f, valid_f = add_previous_sale(train, valid)
    train_f, valid_f = add_model_columns(train_f), add_model_columns(valid_f)
    codes = encode(train_f, valid_f, TREE_NUM)
    y_log = np.log(train_f["price"])
    y_valid = valid_f["price"].to_numpy()

    # ---- 1. Regression comparison --------------------------------------
    print("Regression (target: log price, scored in GBP)", flush=True)
    reg_rows, preds = [], {}
    base = median_baseline(train, valid).to_numpy()
    preds["Median baseline"] = base
    for name, (model, kind) in regressors().items():
        start = time.time()
        X_train, X_valid = inputs(kind, train_f, valid_f, codes)
        model.fit(X_train, y_log)
        preds[name] = np.exp(model.predict(X_valid))
        print(f"  {name:<22} {time.time() - start:6.0f}s", flush=True)
        if name == "Gradient boosting":
            best_model, best_X_valid = model, X_valid
    for name, p in preds.items():
        reg_rows.append({
            "model": name,
            "mae_gbp": round(mean_absolute_error(y_valid, p), 2),
            "rmse_gbp": round(float(np.sqrt(mean_squared_error(y_valid, p))), 2),
            "r2": round(r2_score(y_valid, p), 4),
            "r2_log_price": round(r2_score(np.log(y_valid), np.log(p)), 4),
            "median_abs_pct_error": round(float(np.median(np.abs(p - y_valid) / y_valid) * 100), 2),
        })
    reg = pd.DataFrame(reg_rows)
    reg.to_csv(OUT / "regression_results.csv", index=False)
    print(reg.to_string(index=False), flush=True)

    # ---- 2. Classification comparison with ROC / AUC --------------------
    threshold = float(train.loc[train["sale_year"] == 2022, "price"].median())
    y_cls_train = (train_f["price"] >= threshold).astype(int)
    y_cls_valid = (valid_f["price"] >= threshold).astype(int)
    print(f"\nClassification: high value = price >= £{threshold:,.0f} "
          f"(median 2022 training price); {y_cls_valid.mean():.1%} of 2023 sales", flush=True)
    cls_rows, roc_points = [], []
    for name, (model, kind) in classifiers().items():
        start = time.time()
        X_train, X_valid = inputs(kind, train_f, valid_f, codes)
        model.fit(X_train, y_cls_train)
        proba = model.predict_proba(X_valid)[:, 1]
        label = (proba >= 0.5).astype(int)
        fpr, tpr, _ = roc_curve(y_cls_valid, proba)
        keep = np.unique(np.linspace(0, len(fpr) - 1, 400).astype(int))
        roc_points += [{"model": name, "fpr": round(f, 5), "tpr": round(t, 5)}
                       for f, t in zip(fpr[keep], tpr[keep])]
        cls_rows.append({
            "model": name,
            "auc": round(roc_auc_score(y_cls_valid, proba), 4),
            "accuracy": round(accuracy_score(y_cls_valid, label), 4),
            "precision": round(precision_score(y_cls_valid, label), 4),
            "recall": round(recall_score(y_cls_valid, label), 4),
            "f1": round(f1_score(y_cls_valid, label), 4),
        })
        print(f"  {name:<22} AUC {cls_rows[-1]['auc']:.4f}  {time.time() - start:6.0f}s", flush=True)
    cls = pd.DataFrame(cls_rows)
    cls.to_csv(OUT / "classification_results.csv", index=False)
    pd.DataFrame(roc_points).to_csv(OUT / "roc_points.csv", index=False)
    pd.DataFrame([{"threshold_gbp": threshold,
                   "share_high_value_train": round(float(y_cls_train.mean()), 4),
                   "share_high_value_valid": round(float(y_cls_valid.mean()), 4)}]).to_csv(
        OUT / "classification_setup.csv", index=False)
    # AUC of the regression models' predicted prices, as a cross-check.
    pd.DataFrame([{"model": n, "auc_from_predicted_price": round(roc_auc_score(y_cls_valid, p), 4)}
                  for n, p in preds.items()]).to_csv(OUT / "regression_auc_check.csv", index=False)

    # ---- 3. Insights for the best model ----------------------------------
    imp = permutation_importance_gbp(best_model, best_X_valid, y_valid)
    imp.to_csv(OUT / "feature_importance.csv", index=False)

    best = preds["Gradient boosting"]
    err = pd.DataFrame({"price": y_valid, "abs_error": np.abs(best - y_valid),
                        "type": valid_f["propertyType"].fillna("Missing").to_numpy(),
                        "has_prev": valid_f["prev_price"].notna().to_numpy()})
    err["abs_pct_error"] = err["abs_error"] / err["price"] * 100
    bands = [0, 250_000, 500_000, 1_000_000, 2_000_000, np.inf]
    labels = ["Under £250k", "£250k–500k", "£500k–1m", "£1m–2m", "Over £2m"]
    err["price_band"] = pd.cut(err["price"], bands, labels=labels, right=False)
    by_band = err.groupby("price_band", observed=True).agg(
        sales=("price", "size"), mae_gbp=("abs_error", "mean"),
        median_abs_pct_error=("abs_pct_error", "median")).round(2).reset_index()
    by_band["share_of_total_error"] = (err.groupby("price_band", observed=True)["abs_error"].sum()
                                       / err["abs_error"].sum()).round(4).to_numpy()
    by_band.to_csv(OUT / "error_by_price_band.csv", index=False)
    by_prev = err.groupby("has_prev").agg(sales=("price", "size"), mae_gbp=("abs_error", "mean"),
                                          median_abs_pct_error=("abs_pct_error", "median")).round(2)
    by_prev.index = by_prev.index.map({True: "Has previous sale", False: "No previous sale"})
    by_prev.reset_index(names="group").to_csv(OUT / "error_by_previous_sale.csv", index=False)

    # ---- 4. Figures ---------------------------------------------------------
    r = reg.sort_values("mae_gbp")
    fig, ax = plt.subplots(figsize=(9, 3.9))
    colors = [BRICK if m == r.iloc[0]["model"] else NAVY for m in r["model"]]
    ax.barh(r["model"], r["mae_gbp"] / 1000, color=colors, height=0.55)
    for y, v in enumerate(r["mae_gbp"] / 1000):
        ax.text(v + 4, y, f"£{v:,.0f}k", va="center", color=INK, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, r["mae_gbp"].max() / 1000 * 1.15)
    ax.set_xlabel("Validation MAE on 2023 sales (£ thousands, lower is better)")
    ax.set_title("Regression: mean absolute error by algorithm", loc="left", fontweight="bold")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "regression_mae.png", dpi=200)
    plt.close(fig)

    roc = pd.DataFrame(roc_points)
    order = cls.sort_values("auc", ascending=False)["model"].tolist()
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=":", label="Random guess (AUC 0.50)")
    for i, name in enumerate(order):
        pts = roc[roc["model"] == name]
        auc = cls.set_index("model").loc[name, "auc"]
        ax.plot(pts["fpr"], pts["tpr"], color=SERIES[i], linestyle=DASHES[i], linewidth=2,
                label=f"{name} (AUC {auc:.3f})")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"ROC curves: is a 2023 sale at or above £{threshold / 1000:,.0f}k?",
                 loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False, fontsize=10)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "roc_curves.png", dpi=200)
    plt.close(fig)

    top = imp.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(top["feature"], top["mae_increase_gbp"] / 1000, color=NAVY, height=0.55)
    for y, v in enumerate(top["mae_increase_gbp"] / 1000):
        ax.text(v + 1, y, f"+£{v:,.0f}k", va="center", color=INK, fontsize=10)
    ax.set_xlim(0, top["mae_increase_gbp"].max() / 1000 * 1.18)
    ax.set_xlabel("Increase in MAE when the feature is shuffled (£ thousands)")
    ax.set_title("What drives the predictions: permutation importance (gradient boosting)",
                 loc="left", fontweight="bold")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.9))
    ax.bar(by_band["price_band"].astype(str), by_band["median_abs_pct_error"], color=NAVY, width=0.55)
    for x, v in enumerate(by_band["median_abs_pct_error"]):
        ax.text(x, v + 0.4, f"{v:.1f}%", ha="center", color=INK, fontsize=10)
    ax.set_ylabel("Median absolute % error")
    ax.set_title("Where the best model is least accurate: error by actual sale price",
                 loc="left", fontweight="bold")
    ax.set_ylim(0, by_band["median_abs_pct_error"].max() * 1.2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    fig.tight_layout()
    fig.savefig(FIG / "error_by_price_band.png", dpi=200)
    plt.close(fig)

    if "--feature-check" in sys.argv:
        feature_check(train_f, valid_f, y_valid)
    print(f"\nSaved results to {OUT}")


if __name__ == "__main__":
    main()
