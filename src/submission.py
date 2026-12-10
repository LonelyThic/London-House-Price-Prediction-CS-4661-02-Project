"""Write the Kaggle submission. Run from the repository root:  python -m src.submission

Trains the final model (gradient boosting with the previous-sale features,
the best model in src/models.py) on ALL training sales from 1995-2023,
predicts the 2024 test sales and writes submissions/submission.csv in the
format of sample_submission.csv. Predictions are averaged over three random
seeds to reduce run-to-run noise. Takes about 5 minutes.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.baseline import CAT_COLS, NUM_COLS, PREV_SALE_COLS, encode
from src.data import DATA_DIR, load_test, load_train
from src.features import add_previous_sale

OUT = Path(__file__).resolve().parents[1] / "submissions" / "submission.csv"
SEEDS = [42, 1, 7]


def main():
    train, test = load_train(), load_test()
    train_f, test_f = add_previous_sale(train, test)
    X_train, X_test = encode(train_f, test_f, NUM_COLS + PREV_SALE_COLS)

    log_preds = []
    for seed in SEEDS:
        model = HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.08, max_leaf_nodes=127,
            categorical_features=list(range(len(CAT_COLS))), random_state=seed,
        )
        model.fit(X_train, np.log(train_f["price"]))
        log_preds.append(model.predict(X_test))
        print(f"Trained seed {seed}", flush=True)

    submission = pd.DataFrame({"ID": test["ID"], "price": np.exp(np.mean(log_preds, axis=0)).round(0).astype("int64")})
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv")
    assert list(submission.columns) == list(sample.columns)
    assert len(submission) == len(sample) and set(submission["ID"]) == set(sample["ID"])
    assert submission["price"].notna().all() and (submission["price"] > 0).all()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(OUT, index=False)
    print(f"Wrote {len(submission):,} predictions to {OUT}")
    print(f"Test rows with a previous sale: {test_f['prev_price'].notna().mean():.1%}")
    print(submission["price"].describe().round(0).to_string())


if __name__ == "__main__":
    main()
