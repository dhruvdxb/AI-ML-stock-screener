"""
Trains the crossover-profitability classifier from data/trade_log.csv
(written automatically by the dashboard as crossovers resolve) and saves it
to data/model.pkl. Re-run this periodically (e.g. once a day after the
market close, or via a cron job) as more labeled trades accumulate.

Usage:
    python -m ml.train_model
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib

import config
from ml.features import FEATURE_NAMES


def main():
    if not os.path.exists(config.TRADE_LOG_PATH):
        print(f"No trade log found at {config.TRADE_LOG_PATH} yet. "
              f"Run the dashboard for a while first to accumulate trades.")
        return

    df = pd.read_csv(config.TRADE_LOG_PATH)
    if len(df) < config.MIN_TRAINING_SAMPLES:
        print(f"Only {len(df)} labeled trades logged so far; need at least "
              f"{config.MIN_TRAINING_SAMPLES} to train. The dashboard will keep "
              f"using the rule-based scorer until then.")
        return

    X = df[FEATURE_NAMES]
    y = df["label"]

    stratify = y if y.nunique() > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=stratify
    )

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=6,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test accuracy: {acc:.3f} on {len(X_test)} held-out trades")
    try:
        proba = model.predict_proba(X_test)[:, 1]
        if y_test.nunique() > 1:
            auc = roc_auc_score(y_test, proba)
            print(f"Test ROC-AUC: {auc:.3f}")
    except Exception:
        pass

    importances = sorted(zip(FEATURE_NAMES, model.feature_importances_),
                          key=lambda kv: kv[1], reverse=True)
    print("\nFeature importances:")
    for name, imp in importances:
        print(f"  {name:24s} {imp:.3f}")

    os.makedirs(os.path.dirname(config.MODEL_PATH), exist_ok=True)
    joblib.dump(model, config.MODEL_PATH)
    print(f"\nSaved model to {config.MODEL_PATH}")


if __name__ == "__main__":
    main()
