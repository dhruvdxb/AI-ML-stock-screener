"""
Predicts whether a just-fired SMMA crossover is likely to be profitable.

Cold-start problem: on day one there's no labeled trade history yet, so a
trained classifier isn't possible. This module handles both regimes:

  - Once >= config.MIN_TRAINING_SAMPLES labeled trades exist (see
    train_model.py), a scikit-learn RandomForestClassifier is used and its
    predict_proba() output is shown as the confidence.
  - Until then, a transparent rule-based scorer (documented below) stands
    in, built around the assignment's stated hypothesis that a burst in LTQ
    in the trade's direction, confirmed by order-book imbalance and price
    momentum, favors acceptance.

Either way the caller gets back (probability, decision, explanation).
"""

import os
from typing import Dict, Tuple

import config
from ml.features import FEATURE_NAMES

DECISION_THRESHOLD = 0.5


class CrossoverPredictor:
    def __init__(self):
        self._model = None
        self._try_load_model()

    def _try_load_model(self):
        if os.path.exists(config.MODEL_PATH):
            try:
                import joblib
                self._model = joblib.load(config.MODEL_PATH)
            except Exception:
                self._model = None

    def refresh(self):
        """Re-check disk for a newly (re)trained model, e.g. after
        train_model.py has been run in another terminal."""
        self._try_load_model()

    @property
    def using_trained_model(self) -> bool:
        return self._model is not None

    def predict(self, features: Dict[str, float]) -> Tuple[float, str, str]:
        if self._model is not None:
            return self._predict_ml(features)
        return self._predict_rule_based(features)

    # ------------------------------------------------------------------
    def _predict_ml(self, features: Dict[str, float]) -> Tuple[float, str, str]:
        import pandas as pd
        row = {name: features.get(name, 0.0) for name in FEATURE_NAMES}
        x = pd.DataFrame([row], columns=FEATURE_NAMES)
        proba = float(self._model.predict_proba(x)[0][1])  # P(profitable)
        decision = "ACCEPT" if proba >= DECISION_THRESHOLD else "AVOID"

        # Explain using the model's feature importances (which inputs drove
        # this family of predictions the most), phrased for this instance.
        try:
            importances = dict(zip(FEATURE_NAMES, self._model.feature_importances_))
            top = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)[:3]
            reasons = [f"{name} ({features.get(name, 0):.2f})" for name, _ in top]
            explanation = (
                f"ML model trained on {self._n_training_samples()} past trades predicts "
                f"{proba*100:.0f}% chance of profit. Most influential factors this trade: "
                + ", ".join(reasons) + "."
            )
        except Exception:
            explanation = f"ML model predicts {proba*100:.0f}% chance of profit."

        return proba, decision, explanation

    def _n_training_samples(self) -> str:
        try:
            import csv
            with open(config.TRADE_LOG_PATH) as f:
                return str(sum(1 for _ in csv.reader(f)) - 1)
        except Exception:
            return "several"

    # ------------------------------------------------------------------
    def _predict_rule_based(self, features: Dict[str, float]) -> Tuple[float, str, str]:
        """
        Transparent heuristic used until enough labeled trades exist to
        train a real model. Score in [0, 1], built from four signals, each
        contributing when it lines up with the trade's direction:

          1. LTQ burst: avg LTQ(2min) notably higher than avg LTQ(5min)
             (the assignment's core hypothesis).
          2. Order-book imbalance in the trade's direction.
          3. Price momentum (20min) in the trade's direction.
          4. Strength of the SMMA separation (bigger gap = more conviction).
        """
        direction = features.get("signal_direction_num", 1.0)
        reasons = []

        ltq_ratio = features.get("ltq_ratio_2v5", 1.0)
        ltq_score = max(0.0, min(1.0, (ltq_ratio - 1.0) / 1.5))  # ratio 1.0->0, 2.5+->1
        if ltq_ratio > 1.3:
            reasons.append(f"LTQ burst detected (2min/5min avg ratio {ltq_ratio:.2f})")
        elif ltq_ratio < 0.8:
            reasons.append(f"LTQ is fading, not bursting (ratio {ltq_ratio:.2f})")

        imbalance = features.get("bid_ask_imbalance", 0.0) * direction
        imbalance_score = max(0.0, min(1.0, (imbalance + 0.3) / 0.6))
        if imbalance > 0.05:
            reasons.append("order book skewed in the trade's favor")
        elif imbalance < -0.05:
            reasons.append("order book skewed against the trade")

        momentum = features.get("price_momentum_20min", 0.0) * direction
        momentum_score = max(0.0, min(1.0, (momentum + 0.01) / 0.02))
        if momentum > 0.002:
            reasons.append("20min price momentum supports the trade")
        elif momentum < -0.002:
            reasons.append("20min price momentum opposes the trade")

        gap = abs(features.get("smma_gap_pct", 0.0))
        gap_score = max(0.0, min(1.0, gap / 0.02))
        if gap > 0.01:
            reasons.append("strong SMMA separation (high conviction crossover)")
        else:
            reasons.append("SMMA lines are still close together (weak crossover)")

        score = (0.4 * ltq_score + 0.25 * imbalance_score
                 + 0.2 * momentum_score + 0.15 * gap_score)
        decision = "ACCEPT" if score >= DECISION_THRESHOLD else "AVOID"

        explanation = (
            f"Rule-based screen (model not yet trained -- log more trades and "
            f"run train_model.py): confidence {score*100:.0f}%. " + "; ".join(reasons) + "."
        )
        return score, decision, explanation
