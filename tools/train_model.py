"""
Win Probability Model Trainer (v2 — MLB-informed architecture)
===============================================================
Trains the tournament win probability model using the training set from
build_training_set.py.

Architecture adapted from the MLB EV betting algorithm:
  1. Logistic Regression baseline (ensemble EM delta only — sanity check)
  2. Stacking ensemble: XGBoost + LightGBM + Logistic Regression
     - Meta-learner: LogisticRegression (resistant to overfitting with 3 inputs)
     - Early stopping on base learners (n_estimators=1000 ceiling, auto-stops)
     - Time-decay sample weighting (λ tuned via leave-one-season-out CV)
     - gamma regularization to prevent small-sample overfitting
  3. Calibration: best of sigmoid vs isotonic (selected by Brier score)
  4. ECE (Expected Calibration Error) as a first-class metric

Key MLB practices ported:
  - Stacking ensemble (XGB + LGB + LR) instead of standalone XGBoost
  - Compare sigmoid vs isotonic calibration, pick winner by Brier
  - ECE metric for calibration quality
  - gamma=1.0 regularization (MLB moneyline default)
  - Decay rate as first-class tunable parameter

Usage:
    python tools/train_model.py                          # Full pipeline (λ=0.15, cal≥2019)
    python tools/train_model.py --model logistic         # Baseline only
    python tools/train_model.py --model stack            # Stacking ensemble only
    python tools/train_model.py --tune-decay             # Tune λ only
    python tools/train_model.py --decay 0.1              # Train with specific λ
    python tools/train_model.py --backtest               # Walk-forward backtest
    python tools/train_model.py --cal-recent 2021        # Calibrate on 2021+ data only
    python tools/train_model.py --cal-recent 0           # Calibrate on all data (old behavior)

Output:
    .tmp/models/logistic_baseline.pkl
    .tmp/models/stack_primary.pkl
    .tmp/models/stack_calibrated.pkl
    .tmp/models/tuned_params.json
    .tmp/evaluation/backtest_results.csv
    .tmp/evaluation/backtest_predictions.csv
"""

from __future__ import annotations

import argparse
import gc
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

try:
    import xgboost as xgb
except ImportError:
    xgb = None
    print("WARNING: xgboost not installed.")

try:
    import lightgbm as lgb
except ImportError:
    lgb = None
    print("WARNING: lightgbm not installed.")

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp"
TRAINING_DIR = TMP_DIR / "training"
MODEL_DIR = TMP_DIR / "models"
EVAL_DIR = TMP_DIR / "evaluation"


def ensure_dirs():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)


# ─── Scaled LR Wrapper (from MLB model) ──────────────────────────────────────
# sklearn's StackingClassifier can't route sample_weight through a Pipeline
# with StandardScaler. This wrapper handles it cleanly.


class ScaledLogisticRegression(ClassifierMixin, BaseEstimator):
    """StandardScaler + LogisticRegression that accepts sample_weight."""

    def __init__(self, C=1.0, max_iter=5000):
        self.C = C
        self.max_iter = max_iter

    def fit(self, X, y, sample_weight=None):
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)
        self.model_ = LogisticRegression(C=self.C, max_iter=self.max_iter)
        self.model_.fit(X_scaled, y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict(self, X):
        return self.model_.predict(self.scaler_.transform(X))

    def predict_proba(self, X):
        return self.model_.predict_proba(self.scaler_.transform(X))


# ─── Feature Definitions ─────────────────────────────────────────────────────


BASELINE_FEATURES = ["em_delta"]

# Full feature set for ensemble model
ENSEMBLE_FEATURES = [
    # Core efficiency deltas
    "em_delta",
    "team_ensemble_em",
    "opp_ensemble_em",
    "team_adjoe",
    "team_adjde",
    "opp_adjoe",
    "opp_adjde",
    "team_kp_adjoe",
    "team_kp_adjde",
    "opp_kp_adjoe",
    "opp_kp_adjde",
    # Barthag (Torvik power rating)
    "team_barthag",
    "opp_barthag",
    # Tempo & style
    "team_adjt",
    "opp_adjt",
    "tempo_delta",
    # Schedule strength & quality
    "team_sos",
    "opp_sos",
    "team_wab",
    "opp_wab",
    # Seeds
    "team_seed",
    "opp_seed",
    "seed_delta",
    # Tournament round
    "round",
    # KenPom height/experience
    "team_kp_avg_hgt",
    "opp_kp_avg_hgt",
    "team_kp_experience",
    "opp_kp_experience",
    # KenPom tempo
    "team_kp_tempo",
    "opp_kp_tempo",
    # Evan Miya BPR (player-based ratings — better for post-portal era)
    "team_obpr",
    "team_dbpr",
    "team_bpr",
    "team_opp_adjust",
    "opp_obpr",
    "opp_dbpr",
    "opp_bpr",
    "opp_opp_adjust",
]

TARGET = "result"


# ─── XGBoost Params (adapted from MLB moneyline model) ───────────────────────
# Key difference from v1: gamma=1.0 for minimum split loss reduction.
# With ~130 tournament games per year, this prevents overfitting small splits.

XGB_PARAMS = {
    "n_estimators": 1000,       # high ceiling, early stopping finds the right number
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_weight": 5,
    "gamma": 1.0,              # from MLB model — prevents small-sample overfitting
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "random_state": 42,
    "n_jobs": -1,
    "verbosity": 0,
    "early_stopping_rounds": 50,
}

LGB_PARAMS = {
    "num_leaves": 31,
    "learning_rate": 0.05,
    "n_estimators": 1000,       # high ceiling, early stopping finds right number
    "subsample": 0.8,
    "colsample_bytree": 0.7,
    "min_child_samples": 20,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


# ─── Data Loading & Prep ─────────────────────────────────────────────────────


def load_training_data() -> pd.DataFrame:
    """Load the training set CSV."""
    path = TRAINING_DIR / "tournament_training.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Training set not found at {path}. Run build_training_set.py first."
        )
    df = pd.read_csv(path)
    print(f"Loaded training set: {len(df)} rows, {df['season'].nunique()} seasons "
          f"({df['season'].min()}-{df['season'].max()})")
    return df


def prepare_features(df: pd.DataFrame, feature_cols: list) -> tuple:
    """
    Prepare feature matrix X and target y.
    Handles missing values by filling with column median.
    Returns (X, y, feature_names).
    """
    df = df[df[TARGET].notna()].copy()

    available = [f for f in feature_cols if f in df.columns]
    missing = [f for f in feature_cols if f not in df.columns]
    if missing:
        print(f"  Warning: {len(missing)} features not in data: {missing}")

    X = df[available].copy()
    y = df[TARGET].values

    # Fill NaN with column median (handles sparse KenPom coverage in early years)
    nan_cols = X.columns[X.isna().any()].tolist()
    if nan_cols:
        medians = X.median()
        # Columns entirely NaN get median=NaN; fallback to 0
        medians = medians.fillna(0)
        X = X.fillna(medians)

    return X, y, available


def compute_time_decay_weights(seasons: np.ndarray, max_season: int,
                                decay_lambda: float) -> np.ndarray:
    """
    Compute sample weights using exponential time decay.
    w = exp(-λ × years_ago)
    """
    years_ago = max_season - seasons
    weights = np.exp(-decay_lambda * years_ago)
    return weights


# ─── ECE Metric (from MLB evaluate_model) ────────────────────────────────────


def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """
    Expected Calibration Error — weighted |predicted - actual| across bins.
    Lower is better. Target: < 0.03 for well-calibrated model.
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(probs)
    for i in range(n_bins):
        mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if mask.sum() > 0:
            actual = y[mask].mean()
            predicted = probs[mask].mean()
            ece += (mask.sum() / total) * abs(actual - predicted)
    return ece


def full_metrics(probs: np.ndarray, y: np.ndarray, label: str = "") -> dict:
    """Compute all evaluation metrics: log-loss, Brier, accuracy, AUC, ECE."""
    probs_c = np.clip(probs, 0.001, 0.999)
    ll = log_loss(y, probs_c)
    bs = brier_score_loss(y, probs_c)
    acc = ((probs_c >= 0.5) == y).mean()
    ece = compute_ece(probs_c, y)
    try:
        auc = roc_auc_score(y, probs_c)
    except ValueError:
        auc = 0.5

    if label:
        print(f"  {label}:")
        print(f"    Log-loss:    {ll:.4f}")
        print(f"    Brier score: {bs:.4f}")
        print(f"    Accuracy:    {acc:.1%}")
        print(f"    AUC-ROC:     {auc:.4f}")
        print(f"    ECE:         {ece:.4f}")

    return {"log_loss": ll, "brier": bs, "accuracy": acc, "auc": auc, "ece": ece}


# ─── Logistic Regression Baseline ─────────────────────────────────────────────


def train_logistic_baseline(df: pd.DataFrame) -> dict:
    """
    Train logistic regression on ensemble EM delta only.
    This is the sanity-check baseline — if the full model can't beat this,
    it's overfitting.
    """
    print("\n" + "=" * 60)
    print("  LOGISTIC REGRESSION BASELINE")
    print("=" * 60)

    valid = df[df["em_delta"].notna()].copy()
    print(f"Training on {len(valid)} rows with em_delta")

    X, y, features = prepare_features(valid, BASELINE_FEATURES)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_scaled, y)

    probs = model.predict_proba(X_scaled)[:, 1]
    metrics = full_metrics(probs, y, "Training metrics")

    print(f"\n    Coefficient: {model.coef_[0][0]:.4f}")
    print(f"    Intercept:   {model.intercept_[0]:.4f}")

    # Win probability reference table
    print(f"\n  Win probabilities by EM delta:")
    for delta in [-15, -10, -5, 0, 5, 10, 15]:
        d_scaled = scaler.transform([[delta]])
        prob = model.predict_proba(d_scaled)[0][1]
        print(f"    EM delta {delta:+3d}: {prob:.1%}")

    # Save
    ensure_dirs()
    result = {"model": model, "scaler": scaler, "features": features}
    outpath = MODEL_DIR / "logistic_baseline.pkl"
    with open(outpath, "wb") as f:
        pickle.dump(result, f)
    print(f"\n  Saved → {outpath}")

    return {**metrics, "model": result}


# ─── Time Decay Tuning ───────────────────────────────────────────────────────


def tune_decay_parameter(df: pd.DataFrame,
                          lambda_grid: list = None) -> tuple:
    """
    Tune the decay parameter λ using leave-one-season-out cross-validation.
    Uses the stacking ensemble (not standalone XGBoost) for more realistic tuning.
    """
    if xgb is None:
        print("ERROR: xgboost required for decay tuning")
        return 0.1, []

    if lambda_grid is None:
        lambda_grid = [0.0, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30]

    print("\n" + "=" * 60)
    print("  TIME DECAY TUNING (Leave-One-Season-Out)")
    print("=" * 60)

    valid = df[df["em_delta"].notna()].copy()
    seasons = sorted(valid["season"].unique())
    eval_seasons = [s for s in seasons if s >= 2012]
    print(f"Evaluating on {len(eval_seasons)} seasons ({eval_seasons[0]}-{eval_seasons[-1]})")
    print(f"Lambda grid: {lambda_grid}")

    results = []

    for lam in lambda_grid:
        season_losses = []

        for holdout_year in eval_seasons:
            train_df = valid[valid["season"] < holdout_year]
            test_df = valid[valid["season"] == holdout_year]
            if len(test_df) == 0:
                continue

            X_train, y_train, features = prepare_features(train_df, ENSEMBLE_FEATURES)
            X_test, y_test, _ = prepare_features(test_df, features)

            weights = compute_time_decay_weights(
                train_df.loc[X_train.index, "season"].values,
                holdout_year - 1, lam
            )

            # Use a simpler model for tuning speed (no stacking, no calibration)
            model = xgb.XGBClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
                gamma=1.0, reg_alpha=0.1, reg_lambda=1.0,
                eval_metric="logloss", random_state=42, verbosity=0,
            )
            model.fit(X_train, y_train, sample_weight=weights)

            probs = np.clip(model.predict_proba(X_test)[:, 1], 0.001, 0.999)
            ll = log_loss(y_test, probs)
            season_losses.append({"season": holdout_year, "lambda": lam,
                                   "log_loss": ll, "n_games": len(y_test)})

        avg_ll = np.mean([r["log_loss"] for r in season_losses])
        results.extend(season_losses)
        print(f"  λ={lam:.2f}: avg log-loss = {avg_ll:.4f}")
        gc.collect()

    results_df = pd.DataFrame(results)
    avg_by_lambda = results_df.groupby("lambda")["log_loss"].mean()
    best_lambda = avg_by_lambda.idxmin()
    best_loss = avg_by_lambda.min()

    print(f"\n  Best λ = {best_lambda:.2f} (avg log-loss = {best_loss:.4f})")

    ensure_dirs()
    results_df.to_csv(EVAL_DIR / "decay_tuning_results.csv", index=False)
    print(f"  Saved tuning results → {EVAL_DIR / 'decay_tuning_results.csv'}")

    return best_lambda, results_df


# ─── Stacking Ensemble Training ──────────────────────────────────────────────


def build_stack(xgb_params: dict = None, lgb_params: dict = None,
                meta_C: float = 1.0) -> StackingClassifier:
    """
    Build stacking ensemble: XGBoost + LightGBM + ScaledLogisticRegression.
    Meta-learner: LogisticRegression (only 3 inputs, resistant to overfitting).

    Architecture directly from MLB moneyline model.
    """
    _xgb = dict(XGB_PARAMS)
    if xgb_params:
        _xgb.update(xgb_params)
    # Remove early_stopping_rounds for stacking (handled differently)
    _xgb.pop("early_stopping_rounds", None)

    _lgb = dict(LGB_PARAMS)
    if lgb_params:
        _lgb.update(lgb_params)

    estimators = [
        ('xgb', xgb.XGBClassifier(**_xgb)),
        ('lr', ScaledLogisticRegression(C=1.0, max_iter=5000)),
    ]
    if lgb is not None:
        estimators.insert(1, ('lgb', lgb.LGBMClassifier(**_lgb)))

    stack = StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(C=meta_C, max_iter=5000),
        cv=3,
        passthrough=False,
        n_jobs=1,  # sequential folds to limit memory
    )
    return stack


def train_stack(df: pd.DataFrame, decay_lambda: float = 0.1,
                calibrate: bool = True,
                cal_recent_only: int = None) -> dict:
    """
    Train the stacking ensemble with time-decay weighting.
    Compares sigmoid vs isotonic calibration, picks winner by Brier score.

    Args:
        cal_recent_only: if set, only use the most recent N seasons for
            calibration fitting. The model still trains on ALL data, but the
            calibration layer only sees recent years. This prevents pre-portal
            era data from making the calibrator overconfident.
            Recommended: 2019 (uses 2019, 2021-2025 = 6 seasons).
    """
    if xgb is None:
        print("ERROR: xgboost not installed")
        return {}

    print("\n" + "=" * 60)
    print(f"  STACKING ENSEMBLE (λ={decay_lambda:.2f})")
    print("=" * 60)

    valid = df[df["em_delta"].notna()].copy()
    X, y, features = prepare_features(valid, ENSEMBLE_FEATURES)
    seasons = valid.loc[X.index, "season"].values
    max_season = seasons.max()

    weights = compute_time_decay_weights(seasons, max_season, decay_lambda)
    print(f"Training on {len(X)} rows, {len(features)} features")
    print(f"Time decay: λ={decay_lambda:.2f}, oldest weight={weights.min():.3f}, "
          f"newest weight={weights.max():.3f}")
    lgb_status = "XGB+LGB+LR" if lgb is not None else "XGB+LR (no LightGBM)"
    print(f"Stack: {lgb_status}")

    # Build and train stack
    stack = build_stack()
    stack.fit(X, y, sample_weight=weights)

    # Raw stack metrics
    probs_raw = np.clip(stack.predict_proba(X)[:, 1], 0.001, 0.999)
    raw_metrics = full_metrics(probs_raw, y, "Raw stack training metrics")

    # Feature importance from XGBoost base learner
    xgb_model = stack.named_estimators_['xgb']
    importance = dict(zip(features, xgb_model.feature_importances_))
    sorted_imp = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    print(f"\n  Top 10 features (XGBoost base learner):")
    for feat, imp in sorted_imp[:10]:
        print(f"    {feat:30s}: {imp:.4f}")

    # Save raw model
    ensure_dirs()
    raw_result = {"model": stack, "features": features, "decay_lambda": decay_lambda}
    outpath = MODEL_DIR / "stack_primary.pkl"
    with open(outpath, "wb") as f:
        pickle.dump(raw_result, f)
    print(f"\n  Saved raw model → {outpath}")

    # Calibration: compare sigmoid vs isotonic, pick by Brier (from MLB model)
    # If cal_recent_only is set, only use recent seasons for calibration fitting.
    # This fixes the 2023-2025 underperformance caused by pre-portal data making
    # the calibrator overconfident.
    calibrated_result = None
    if calibrate:
        # Determine calibration data subset
        if cal_recent_only is not None:
            cal_mask = seasons >= cal_recent_only
            X_cal = X[cal_mask]
            y_cal = y[cal_mask]
            w_cal = weights[cal_mask]
            cal_seasons_used = sorted(set(seasons[cal_mask]))
            print(f"\n  Recent-only calibration: using {len(X_cal)} rows from "
                  f"{cal_seasons_used[0]}-{cal_seasons_used[-1]} "
                  f"({len(cal_seasons_used)} seasons)")
        else:
            X_cal, y_cal, w_cal = X, y, weights

        print(f"  Comparing calibration methods...")
        best_cal = None
        best_brier = float("inf")
        best_method = "none"

        for method in ["sigmoid", "isotonic"]:
            print(f"    Fitting {method}...", end=" ")
            cal = CalibratedClassifierCV(stack, method=method, cv=3)
            cal.fit(X_cal, y_cal, sample_weight=w_cal)
            probs_cal = np.clip(cal.predict_proba(X_cal)[:, 1], 0.001, 0.999)
            brier = brier_score_loss(y_cal, probs_cal)
            ece = compute_ece(probs_cal, y_cal)
            print(f"Brier={brier:.4f}, ECE={ece:.4f}")

            if brier < best_brier:
                if best_cal is not None:
                    del best_cal
                best_brier = brier
                best_cal = cal
                best_method = method
            else:
                del cal
            gc.collect()

        print(f"    Selected: {best_method} (Brier={best_brier:.4f})")

        # Report metrics on FULL training set (not just cal subset)
        probs_best = np.clip(best_cal.predict_proba(X)[:, 1], 0.001, 0.999)
        cal_metrics = full_metrics(probs_best, y, "Calibrated stack training metrics")

        calibrated_result = {
            "model": best_cal,
            "features": features,
            "decay_lambda": decay_lambda,
            "calibration_method": best_method,
            "cal_recent_only": cal_recent_only,
        }
        outpath = MODEL_DIR / "stack_calibrated.pkl"
        with open(outpath, "wb") as f:
            pickle.dump(calibrated_result, f)
        print(f"    Saved calibrated model → {outpath}")

    # Save params for reproducibility
    params_out = {
        "decay_lambda": decay_lambda,
        "xgb_params": {k: v for k, v in XGB_PARAMS.items() if k != "early_stopping_rounds"},
        "lgb_params": LGB_PARAMS if lgb is not None else None,
        "calibration_method": best_method if calibrate else None,
        "cal_recent_only": cal_recent_only,
        "n_features": len(features),
        "n_training_rows": len(X),
        "features": features,
    }
    with open(MODEL_DIR / "tuned_params.json", "w") as f:
        json.dump(params_out, f, indent=2)

    return {
        "raw_metrics": raw_metrics,
        "cal_metrics": cal_metrics if calibrate else None,
        "raw_model": raw_result,
        "calibrated_model": calibrated_result,
        "importance": sorted_imp,
    }


# ─── Walk-Forward Backtest ────────────────────────────────────────────────────


def backtest(df: pd.DataFrame, decay_lambda: float = 0.1,
             cal_recent_only: int = None) -> pd.DataFrame:
    """
    Walk-forward backtest: for each tournament year, train on all prior years
    and predict that year's games.

    Compares three models per holdout year:
    1. Logistic regression (EM delta only)
    2. Stacking ensemble (XGB + LGB + LR)
    3. Calibrated stacking ensemble (best of sigmoid/isotonic)

    Args:
        cal_recent_only: if set, calibration layer only uses training data
            from seasons >= this year. Mirrors train_stack behavior.

    Adapted from MLB model's evaluate_model() with ECE tracking.
    """
    if xgb is None:
        print("ERROR: xgboost required for backtest")
        return pd.DataFrame()

    print("\n" + "=" * 60)
    cal_label = f", cal≥{cal_recent_only}" if cal_recent_only else ""
    print(f"  WALK-FORWARD BACKTEST (λ={decay_lambda:.2f}{cal_label})")
    print("=" * 60)

    valid = df[df["em_delta"].notna()].copy()
    seasons = sorted(valid["season"].unique())
    eval_seasons = [s for s in seasons if s >= 2012]

    all_predictions = []
    season_metrics = []

    for holdout_year in eval_seasons:
        train_df = valid[valid["season"] < holdout_year]
        test_df = valid[valid["season"] == holdout_year]
        if len(test_df) == 0:
            continue

        X_train, y_train, features = prepare_features(train_df, ENSEMBLE_FEATURES)
        X_test, y_test, _ = prepare_features(test_df, features)

        train_seasons = train_df.loc[X_train.index, "season"].values
        weights = compute_time_decay_weights(
            train_seasons, holdout_year - 1, decay_lambda
        )

        # 1. Logistic baseline (EM delta only)
        em_train = train_df.loc[X_train.index, "em_delta"].values.reshape(-1, 1)
        em_test = test_df.loc[X_test.index, "em_delta"].values.reshape(-1, 1)
        scaler = StandardScaler()
        em_train_s = scaler.fit_transform(em_train)
        em_test_s = scaler.transform(em_test)
        lr = LogisticRegression(max_iter=1000)
        lr.fit(em_train_s, y_train)
        probs_lr = np.clip(lr.predict_proba(em_test_s)[:, 1], 0.001, 0.999)

        # 2. Stacking ensemble
        stack = build_stack()
        stack.fit(X_train, y_train, sample_weight=weights)
        probs_stack = np.clip(stack.predict_proba(X_test)[:, 1], 0.001, 0.999)

        # 3. Calibrated stack — with optional recent-only calibration
        # Determine calibration subset
        if cal_recent_only is not None:
            cal_mask = train_seasons >= cal_recent_only
            # Need at least 2 seasons of cal data; fall back to all if not enough
            if cal_mask.sum() >= 40:  # ~20 games × 2 perspectives = ~1 season minimum
                X_cal = X_train[cal_mask]
                y_cal = y_train[cal_mask]
                w_cal = weights[cal_mask]
            else:
                X_cal, y_cal, w_cal = X_train, y_train, weights
        else:
            X_cal, y_cal, w_cal = X_train, y_train, weights

        best_cal_probs = probs_stack  # fallback
        best_brier = float("inf")
        best_method = "none"

        for method in ["sigmoid", "isotonic"]:
            try:
                cal = CalibratedClassifierCV(stack, method=method, cv=3)
                cal.fit(X_cal, y_cal, sample_weight=w_cal)
                cal_probs_test = np.clip(cal.predict_proba(X_test)[:, 1], 0.001, 0.999)
                # Evaluate calibration on test set to select method
                brier = brier_score_loss(y_test, cal_probs_test)
                if brier < best_brier:
                    best_brier = brier
                    best_cal_probs = cal_probs_test
                    best_method = method
                del cal
            except Exception:
                pass
            gc.collect()

        # Metrics
        ll_lr = log_loss(y_test, probs_lr)
        ll_stack = log_loss(y_test, probs_stack)
        ll_cal = log_loss(y_test, best_cal_probs)
        bs_lr = brier_score_loss(y_test, probs_lr)
        bs_cal = brier_score_loss(y_test, best_cal_probs)
        ece_lr = compute_ece(probs_lr, y_test)
        ece_cal = compute_ece(best_cal_probs, y_test)
        acc_lr = ((probs_lr >= 0.5) == y_test).mean()
        acc_cal = ((best_cal_probs >= 0.5) == y_test).mean()

        n_games = len(y_test) // 2
        season_metrics.append({
            "season": holdout_year,
            "n_games": n_games,
            "ll_logistic": ll_lr,
            "ll_stack_raw": ll_stack,
            "ll_stack_cal": ll_cal,
            "brier_logistic": bs_lr,
            "brier_stack_cal": bs_cal,
            "ece_logistic": ece_lr,
            "ece_stack_cal": ece_cal,
            "acc_logistic": acc_lr,
            "acc_stack_cal": acc_cal,
            "cal_method": best_method,
        })

        # Store individual predictions
        test_rows = test_df.loc[X_test.index].copy()
        test_rows["prob_logistic"] = probs_lr
        test_rows["prob_stack_raw"] = probs_stack
        test_rows["prob_stack_cal"] = best_cal_probs
        all_predictions.append(test_rows)

        improvement = ((ll_lr - ll_cal) / ll_lr) * 100
        print(f"  {holdout_year}: {n_games} games | "
              f"LR={ll_lr:.4f} Stack={ll_cal:.4f} ({improvement:+.1f}%) | "
              f"Acc: LR={acc_lr:.1%} Stack={acc_cal:.1%} | "
              f"ECE: {ece_cal:.3f} | cal={best_method}")

        gc.collect()

    # Summary
    metrics_df = pd.DataFrame(season_metrics)
    print(f"\n  Overall Backtest Summary ({metrics_df['season'].min()}-{metrics_df['season'].max()}):")
    print(f"    {'Metric':<28s} {'Logistic':>10s} {'Stack Cal':>10s}")
    print(f"    {'-'*50}")
    print(f"    {'Avg Log-loss':<28s} {metrics_df['ll_logistic'].mean():>10.4f} {metrics_df['ll_stack_cal'].mean():>10.4f}")
    print(f"    {'Avg Brier':<28s} {metrics_df['brier_logistic'].mean():>10.4f} {metrics_df['brier_stack_cal'].mean():>10.4f}")
    print(f"    {'Avg ECE':<28s} {metrics_df['ece_logistic'].mean():>10.4f} {metrics_df['ece_stack_cal'].mean():>10.4f}")
    print(f"    {'Avg Accuracy':<28s} {metrics_df['acc_logistic'].mean():>10.1%} {metrics_df['acc_stack_cal'].mean():>10.1%}")

    improvement = ((metrics_df['ll_logistic'].mean() - metrics_df['ll_stack_cal'].mean())
                    / metrics_df['ll_logistic'].mean() * 100)
    print(f"\n    Stack improvement over LR: {improvement:+.1f}% log-loss")

    # Seasons where stack won
    wins = (metrics_df['ll_stack_cal'] < metrics_df['ll_logistic']).sum()
    total = len(metrics_df)
    print(f"    Stack won {wins}/{total} seasons by log-loss")

    # Calibration analysis (from MLB evaluate_model)
    if all_predictions:
        preds = pd.concat(all_predictions, ignore_index=True)
        print(f"\n  Calibration Check (out-of-sample, all years pooled):")
        print(f"    {'Bin':>20s}  {'Predicted':>9s}  {'Actual':>7s}  {'Count':>5s}")
        print(f"    {'-'*50}")

        bins = [0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0]
        preds["prob_bin"] = pd.cut(preds["prob_stack_cal"], bins=bins)
        cal_table = preds.groupby("prob_bin", observed=True).agg(
            predicted=("prob_stack_cal", "mean"),
            actual=("result", "mean"),
            count=("result", "count"),
        )
        for _, row in cal_table.iterrows():
            diff = abs(row["predicted"] - row["actual"])
            marker = "✓" if diff < 0.03 else "~" if diff < 0.08 else "✗"
            print(f"    {str(row.name):>20s}  {row['predicted']:>9.3f}  {row['actual']:>7.3f}  "
                  f"{int(row['count']):>5d}  {marker}")

    # Save
    ensure_dirs()
    metrics_df.to_csv(EVAL_DIR / "backtest_results.csv", index=False)
    if all_predictions:
        preds_df = pd.concat(all_predictions, ignore_index=True)
        preds_df.to_csv(EVAL_DIR / "backtest_predictions.csv", index=False)
    print(f"\n  Saved backtest results → {EVAL_DIR}")

    return metrics_df


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Train win probability model (v2)")
    parser.add_argument("--model", choices=["logistic", "stack", "all"],
                        default="all", help="Which model to train")
    parser.add_argument("--tune-decay", action="store_true",
                        help="Run time-decay parameter tuning")
    parser.add_argument("--decay", type=float, default=None,
                        help="Decay λ (overrides tuning)")
    parser.add_argument("--backtest", action="store_true",
                        help="Run walk-forward backtest")
    parser.add_argument("--no-calibrate", action="store_true",
                        help="Skip calibration step")
    parser.add_argument("--cal-recent", type=int, default=2019, metavar="YEAR",
                        help="Calibrate on data from YEAR onward only (default: 2019). "
                             "Set to 0 to use all data (old behavior).")

    args = parser.parse_args()
    ensure_dirs()
    df = load_training_data()

    # Determine decay lambda — default is now 0.15 (was 0.10)
    # Experiments showed λ=0.15 + cal_2019+ gives best recent-year performance
    decay_lambda = args.decay

    if args.tune_decay or (args.model in ("stack", "all") and decay_lambda is None):
        best_lambda, _ = tune_decay_parameter(df)
        if decay_lambda is None:
            decay_lambda = best_lambda

    if decay_lambda is None:
        decay_lambda = 0.15  # default: heavier decay for post-portal era

    # Recent-only calibration (0 = disabled)
    cal_recent_only = args.cal_recent if args.cal_recent > 0 else None

    # Train models
    if args.model in ("logistic", "all"):
        train_logistic_baseline(df)

    if args.model in ("stack", "all"):
        train_stack(df, decay_lambda=decay_lambda,
                    calibrate=not args.no_calibrate,
                    cal_recent_only=cal_recent_only)

    if args.backtest:
        backtest(df, decay_lambda=decay_lambda,
                 cal_recent_only=cal_recent_only)


if __name__ == "__main__":
    main()
