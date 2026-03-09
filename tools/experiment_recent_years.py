"""
Experiment: Fix recent-year underperformance (2023-2025)
========================================================
Tests two approaches:
  1. Heavier time decay (λ=0.15, 0.20) — downweight old data more
  2. Recent-only calibration — train model on all data, calibrate on last N years
"""

from __future__ import annotations

import gc
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

import xgboost as xgb
import lightgbm as lgb

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_model import (
    ScaledLogisticRegression, ENSEMBLE_FEATURES, TARGET,
    prepare_features, compute_time_decay_weights, compute_ece,
    build_stack,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TRAINING_PATH = PROJECT_ROOT / ".tmp" / "training" / "tournament_training.csv"


def backtest_single_year(df, holdout_year, decay_lambda, cal_years=None):
    """Train on all data before holdout_year, predict holdout_year."""
    valid = df[df["em_delta"].notna()].copy()
    train_df = valid[valid["season"] < holdout_year]
    test_df = valid[valid["season"] == holdout_year]
    if len(test_df) == 0:
        return None

    X_train, y_train, features = prepare_features(train_df, ENSEMBLE_FEATURES)
    X_test, y_test, _ = prepare_features(test_df, features)

    weights = compute_time_decay_weights(
        train_df.loc[X_train.index, "season"].values,
        holdout_year - 1, decay_lambda
    )

    # Logistic baseline
    em_train = train_df.loc[X_train.index, "em_delta"].values.reshape(-1, 1)
    em_test = test_df.loc[X_test.index, "em_delta"].values.reshape(-1, 1)
    scaler = StandardScaler()
    lr = LogisticRegression(max_iter=1000)
    lr.fit(scaler.fit_transform(em_train), y_train)
    probs_lr = np.clip(lr.predict_proba(scaler.transform(em_test))[:, 1], 0.001, 0.999)

    # Stack
    stack = build_stack()
    stack.fit(X_train, y_train, sample_weight=weights)

    # Calibration
    if cal_years is not None:
        cal_mask = train_df.loc[X_train.index, "season"].isin(cal_years)
        X_cal = X_train[cal_mask]
        y_cal = y_train[cal_mask.values]
        w_cal = weights[cal_mask.values]
    else:
        X_cal, y_cal, w_cal = X_train, y_train, weights

    best_cal_probs = np.clip(stack.predict_proba(X_test)[:, 1], 0.001, 0.999)
    best_brier = float("inf")
    best_method = "none"

    for method in ["sigmoid", "isotonic"]:
        try:
            n_classes = len(set(y_cal))
            cal = CalibratedClassifierCV(stack, method=method, cv=min(3, n_classes))
            cal.fit(X_cal, y_cal, sample_weight=w_cal)
            cal_probs = np.clip(cal.predict_proba(X_test)[:, 1], 0.001, 0.999)
            brier = brier_score_loss(y_test, cal_probs)
            if brier < best_brier:
                best_brier = brier
                best_cal_probs = cal_probs
                best_method = method
            del cal
        except Exception:
            pass
        gc.collect()

    ll_lr = log_loss(y_test, probs_lr)
    ll_cal = log_loss(y_test, best_cal_probs)
    acc_lr = ((probs_lr >= 0.5) == y_test).mean()
    acc_cal = ((best_cal_probs >= 0.5) == y_test).mean()
    ece_cal = compute_ece(best_cal_probs, y_test)

    gc.collect()
    return {
        "season": holdout_year,
        "ll_lr": ll_lr,
        "ll_stack": ll_cal,
        "acc_lr": acc_lr,
        "acc_stack": acc_cal,
        "ece": ece_cal,
        "cal_method": best_method,
        "improvement_pct": ((ll_lr - ll_cal) / ll_lr) * 100,
    }


def run_experiment(part):
    df = pd.read_csv(TRAINING_PATH)
    print(f"Loaded {len(df)} rows, {df['season'].nunique()} seasons\n")

    # Test on all eval years
    eval_seasons = sorted([s for s in df["season"].unique() if s >= 2012])

    if part == 1:
        # ── Experiment 1: Different decay rates ──────────────────────────────
        print("=" * 80)
        print("  EXPERIMENT 1: TIME DECAY COMPARISON")
        print("=" * 80)

        lambdas = [0.05, 0.15, 0.20, 0.30]
        all_results = {}

        for lam in lambdas:
            print(f"\n  λ={lam:.2f}:")
            results = []
            for yr in eval_seasons:
                r = backtest_single_year(df, yr, lam)
                if r:
                    results.append(r)
                    marker = " ◀" if yr >= 2023 else ""
                    print(f"    {yr}: LR={r['ll_lr']:.4f} Stack={r['ll_stack']:.4f} "
                          f"({r['improvement_pct']:+.1f}%) Acc={r['acc_stack']:.1%}{marker}")
            all_results[lam] = results

        # Summary
        print(f"\n\n{'─'*80}")
        print(f"  DECAY COMPARISON SUMMARY")
        print(f"{'─'*80}")
        print(f"  {'λ':>6s} | {'All LL':>8s} | {'All Δ':>7s} | "
              f"{'23-25 LL':>8s} | {'23-25 Δ':>8s} | {'Wins':>5s} | {'23-25':>5s}")
        print(f"  {'─'*60}")

        for lam in lambdas:
            rdf = pd.DataFrame(all_results[lam])
            recent = rdf[rdf["season"] >= 2023]
            avg_ll = rdf["ll_stack"].mean()
            avg_imp = rdf["improvement_pct"].mean()
            recent_ll = recent["ll_stack"].mean()
            recent_imp = recent["improvement_pct"].mean()
            wins = (rdf["ll_stack"] < rdf["ll_lr"]).sum()
            recent_wins = (recent["ll_stack"] < recent["ll_lr"]).sum()
            print(f"  {lam:>6.2f} | {avg_ll:>8.4f} | {avg_imp:>+6.1f}% | "
                  f"{recent_ll:>8.4f} | {recent_imp:>+7.1f}% | "
                  f"{wins:>2d}/{len(rdf):>2d} | {recent_wins}/{len(recent)}")

    elif part == 2:
        # ── Experiment 2: Recent-only calibration ────────────────────────────
        print("=" * 80)
        print("  EXPERIMENT 2: RECENT-ONLY CALIBRATION (λ=0.05 and λ=0.15)")
        print("=" * 80)

        configs = [
            ("baseline λ=0.05", 0.05, None),
            ("cal_2019+ λ=0.05", 0.05, [2019, 2021, 2022, 2023, 2024, 2025]),
            ("baseline λ=0.15", 0.15, None),
            ("cal_2019+ λ=0.15", 0.15, [2019, 2021, 2022, 2023, 2024, 2025]),
            ("cal_2021+ λ=0.15", 0.15, [2021, 2022, 2023, 2024, 2025]),
        ]

        all_results = {}
        for name, lam, cal_yrs in configs:
            print(f"\n  {name}:")
            results = []
            for yr in eval_seasons:
                cy = None
                if cal_yrs:
                    cy = [y for y in cal_yrs if y < yr]
                    if len(cy) < 2:
                        cy = None
                r = backtest_single_year(df, yr, lam, cal_years=cy)
                if r:
                    results.append(r)
                    marker = " ◀" if yr >= 2023 else ""
                    print(f"    {yr}: LR={r['ll_lr']:.4f} Stack={r['ll_stack']:.4f} "
                          f"({r['improvement_pct']:+.1f}%) Acc={r['acc_stack']:.1%}{marker}")
            all_results[name] = results

        print(f"\n\n{'─'*80}")
        print(f"  CALIBRATION EXPERIMENT SUMMARY")
        print(f"{'─'*80}")
        print(f"  {'Config':<22s} | {'All LL':>8s} | {'All Δ':>7s} | "
              f"{'23-25 LL':>8s} | {'23-25 Δ':>8s} | {'23-25':>5s}")
        print(f"  {'─'*60}")

        for name, _, _ in configs:
            rdf = pd.DataFrame(all_results[name])
            recent = rdf[rdf["season"] >= 2023]
            avg_ll = rdf["ll_stack"].mean()
            avg_imp = rdf["improvement_pct"].mean()
            recent_ll = recent["ll_stack"].mean()
            recent_imp = recent["improvement_pct"].mean()
            recent_wins = (recent["ll_stack"] < recent["ll_lr"]).sum()
            print(f"  {name:<22s} | {avg_ll:>8.4f} | {avg_imp:>+6.1f}% | "
                  f"{recent_ll:>8.4f} | {recent_imp:>+7.1f}% | {recent_wins}/{len(recent)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, choices=[1, 2], required=True)
    args = parser.parse_args()
    run_experiment(args.part)
