"""
Matchup Predictor
==================
Loads the trained model and current-season ratings to predict win probabilities
for any tournament matchup. Used by survivor_optimizer.py and for manual lookups.

Usage:
    # Predict a single matchup
    python tools/predict_matchup.py "Duke" "Houston"

    # Predict all R1 matchups from bracket
    python tools/predict_matchup.py --bracket .tmp/survivor/bracket.json

    # Generate full probability matrix for all possible matchups
    python tools/predict_matchup.py --matrix --year 2026

    # Use sportsbook lines instead of model (fallback)
    python tools/predict_matchup.py --from-lines .tmp/survivor/sportsbook_lines.csv

Output:
    Prints win probability or saves to .tmp/predictions/
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp"
MODEL_DIR = TMP_DIR / "models"
PREDICTIONS_DIR = TMP_DIR / "predictions"
TORVIK_DIR = TMP_DIR / "torvik"
KENPOM_DIR = TMP_DIR / "kenpom"
KAGGLE_DIR = TMP_DIR / "kaggle"
EVANMIYA_DIR = TMP_DIR / "evanmiya"


def ensure_dirs():
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)


# ─── Model Loading ────────────────────────────────────────────────────────────


def load_model(model_name: str = "stack_calibrated") -> dict:
    """Load a trained model from .tmp/models/."""
    # Register ScaledLogisticRegression so pickle can deserialize it
    import importlib, sys
    sys.path.insert(0, str(PROJECT_ROOT))
    train_mod = importlib.import_module("tools.train_model")
    # Pickle looks up classes in __main__ when they were defined there during training
    import __main__
    if not hasattr(__main__, "ScaledLogisticRegression"):
        __main__.ScaledLogisticRegression = train_mod.ScaledLogisticRegression

    path = MODEL_DIR / f"{model_name}.pkl"
    if not path.exists():
        path = MODEL_DIR / "logistic_baseline.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"No trained model found. Run train_model.py first."
            )
        print(f"  Warning: Using logistic baseline (no stack model found)")

    with open(path, "rb") as f:
        result = pickle.load(f)
    print(f"  Loaded model from {path}")
    return result


# ─── Rating Loading ───────────────────────────────────────────────────────────


def load_current_ratings(year: int = 2026) -> dict:
    """
    Load Torvik + KenPom ratings for the current season.
    Returns a dict: team_name (lowercase) -> {feature_name: value}
    """
    ratings = {}

    # Torvik
    torvik_path = TORVIK_DIR / f"ratings_{year}.csv"
    if torvik_path.exists():
        tv = pd.read_csv(torvik_path)
        team_col = "team" if "team" in tv.columns else tv.columns[0]
        for _, row in tv.iterrows():
            name = str(row[team_col]).strip().lower()
            ratings[name] = {
                "tv_adjoe": row.get("adjoe"),
                "tv_adjde": row.get("adjde"),
                "tv_barthag": row.get("barthag"),
                "tv_adjt": row.get("adjt"),
                "tv_sos": row.get("sos"),
                "tv_wab": row.get("WAB"),
            }
    else:
        print(f"  Warning: No Torvik ratings for {year}")

    # KenPom efficiency
    kp_path = KENPOM_DIR / f"efficiency_{year}.csv"
    if kp_path.exists():
        kp = pd.read_csv(kp_path)
        team_col = "Team" if "Team" in kp.columns else kp.columns[0]
        oe_col = next((c for c in kp.columns if "Off" in c and "Adj" in c), None)
        de_col = next((c for c in kp.columns if "Def" in c and "Adj" in c), None)
        tempo_col = next((c for c in kp.columns if "Tempo" in c and "Adj" in c), None)

        for _, row in kp.iterrows():
            name = str(row[team_col]).strip().rstrip("0123456789 ").lower()
            if name not in ratings:
                ratings[name] = {}
            if oe_col:
                ratings[name]["kp_adjoe"] = row.get(oe_col)
            if de_col:
                ratings[name]["kp_adjde"] = row.get(de_col)
            if tempo_col:
                ratings[name]["kp_tempo"] = row.get(tempo_col)
    else:
        print(f"  Warning: No KenPom ratings for {year}")

    # KenPom height
    ht_path = KENPOM_DIR / f"height_{year}.csv"
    if ht_path.exists():
        ht = pd.read_csv(ht_path)
        team_col = "Team" if "Team" in ht.columns else ht.columns[0]
        for _, row in ht.iterrows():
            name = str(row[team_col]).strip().rstrip("0123456789 ").lower()
            if name not in ratings:
                ratings[name] = {}
            for col in ht.columns:
                cl = col.lower()
                if ("hgt" in cl or "height" in cl) and "rank" not in cl:
                    if "eff" in cl:
                        ratings[name]["kp_hgt_eff"] = row[col]
                    else:
                        ratings[name]["kp_avg_hgt"] = row[col]
                if "exp" in cl and "rank" not in cl:
                    ratings[name]["kp_experience"] = row[col]

    # Evan Miya BPR
    em_path = EVANMIYA_DIR / f"team_ratings_{year}.csv"
    if em_path.exists():
        em = pd.read_csv(em_path)
        team_col = "team" if "team" in em.columns else em.columns[0]
        em_loaded = 0
        for _, row in em.iterrows():
            name = str(row[team_col]).strip()
            # Remove emoji characters from Evan Miya team names
            import re
            name = re.sub(r'[^\x00-\x7F]+', '', name).strip()
            name_lower = name.lower()
            if name_lower not in ratings:
                ratings[name_lower] = {}
            if "obpr" in em.columns:
                ratings[name_lower]["em_obpr"] = row.get("obpr")
                ratings[name_lower]["em_dbpr"] = row.get("dbpr")
                ratings[name_lower]["em_bpr"] = row.get("bpr")
            if "opponent_adjust" in em.columns:
                ratings[name_lower]["em_opp_adjust"] = row.get("opponent_adjust")
            em_loaded += 1
        print(f"  Loaded Evan Miya BPR for {em_loaded} teams ({year})")
    else:
        print(f"  Warning: No Evan Miya data for {year}")

    print(f"  Loaded ratings for {len(ratings)} teams ({year})")
    return ratings


def fuzzy_match(name: str, ratings: dict) -> str | None:
    """Try to match a team name to the ratings dict."""
    name_lower = name.lower().strip()

    # Direct match
    if name_lower in ratings:
        return name_lower

    # Common transformations
    transforms = [
        name_lower.replace(".", ""),
        name_lower.replace("st.", "state"),
        name_lower.replace("state", "st."),
        name_lower.replace("'", ""),
        name_lower.replace("-", " "),
    ]
    for t in transforms:
        if t in ratings:
            return t

    # Substring match (last resort)
    for key in ratings:
        if name_lower in key or key in name_lower:
            return key

    return None


# ─── Feature Construction ────────────────────────────────────────────────────


def build_matchup_features(team_a: str, team_b: str,
                            ratings: dict,
                            team_seed: int = None, opp_seed: int = None,
                            round_num: int = 1,
                            feature_names: list = None) -> pd.DataFrame:
    """
    Construct the feature vector for a single matchup.
    Returns a 1-row DataFrame with the same columns as the training set.
    """
    a_key = fuzzy_match(team_a, ratings)
    b_key = fuzzy_match(team_b, ratings)

    a_rats = ratings.get(a_key, {}) if a_key else {}
    b_rats = ratings.get(b_key, {}) if b_key else {}

    if not a_rats:
        print(f"  Warning: No ratings found for '{team_a}'")
    if not b_rats:
        print(f"  Warning: No ratings found for '{team_b}'")

    # Compute ensemble metrics
    def ensemble_oe(r):
        parts = [r.get("tv_adjoe"), r.get("kp_adjoe")]
        parts = [p for p in parts if p is not None and not np.isnan(p)]
        return np.mean(parts) if parts else None

    def ensemble_de(r):
        parts = [r.get("tv_adjde"), r.get("kp_adjde")]
        parts = [p for p in parts if p is not None and not np.isnan(p)]
        return np.mean(parts) if parts else None

    a_oe, a_de = ensemble_oe(a_rats), ensemble_de(a_rats)
    b_oe, b_de = ensemble_oe(b_rats), ensemble_de(b_rats)
    a_em = (a_oe - a_de) if (a_oe is not None and a_de is not None) else None
    b_em = (b_oe - b_de) if (b_oe is not None and b_de is not None) else None

    row = {
        "em_delta": (a_em - b_em) if (a_em is not None and b_em is not None) else None,
        "team_ensemble_em": a_em,
        "opp_ensemble_em": b_em,
        "team_ensemble_oe": a_oe,
        "team_ensemble_de": a_de,
        "opp_ensemble_oe": b_oe,
        "opp_ensemble_de": b_de,
        "team_adjoe": a_rats.get("tv_adjoe"),
        "team_adjde": a_rats.get("tv_adjde"),
        "opp_adjoe": b_rats.get("tv_adjoe"),
        "opp_adjde": b_rats.get("tv_adjde"),
        "team_barthag": a_rats.get("tv_barthag"),
        "opp_barthag": b_rats.get("tv_barthag"),
        "team_adjt": a_rats.get("tv_adjt"),
        "opp_adjt": b_rats.get("tv_adjt"),
        "tempo_delta": (
            (a_rats.get("tv_adjt") or 0) - (b_rats.get("tv_adjt") or 0)
        ) if a_rats.get("tv_adjt") and b_rats.get("tv_adjt") else None,
        "team_sos": a_rats.get("tv_sos"),
        "opp_sos": b_rats.get("tv_sos"),
        "team_wab": a_rats.get("tv_wab"),
        "opp_wab": b_rats.get("tv_wab"),
        "team_seed": team_seed,
        "opp_seed": opp_seed,
        "seed_delta": (team_seed - opp_seed) if (team_seed and opp_seed) else None,
        "round": round_num,
        "team_kp_adjoe": a_rats.get("kp_adjoe"),
        "team_kp_adjde": a_rats.get("kp_adjde"),
        "opp_kp_adjoe": b_rats.get("kp_adjoe"),
        "opp_kp_adjde": b_rats.get("kp_adjde"),
        "team_kp_tempo": a_rats.get("kp_tempo"),
        "opp_kp_tempo": b_rats.get("kp_tempo"),
        "team_kp_avg_hgt": a_rats.get("kp_avg_hgt"),
        "opp_kp_avg_hgt": b_rats.get("kp_avg_hgt"),
        "team_kp_experience": a_rats.get("kp_experience"),
        "opp_kp_experience": b_rats.get("kp_experience"),
        # Evan Miya BPR
        "team_obpr": a_rats.get("em_obpr"),
        "team_dbpr": a_rats.get("em_dbpr"),
        "team_bpr": a_rats.get("em_bpr"),
        "team_opp_adjust": a_rats.get("em_opp_adjust"),
        "opp_obpr": b_rats.get("em_obpr"),
        "opp_dbpr": b_rats.get("em_dbpr"),
        "opp_bpr": b_rats.get("em_bpr"),
        "opp_opp_adjust": b_rats.get("em_opp_adjust"),
    }

    df = pd.DataFrame([row])

    # Align to model features
    if feature_names:
        for col in feature_names:
            if col not in df.columns:
                df[col] = np.nan
        df = df[feature_names]

    return df


# ─── Prediction ───────────────────────────────────────────────────────────────


def predict_matchup(team_a: str, team_b: str,
                     ratings: dict, model_dict: dict,
                     team_seed: int = None, opp_seed: int = None,
                     round_num: int = 1) -> float:
    """
    Predict P(team_a wins) for a matchup.
    Returns a float between 0 and 1.
    """
    features = model_dict.get("features", [])
    model = model_dict["model"]

    # Check if this is a logistic baseline (uses scaler)
    if "scaler" in model_dict:
        X = build_matchup_features(team_a, team_b, ratings,
                                    team_seed, opp_seed, round_num, features)
        X = X.fillna(X.median())
        X_scaled = model_dict["scaler"].transform(X)
        return float(model.predict_proba(X_scaled)[0][1])

    # Stack / calibrated model
    X = build_matchup_features(team_a, team_b, ratings,
                                team_seed, opp_seed, round_num, features)
    # Fill NaN with 0 (median imputation during training handles this)
    X = X.fillna(0)
    prob = float(model.predict_proba(X)[0][1])
    return np.clip(prob, 0.001, 0.999)


def predict_from_lines(home_line: int, away_line: int) -> tuple:
    """
    Convert sportsbook moneylines to devigged probabilities.
    Returns (home_prob, away_prob) summing to 1.0.
    """
    def implied(line):
        if line < 0:
            return (-line) / ((-line) + 100)
        else:
            return 100 / (line + 100)

    h_imp = implied(home_line)
    a_imp = implied(away_line)
    total = h_imp + a_imp
    return h_imp / total, a_imp / total


# ─── Full Bracket Prediction ─────────────────────────────────────────────────


def predict_bracket(bracket: dict, ratings: dict, model_dict: dict) -> pd.DataFrame:
    """
    Predict all matchups in a bracket.

    bracket format:
    {
        "round_1": [
            {"team_a": "Duke", "team_b": "Vermont", "seed_a": 1, "seed_b": 16},
            ...
        ]
    }

    Returns DataFrame with columns: round, team_a, team_b, seed_a, seed_b, prob_a, prob_b
    """
    rows = []
    for round_name, matchups in bracket.items():
        round_num = int(round_name.split("_")[-1]) if "_" in round_name else 1

        for m in matchups:
            prob_a = predict_matchup(
                m["team_a"], m["team_b"], ratings, model_dict,
                m.get("seed_a"), m.get("seed_b"), round_num
            )
            rows.append({
                "round": round_num,
                "team_a": m["team_a"],
                "team_b": m["team_b"],
                "seed_a": m.get("seed_a"),
                "seed_b": m.get("seed_b"),
                "prob_a": prob_a,
                "prob_b": 1 - prob_a,
            })

    return pd.DataFrame(rows)


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Predict tournament matchups")
    parser.add_argument("teams", nargs="*", help="Team A and Team B names")
    parser.add_argument("--bracket", type=str, help="Path to bracket JSON")
    parser.add_argument("--year", type=int, default=2026, help="Season year")
    parser.add_argument("--model", type=str, default="stack_calibrated",
                        help="Model name (default: stack_calibrated)")
    parser.add_argument("--seed-a", type=int, help="Team A seed")
    parser.add_argument("--seed-b", type=int, help="Team B seed")
    parser.add_argument("--round", type=int, default=1, help="Tournament round")
    parser.add_argument("--from-lines", nargs=2, type=int, metavar=("HOME", "AWAY"),
                        help="Use sportsbook lines instead of model")

    args = parser.parse_args()
    ensure_dirs()

    if args.from_lines:
        h_prob, a_prob = predict_from_lines(args.from_lines[0], args.from_lines[1])
        print(f"  Devigged: Home={h_prob:.1%}, Away={a_prob:.1%}")
        return

    # Load model and ratings
    model_dict = load_model(args.model)
    ratings = load_current_ratings(args.year)

    if args.bracket:
        with open(args.bracket) as f:
            bracket = json.load(f)
        results = predict_bracket(bracket, ratings, model_dict)
        outpath = PREDICTIONS_DIR / f"bracket_{args.year}.csv"
        results.to_csv(outpath, index=False)
        print(f"\n{results.to_string(index=False)}")
        print(f"\nSaved → {outpath}")
    elif len(args.teams) >= 2:
        team_a, team_b = args.teams[0], args.teams[1]
        prob = predict_matchup(team_a, team_b, ratings, model_dict,
                                args.seed_a, args.seed_b, args.round)
        print(f"\n  {team_a} vs {team_b} (Round {args.round}):")
        print(f"    P({team_a} wins) = {prob:.1%}")
        print(f"    P({team_b} wins) = {1-prob:.1%}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
