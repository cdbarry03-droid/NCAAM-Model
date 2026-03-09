"""
Tournament Training Set Builder
================================
Combines Kaggle historical tournament results with Torvik + KenPom team ratings
to create the training dataset for the win probability model.

Each row = one tournament game from team A's perspective, with:
- Team A & Team B efficiency metrics (from Torvik + KenPom)
- Seeds, seed delta
- Box score stats from the game
- Tournament round
- Result (1 = team A won, 0 = team A lost)

Usage:
    python tools/build_training_set.py
    python tools/build_training_set.py --years 2008 2025
    python tools/build_training_set.py --output .tmp/training/tournament_training.csv

Depends on:
    - .tmp/kaggle/MNCAATourneyDetailedResults.csv (Kaggle dataset)
    - .tmp/kaggle/MNCAATourneySeeds.csv
    - .tmp/kaggle/MTeams.csv
    - .tmp/torvik/ratings_YYYY.csv (from torvik_scraper.py)
    - .tmp/kenpom/efficiency_YYYY.csv (from kenpom_scraper.py, optional)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp"
KAGGLE_DIR = TMP_DIR / "kaggle"
TORVIK_DIR = TMP_DIR / "torvik"
KENPOM_DIR = TMP_DIR / "kenpom"
EVANMIYA_DIR = TMP_DIR / "evanmiya"
AP_DIR = TMP_DIR / "ap_polls"
TRAINING_DIR = TMP_DIR / "training"


def ensure_dirs():
    TRAINING_DIR.mkdir(parents=True, exist_ok=True)


# ─── Kaggle Data Loaders ──────────────────────────────────────────────────────


def load_kaggle_results() -> pd.DataFrame:
    """Load tournament game results from Kaggle."""
    path = KAGGLE_DIR / "MNCAATourneyDetailedResults.csv"
    if not path.exists():
        raise FileNotFoundError(f"Kaggle results not found at {path}. Download first.")
    df = pd.read_csv(path)
    print(f"Loaded {len(df)} tournament games ({df['Season'].min()}-{df['Season'].max()})")
    return df


def load_kaggle_seeds() -> pd.DataFrame:
    """Load tournament seeds from Kaggle."""
    path = KAGGLE_DIR / "MNCAATourneySeeds.csv"
    df = pd.read_csv(path)

    # Parse seed string: "W01" -> region="W", seed_num=1
    # "W16a" -> region="W", seed_num=16 (play-in)
    df["region"] = df["Seed"].str[0]
    df["seed_num"] = df["Seed"].str[1:3].astype(int)
    df["playin"] = df["Seed"].str.len() > 3

    print(f"Loaded seeds for {df['Season'].nunique()} seasons")
    return df


def load_kaggle_teams() -> pd.DataFrame:
    """Load team ID -> name mapping from Kaggle."""
    path = KAGGLE_DIR / "MTeams.csv"
    df = pd.read_csv(path)
    return df


def load_kaggle_slots() -> pd.DataFrame | None:
    """Load tournament bracket slots to determine round."""
    path = KAGGLE_DIR / "MNCAATourneySeedRoundSlots.csv"
    if path.exists():
        return pd.read_csv(path)
    return None


def infer_round(day_num: int, season: int) -> int:
    """
    Infer tournament round from DayNum.
    DayNum is relative to the season's start date.
    Tournament rounds follow a consistent pattern:
      Round of 64: DayNum ~134-135
      Round of 32: DayNum ~136-137
      Sweet 16:    DayNum ~138-139
      Elite 8:     DayNum ~140-141
      Final Four:  DayNum ~143
      Championship: DayNum ~145

    Returns round number 1-6.
    """
    # Group games by day gaps within each season
    # Simpler approach: map DayNum ranges to rounds
    if day_num <= 135:
        return 1  # Round of 64 (includes First Four at 134)
    elif day_num <= 137:
        return 2  # Round of 32
    elif day_num <= 139:
        return 3  # Sweet 16
    elif day_num <= 141:
        return 4  # Elite 8
    elif day_num <= 143:
        return 5  # Final Four
    else:
        return 6  # Championship


# ─── Rating Loaders ───────────────────────────────────────────────────────────


def load_torvik_ratings(year: int) -> pd.DataFrame | None:
    """Load Torvik ratings for a season, return with TeamID mapping."""
    path = TORVIK_DIR / f"ratings_{year}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)

    # Torvik CSVs have a known issue: the header includes a 'rank' column
    # but data rows don't have it (45 headers, 44 data fields), causing a
    # one-column offset. Detect: if 'team' column has conference abbreviations
    # instead of team names, everything is shifted left by one.
    known_confs = {"ACC", "B10", "B12", "BE", "SEC", "P12", "WCC", "MWC",
                   "Amer", "A10", "MVC", "CUSA", "MAC", "SB", "SC", "WAC",
                   "BSky", "BSth", "Horz", "Sum", "AE", "CAA", "OVC",
                   "Pat", "Ivy", "MAAC", "NEC", "SLC", "SWAC", "MEAC",
                   "ASun", "BW", "Ind", "P10", "AAC"}

    if "team" in df.columns and len(df) > 0:
        sample_team = str(df["team"].iloc[0]).strip()
        if sample_team in known_confs:
            # Fix: rename columns by shifting — drop 'rank' from header,
            # last column becomes the one that was merged
            old_cols = list(df.columns)
            new_cols = old_cols[1:] + ["_extra"]
            df.columns = new_cols

    # Handle the merged "Fun Rk, adjt" column — extract adjt
    if "adjt" not in df.columns:
        for col in df.columns:
            if "adjt" in str(col).lower():
                df["adjt"] = df[col]
                break

    return df


def load_kenpom_ratings(year: int) -> pd.DataFrame | None:
    """Load KenPom efficiency ratings for a season."""
    path = KENPOM_DIR / f"efficiency_{year}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    return df


def load_kenpom_fourfactors(year: int) -> pd.DataFrame | None:
    """Load KenPom four factors for a season."""
    path = KENPOM_DIR / f"fourfactors_{year}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_kenpom_height(year: int) -> pd.DataFrame | None:
    """Load KenPom height/experience for a season."""
    path = KENPOM_DIR / f"height_{year}.csv"
    if not path.exists():
        return None
    return pd.read_csv(path)


def load_evanmiya_ratings(year: int) -> pd.DataFrame | None:
    """
    Load Evan Miya BPR ratings for a season.
    Files are team_ratings_{year}.csv with columns:
      obpr, dbpr, bpr (core BPR ratings — available all years 2010+)
      opponent_adjust, pace_adjust (style adjustments)
      tempo (true tempo)
      roster_rank (2026+ only)
    """
    path = EVANMIYA_DIR / f"team_ratings_{year}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)

    # Clean team names: some years have tooltip formatting
    if "team" in df.columns:
        # Remove emoji suffixes like "Michigan 🔥"
        df["team"] = df["team"].astype(str).str.replace(r"\s*[^\w\s.,'\-()]+$", "", regex=True).str.strip()

    return df


def load_ap_polls(year: int) -> tuple:
    """
    Load AP poll data for a season.
    Returns (preseason_df, week6_df) where each has columns: team, rank
    Returns (None, None) if files don't exist.
    """
    pre_path = AP_DIR / f"ap_preseason_{year}.csv"
    wk6_path = AP_DIR / f"ap_week6_{year}.csv"

    preseason = pd.read_csv(pre_path) if pre_path.exists() else None
    week6 = pd.read_csv(wk6_path) if wk6_path.exists() else None

    return preseason, week6


# ─── Name Matching ─────────────────────────────────────────────────────────────


def build_kaggle_name_map() -> dict:
    """Build TeamID -> TeamName mapping from Kaggle."""
    teams = load_kaggle_teams()
    return dict(zip(teams["TeamID"], teams["TeamName"]))


def build_spelling_index() -> dict:
    """Build lowercase spelling -> TeamID from Kaggle spellings file."""
    path = KAGGLE_DIR / "MTeamSpellings.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path, encoding="latin-1")
    return dict(zip(df["TeamNameSpelling"].str.lower().str.strip(), df["TeamID"]))


def match_rating_to_teamid(rating_name: str, spelling_index: dict,
                           kaggle_name_map: dict) -> int | None:
    """Try to match a rating source team name to a Kaggle TeamID."""
    name_lower = rating_name.lower().strip()

    # Direct match in spellings
    if name_lower in spelling_index:
        return spelling_index[name_lower]

    # Try common transformations
    transforms = [
        name_lower.replace(".", ""),
        name_lower.replace("st.", "st"),
        name_lower.replace("saint ", "st. "),
        name_lower.replace("'", "'"),
        name_lower.replace("'", ""),
        name_lower.replace("-", " "),
    ]
    for t in transforms:
        if t in spelling_index:
            return spelling_index[t]

    # Reverse lookup in kaggle names
    for tid, tname in kaggle_name_map.items():
        if tname.lower() == name_lower:
            return tid

    return None


def build_ratings_lookup(year: int, spelling_index: dict,
                         kaggle_name_map: dict) -> dict:
    """
    Build a TeamID -> ratings dict for a given year.
    Combines Torvik + KenPom into a single lookup.
    """
    lookup = {}

    # Torvik ratings
    torvik = load_torvik_ratings(year)
    if torvik is not None:
        team_col = "team" if "team" in torvik.columns else torvik.columns[0]
        for _, row in torvik.iterrows():
            tid = match_rating_to_teamid(str(row[team_col]), spelling_index, kaggle_name_map)
            if tid is not None:
                lookup[tid] = {
                    "tv_adjoe": row.get("adjoe"),
                    "tv_adjde": row.get("adjde"),
                    "tv_barthag": row.get("barthag"),
                    "tv_adjt": row.get("adjt"),
                    "tv_sos": row.get("sos"),
                    "tv_wab": row.get("WAB"),
                }

    # KenPom ratings
    kenpom = load_kenpom_ratings(year)
    if kenpom is not None:
        team_col = "Team" if "Team" in kenpom.columns else kenpom.columns[0]
        oe_col = next((c for c in kenpom.columns if "Off" in c and "Adj" in c), None)
        de_col = next((c for c in kenpom.columns if "Def" in c and "Adj" in c), None)
        tempo_col = next((c for c in kenpom.columns if "Tempo" in c and "Adj" in c), None)

        for _, row in kenpom.iterrows():
            name = str(row[team_col]).strip()
            # KenPom sometimes has seed number in team name like "Duke 1"
            # Strip trailing digits
            clean_name = name.rstrip("0123456789 ")
            tid = match_rating_to_teamid(clean_name, spelling_index, kaggle_name_map)
            if tid is not None:
                if tid not in lookup:
                    lookup[tid] = {}
                if oe_col:
                    lookup[tid]["kp_adjoe"] = row.get(oe_col)
                if de_col:
                    lookup[tid]["kp_adjde"] = row.get(de_col)
                if tempo_col:
                    lookup[tid]["kp_tempo"] = row.get(tempo_col)

    # KenPom height/experience
    height = load_kenpom_height(year)
    if height is not None:
        team_col = "Team" if "Team" in height.columns else height.columns[0]
        for _, row in height.iterrows():
            name = str(row[team_col]).strip().rstrip("0123456789 ")
            tid = match_rating_to_teamid(name, spelling_index, kaggle_name_map)
            if tid is not None:
                if tid not in lookup:
                    lookup[tid] = {}
                # Look for height and experience columns
                for col in height.columns:
                    col_lower = col.lower()
                    if "hgt" in col_lower or "height" in col_lower:
                        if "eff" in col_lower:
                            lookup[tid]["kp_hgt_eff"] = row[col]
                        elif "rank" not in col_lower:
                            lookup[tid]["kp_avg_hgt"] = row[col]
                    if "exp" in col_lower and "rank" not in col_lower:
                        lookup[tid]["kp_experience"] = row[col]

    # Evan Miya BPR ratings
    evanmiya = load_evanmiya_ratings(year)
    if evanmiya is not None:
        team_col = "team" if "team" in evanmiya.columns else evanmiya.columns[1]
        for _, row in evanmiya.iterrows():
            name = str(row[team_col]).strip()
            tid = match_rating_to_teamid(name, spelling_index, kaggle_name_map)
            if tid is not None:
                if tid not in lookup:
                    lookup[tid] = {}
                lookup[tid]["em_obpr"] = row.get("obpr")
                lookup[tid]["em_dbpr"] = row.get("dbpr")
                lookup[tid]["em_bpr"] = row.get("bpr")
                lookup[tid]["em_opp_adjust"] = row.get("opponent_adjust")
                lookup[tid]["em_pace_adjust"] = row.get("pace_adjust")
                lookup[tid]["em_tempo"] = row.get("tempo")
                # roster_rank only in 2026+
                if "roster_rank" in evanmiya.columns:
                    lookup[tid]["em_roster_rank"] = row.get("roster_rank")

    # AP Poll data (preseason rank + week 6 top-12 flag)
    preseason_ap, week6_ap = load_ap_polls(year)

    if preseason_ap is not None:
        for _, row in preseason_ap.iterrows():
            name = str(row["team"]).strip()
            tid = match_rating_to_teamid(name, spelling_index, kaggle_name_map)
            if tid is not None:
                if tid not in lookup:
                    lookup[tid] = {}
                lookup[tid]["ap_preseason_rank"] = int(row["rank"])

    if week6_ap is not None:
        for _, row in week6_ap.iterrows():
            name = str(row["team"]).strip()
            tid = match_rating_to_teamid(name, spelling_index, kaggle_name_map)
            if tid is not None:
                if tid not in lookup:
                    lookup[tid] = {}
                rank = int(row["rank"])
                lookup[tid]["ap_week6_top12"] = 1 if rank <= 12 else 0

    return lookup


# ─── Training Set Construction ─────────────────────────────────────────────────


def build_training_set(start_year: int = 2003, end_year: int = 2025) -> pd.DataFrame:
    """
    Build the tournament training set.

    For each tournament game, creates two rows (one from each team's perspective)
    with team ratings, seeds, and the game result.
    """
    print(f"\nBuilding training set for {start_year}-{end_year}...")
    ensure_dirs()

    # Load Kaggle data
    results = load_kaggle_results()
    seeds = load_kaggle_seeds()
    kaggle_name_map = build_kaggle_name_map()
    spelling_index = build_spelling_index()
    print(f"Spelling index: {len(spelling_index)} entries")

    # Filter to requested year range
    results = results[(results["Season"] >= start_year) & (results["Season"] <= end_year)]
    print(f"Filtered to {len(results)} games in {start_year}-{end_year}")

    # Build seed lookup: (Season, TeamID) -> seed_num
    seed_lookup = {}
    for _, row in seeds.iterrows():
        seed_lookup[(row["Season"], row["TeamID"])] = row["seed_num"]

    rows = []
    years_with_ratings = 0
    years_without = 0

    for year in range(start_year, end_year + 1):
        year_games = results[results["Season"] == year]
        if len(year_games) == 0:
            continue

        # Load ratings for this year
        ratings = build_ratings_lookup(year, spelling_index, kaggle_name_map)
        if ratings:
            years_with_ratings += 1
        else:
            years_without += 1

        for _, game in year_games.iterrows():
            w_id = game["WTeamID"]
            l_id = game["LTeamID"]
            w_seed = seed_lookup.get((year, w_id))
            l_seed = seed_lookup.get((year, l_id))
            round_num = infer_round(game["DayNum"], year)

            w_ratings = ratings.get(w_id, {})
            l_ratings = ratings.get(l_id, {})

            # Compute ensemble efficiency margins
            w_em_parts = [v for k, v in w_ratings.items()
                         if k in ("tv_adjoe", "kp_adjoe") and v is not None and not pd.isna(v)]
            w_de_parts = [v for k, v in w_ratings.items()
                         if k in ("tv_adjde", "kp_adjde") and v is not None and not pd.isna(v)]
            l_em_parts = [v for k, v in l_ratings.items()
                         if k in ("tv_adjoe", "kp_adjoe") and v is not None and not pd.isna(v)]
            l_de_parts = [v for k, v in l_ratings.items()
                         if k in ("tv_adjde", "kp_adjde") and v is not None and not pd.isna(v)]

            w_oe = np.mean(w_em_parts) if w_em_parts else None
            w_de = np.mean(w_de_parts) if w_de_parts else None
            l_oe = np.mean(l_em_parts) if l_em_parts else None
            l_de = np.mean(l_de_parts) if l_de_parts else None

            w_em = (w_oe - w_de) if (w_oe is not None and w_de is not None) else None
            l_em = (l_oe - l_de) if (l_oe is not None and l_de is not None) else None

            base_row = {
                "season": year,
                "round": round_num,
                "day_num": game["DayNum"],
                "num_ot": game["NumOT"],
            }

            # Row from winner's perspective (result = 1)
            row_w = {
                **base_row,
                "team_id": w_id,
                "opp_id": l_id,
                "team_name": kaggle_name_map.get(w_id, str(w_id)),
                "opp_name": kaggle_name_map.get(l_id, str(l_id)),
                "team_seed": w_seed,
                "opp_seed": l_seed,
                "seed_delta": (w_seed - l_seed) if (w_seed and l_seed) else None,
                "team_score": game["WScore"],
                "opp_score": game["LScore"],
                "margin": game["WScore"] - game["LScore"],
                # Team ratings
                "team_adjoe": w_ratings.get("tv_adjoe"),
                "team_adjde": w_ratings.get("tv_adjde"),
                "team_barthag": w_ratings.get("tv_barthag"),
                "team_adjt": w_ratings.get("tv_adjt"),
                "team_sos": w_ratings.get("tv_sos"),
                "team_wab": w_ratings.get("tv_wab"),
                "team_kp_adjoe": w_ratings.get("kp_adjoe"),
                "team_kp_adjde": w_ratings.get("kp_adjde"),
                "team_kp_tempo": w_ratings.get("kp_tempo"),
                "team_kp_avg_hgt": w_ratings.get("kp_avg_hgt"),
                "team_kp_experience": w_ratings.get("kp_experience"),
                "team_ensemble_oe": w_oe,
                "team_ensemble_de": w_de,
                "team_ensemble_em": w_em,
                # Evan Miya BPR
                "team_obpr": w_ratings.get("em_obpr"),
                "team_dbpr": w_ratings.get("em_dbpr"),
                "team_bpr": w_ratings.get("em_bpr"),
                "team_opp_adjust": w_ratings.get("em_opp_adjust"),
                # Opponent ratings
                "opp_adjoe": l_ratings.get("tv_adjoe"),
                "opp_adjde": l_ratings.get("tv_adjde"),
                "opp_barthag": l_ratings.get("tv_barthag"),
                "opp_adjt": l_ratings.get("tv_adjt"),
                "opp_sos": l_ratings.get("tv_sos"),
                "opp_wab": l_ratings.get("tv_wab"),
                "opp_kp_adjoe": l_ratings.get("kp_adjoe"),
                "opp_kp_adjde": l_ratings.get("kp_adjde"),
                "opp_kp_tempo": l_ratings.get("kp_tempo"),
                "opp_kp_avg_hgt": l_ratings.get("kp_avg_hgt"),
                "opp_kp_experience": l_ratings.get("kp_experience"),
                "opp_ensemble_oe": l_oe,
                "opp_ensemble_de": l_de,
                "opp_ensemble_em": l_em,
                # Opponent Evan Miya BPR
                "opp_obpr": l_ratings.get("em_obpr"),
                "opp_dbpr": l_ratings.get("em_dbpr"),
                "opp_bpr": l_ratings.get("em_bpr"),
                "opp_opp_adjust": l_ratings.get("em_opp_adjust"),
                # AP Poll features
                "team_ap_preseason": w_ratings.get("ap_preseason_rank"),
                "team_ap_week6_top12": w_ratings.get("ap_week6_top12", 0),
                "opp_ap_preseason": l_ratings.get("ap_preseason_rank"),
                "opp_ap_week6_top12": l_ratings.get("ap_week6_top12", 0),
                # Deltas (team - opp)
                "em_delta": (w_em - l_em) if (w_em is not None and l_em is not None) else None,
                "tempo_delta": (
                    (w_ratings.get("tv_adjt") or 0) - (l_ratings.get("tv_adjt") or 0)
                ) if w_ratings.get("tv_adjt") and l_ratings.get("tv_adjt") else None,
                # Box score from this game
                "team_fgm": game["WFGM"],
                "team_fga": game["WFGA"],
                "team_3pm": game["WFGM3"],
                "team_3pa": game["WFGA3"],
                "team_ftm": game["WFTM"],
                "team_fta": game["WFTA"],
                "team_or": game["WOR"],
                "team_dr": game["WDR"],
                "team_ast": game["WAst"],
                "team_to": game["WTO"],
                "team_stl": game["WStl"],
                "team_blk": game["WBlk"],
                "opp_fgm": game["LFGM"],
                "opp_fga": game["LFGA"],
                "opp_3pm": game["LFGM3"],
                "opp_3pa": game["LFGA3"],
                "opp_ftm": game["LFTM"],
                "opp_fta": game["LFTA"],
                "opp_or": game["LOR"],
                "opp_dr": game["LDR"],
                "opp_ast": game["LAst"],
                "opp_to": game["LTO"],
                "opp_stl": game["LStl"],
                "opp_blk": game["LBlk"],
                # Result
                "result": 1,
            }
            rows.append(row_w)

            # Row from loser's perspective (result = 0) — swap everything
            row_l = {
                **base_row,
                "team_id": l_id,
                "opp_id": w_id,
                "team_name": kaggle_name_map.get(l_id, str(l_id)),
                "opp_name": kaggle_name_map.get(w_id, str(w_id)),
                "team_seed": l_seed,
                "opp_seed": w_seed,
                "seed_delta": (l_seed - w_seed) if (w_seed and l_seed) else None,
                "team_score": game["LScore"],
                "opp_score": game["WScore"],
                "margin": game["LScore"] - game["WScore"],
                # Ratings swapped
                "team_adjoe": l_ratings.get("tv_adjoe"),
                "team_adjde": l_ratings.get("tv_adjde"),
                "team_barthag": l_ratings.get("tv_barthag"),
                "team_adjt": l_ratings.get("tv_adjt"),
                "team_sos": l_ratings.get("tv_sos"),
                "team_wab": l_ratings.get("tv_wab"),
                "team_kp_adjoe": l_ratings.get("kp_adjoe"),
                "team_kp_adjde": l_ratings.get("kp_adjde"),
                "team_kp_tempo": l_ratings.get("kp_tempo"),
                "team_kp_avg_hgt": l_ratings.get("kp_avg_hgt"),
                "team_kp_experience": l_ratings.get("kp_experience"),
                "team_ensemble_oe": l_oe,
                "team_ensemble_de": l_de,
                "team_ensemble_em": l_em,
                # Evan Miya BPR
                "team_obpr": l_ratings.get("em_obpr"),
                "team_dbpr": l_ratings.get("em_dbpr"),
                "team_bpr": l_ratings.get("em_bpr"),
                "team_opp_adjust": l_ratings.get("em_opp_adjust"),
                "opp_adjoe": w_ratings.get("tv_adjoe"),
                "opp_adjde": w_ratings.get("tv_adjde"),
                "opp_barthag": w_ratings.get("tv_barthag"),
                "opp_adjt": w_ratings.get("tv_adjt"),
                "opp_sos": w_ratings.get("tv_sos"),
                "opp_wab": w_ratings.get("tv_wab"),
                "opp_kp_adjoe": w_ratings.get("kp_adjoe"),
                "opp_kp_adjde": w_ratings.get("kp_adjde"),
                "opp_kp_tempo": w_ratings.get("kp_tempo"),
                "opp_kp_avg_hgt": w_ratings.get("kp_avg_hgt"),
                "opp_kp_experience": w_ratings.get("kp_experience"),
                "opp_ensemble_oe": w_oe,
                "opp_ensemble_de": w_de,
                "opp_ensemble_em": w_em,
                # Opponent Evan Miya BPR
                "opp_obpr": w_ratings.get("em_obpr"),
                "opp_dbpr": w_ratings.get("em_dbpr"),
                "opp_bpr": w_ratings.get("em_bpr"),
                "opp_opp_adjust": w_ratings.get("em_opp_adjust"),
                # AP Poll features
                "team_ap_preseason": l_ratings.get("ap_preseason_rank"),
                "team_ap_week6_top12": l_ratings.get("ap_week6_top12", 0),
                "opp_ap_preseason": w_ratings.get("ap_preseason_rank"),
                "opp_ap_week6_top12": w_ratings.get("ap_week6_top12", 0),
                "em_delta": (l_em - w_em) if (w_em is not None and l_em is not None) else None,
                "tempo_delta": (
                    (l_ratings.get("tv_adjt") or 0) - (w_ratings.get("tv_adjt") or 0)
                ) if l_ratings.get("tv_adjt") and w_ratings.get("tv_adjt") else None,
                # Box score swapped
                "team_fgm": game["LFGM"],
                "team_fga": game["LFGA"],
                "team_3pm": game["LFGM3"],
                "team_3pa": game["LFGA3"],
                "team_ftm": game["LFTM"],
                "team_fta": game["LFTA"],
                "team_or": game["LOR"],
                "team_dr": game["LDR"],
                "team_ast": game["LAst"],
                "team_to": game["LTO"],
                "team_stl": game["LStl"],
                "team_blk": game["LBlk"],
                "opp_fgm": game["WFGM"],
                "opp_fga": game["WFGA"],
                "opp_3pm": game["WFGM3"],
                "opp_3pa": game["WFGA3"],
                "opp_ftm": game["WFTM"],
                "opp_fta": game["WFTA"],
                "opp_or": game["WOR"],
                "opp_dr": game["WDR"],
                "opp_ast": game["WAst"],
                "opp_to": game["WTO"],
                "opp_stl": game["WStl"],
                "opp_blk": game["WBlk"],
                "result": 0,
            }
            rows.append(row_l)

    df = pd.DataFrame(rows)

    # Add derived features
    df["team_fg_pct"] = df["team_fgm"] / df["team_fga"]
    df["team_3p_pct"] = df["team_3pm"] / df["team_3pa"]
    df["team_ft_pct"] = df["team_ftm"] / df["team_fta"]
    df["opp_fg_pct"] = df["opp_fgm"] / df["opp_fga"]
    df["opp_3p_pct"] = df["opp_3pm"] / df["opp_3pa"]
    df["opp_ft_pct"] = df["opp_ftm"] / df["opp_fta"]

    # Summary
    print(f"\n=== Training Set Summary ===")
    print(f"Total rows: {len(df)} ({len(df)//2} games × 2 perspectives)")
    print(f"Seasons: {df['season'].nunique()} ({df['season'].min()}-{df['season'].max()})")
    print(f"Years with Torvik/KenPom ratings: {years_with_ratings}")
    print(f"Years without ratings: {years_without}")

    # Rating coverage
    has_em = df["em_delta"].notna().sum()
    print(f"Rows with efficiency margin delta: {has_em}/{len(df)} ({100*has_em/len(df):.1f}%)")

    has_kp = df["team_kp_adjoe"].notna().sum()
    print(f"Rows with KenPom data: {has_kp}/{len(df)} ({100*has_kp/len(df):.1f}%)")

    return df


# ─── CLI ───────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Build tournament training set")
    parser.add_argument("--years", nargs=2, type=int, metavar=("START", "END"),
                        default=[2003, 2025], help="Year range (default: 2003 2025)")
    parser.add_argument("--output", type=str,
                        default=str(TRAINING_DIR / "tournament_training.csv"),
                        help="Output CSV path")

    args = parser.parse_args()
    ensure_dirs()

    df = build_training_set(args.years[0], args.years[1])

    outpath = Path(args.output)
    outpath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(outpath, index=False)
    print(f"\nSaved training set → {outpath}")


if __name__ == "__main__":
    main()
