"""
Dataset Builder
================
Combines data from all sources (Torvik, KenPom, Sports-Reference) into a
unified dataset for modeling. Handles team name normalization, joining,
and feature engineering.

Usage:
    python tools/build_dataset.py --year 2026
    python tools/build_dataset.py --year 2026 --skip-kenpom
    python tools/build_dataset.py --range 2020 2026

Output: .tmp/unified_dataset_YYYY.csv

Depends on:
    - tools/torvik_scraper.py (must be run first)
    - tools/kenpom_scraper.py (optional, must be run first if used)
    - tools/sportsref_scraper.py (optional, must be run first if used)
    - tools/team_mapper.py (team name normalization)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp"

# Import our team mapper
sys.path.insert(0, str(SCRIPT_DIR))
from team_mapper import normalize_team, load_map, map_dataframe


def load_torvik_ratings(year: int) -> pd.DataFrame | None:
    """Load Torvik ratings from .tmp/torvik/."""
    path = TMP_DIR / "torvik" / f"ratings_{year}.csv"
    if not path.exists():
        print(f"  WARNING: Torvik ratings not found at {path}")
        return None
    df = pd.read_csv(path)
    print(f"  Torvik ratings: {len(df)} teams loaded")
    return df


def load_torvik_games(year: int) -> pd.DataFrame | None:
    """Load Torvik game results from .tmp/torvik/."""
    path = TMP_DIR / "torvik" / f"games_{year}.csv"
    if not path.exists():
        print(f"  WARNING: Torvik games not found at {path}")
        return None
    df = pd.read_csv(path)
    print(f"  Torvik games: {len(df)} rows loaded")
    return df


def load_torvik_factors(year: int) -> pd.DataFrame | None:
    """Load Torvik four factors from .tmp/torvik/."""
    path = TMP_DIR / "torvik" / f"four_factors_{year}.csv"
    if not path.exists():
        print(f"  WARNING: Torvik four factors not found at {path}")
        return None
    df = pd.read_csv(path)
    print(f"  Torvik four factors: {len(df)} rows loaded")
    return df


def load_kenpom_ratings(year: int) -> pd.DataFrame | None:
    """Load KenPom efficiency ratings from .tmp/kenpom/."""
    path = TMP_DIR / "kenpom" / f"efficiency_{year}.csv"
    if not path.exists():
        print(f"  WARNING: KenPom ratings not found at {path}")
        return None
    df = pd.read_csv(path)
    print(f"  KenPom ratings: {len(df)} teams loaded")
    return df


def load_kenpom_fourfactors(year: int) -> pd.DataFrame | None:
    """Load KenPom four factors from .tmp/kenpom/."""
    path = TMP_DIR / "kenpom" / f"fourfactors_{year}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    print(f"  KenPom four factors: {len(df)} teams loaded")
    return df


def load_sportsref_stats(year: int) -> pd.DataFrame | None:
    """Load Sports-Reference team stats from .tmp/sportsref/."""
    path = TMP_DIR / "sportsref" / f"team_stats_{year}.csv"
    if not path.exists():
        print(f"  WARNING: Sports-Reference stats not found at {path}")
        return None
    df = pd.read_csv(path)
    print(f"  Sports-Reference stats: {len(df)} teams loaded")
    return df


# ─── Feature Engineering ──────────────────────────────────────────────────────


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add computed features to the unified dataset."""
    df = df.copy()

    # Efficiency margin (if we have both offensive and defensive)
    if "adj_o" in df.columns and "adj_d" in df.columns:
        df["torvik_em"] = df["adj_o"] - df["adj_d"]

    if "kp_adj_o" in df.columns and "kp_adj_d" in df.columns:
        df["kenpom_em"] = df["kp_adj_o"] - df["kp_adj_d"]

    # Cross-source efficiency delta (how much do the sources disagree?)
    if "torvik_em" in df.columns and "kenpom_em" in df.columns:
        df["em_delta_tv_kp"] = df["torvik_em"] - df["kenpom_em"]

    # Ensemble efficiency (average of available sources)
    em_cols = [c for c in ["torvik_em", "kenpom_em"] if c in df.columns]
    if em_cols:
        df["ensemble_em"] = df[em_cols].mean(axis=1)

    return df


# ─── Main Builder ──────────────────────────────────────────────────────────────


def build_team_dataset(year: int, skip_kenpom: bool = False,
                       skip_sportsref: bool = False) -> pd.DataFrame | None:
    """
    Build unified team-level dataset for a single season.

    Joins Torvik (primary) with KenPom and Sports-Reference on canonical team name.
    """
    print(f"\n{'='*60}")
    print(f"Building unified dataset for {year}")
    print(f"{'='*60}")

    mapping = load_map()

    # 1. Load Torvik as the base (always required)
    torvik = load_torvik_ratings(year)
    if torvik is None:
        print("ERROR: Torvik ratings required. Run torvik_scraper.py first.")
        return None

    # Detect team column name (varies by API response)
    team_col = None
    for candidate in ["team", "Team", "team_name", "school"]:
        if candidate in torvik.columns:
            team_col = candidate
            break

    if team_col is None:
        print(f"  WARNING: Could not find team column. Columns: {list(torvik.columns)}")
        print("  Using first column as team identifier")
        team_col = torvik.columns[0]

    # Normalize Torvik team names
    torvik = map_dataframe(torvik, team_col, source="torvik", new_col="team_canonical", mapping=mapping)

    # Prefix Torvik columns to avoid collisions
    torvik_cols = {c: f"tv_{c}" for c in torvik.columns if c not in [team_col, "team_canonical"]}
    unified = torvik.rename(columns=torvik_cols)

    # 2. Join KenPom if available
    if not skip_kenpom:
        kenpom = load_kenpom_ratings(year)
        if kenpom is not None:
            kp_team_col = None
            for candidate in ["Team", "team", "School"]:
                if candidate in kenpom.columns:
                    kp_team_col = candidate
                    break

            if kp_team_col:
                kenpom = map_dataframe(kenpom, kp_team_col, source="kenpom",
                                      new_col="team_canonical", mapping=mapping)
                kp_cols = {c: f"kp_{c}" for c in kenpom.columns
                          if c not in [kp_team_col, "team_canonical"]}
                kenpom = kenpom.rename(columns=kp_cols)

                unified = unified.merge(
                    kenpom.drop(columns=[kp_team_col], errors="ignore"),
                    on="team_canonical",
                    how="left",
                    suffixes=("", "_kp")
                )
                matched = unified["kp_" + list(kp_cols.values())[0].replace("kp_", "")].notna().sum() \
                    if kp_cols else 0
                print(f"  KenPom joined: {matched} teams matched")

    # 3. Join Sports-Reference if available
    if not skip_sportsref:
        sportsref = load_sportsref_stats(year)
        if sportsref is not None:
            sr_team_col = None
            for candidate in ["team_name", "team_abbrev", "Team", "team"]:
                if candidate in sportsref.columns:
                    sr_team_col = candidate
                    break

            if sr_team_col:
                sportsref = map_dataframe(sportsref, sr_team_col, source="sportsref",
                                         new_col="team_canonical", mapping=mapping)
                sr_cols = {c: f"sr_{c}" for c in sportsref.columns
                          if c not in [sr_team_col, "team_canonical"]}
                sportsref = sportsref.rename(columns=sr_cols)

                unified = unified.merge(
                    sportsref.drop(columns=[sr_team_col], errors="ignore"),
                    on="team_canonical",
                    how="left",
                    suffixes=("", "_sr")
                )

    # 4. Add derived features
    unified = add_derived_features(unified)

    # 5. Add metadata
    unified["season"] = year

    # 6. Save
    outpath = TMP_DIR / f"unified_dataset_{year}.csv"
    unified.to_csv(outpath, index=False)
    print(f"\nSaved unified dataset: {len(unified)} teams, {len(unified.columns)} columns → {outpath}")

    # Column summary
    print(f"\nColumns by source:")
    tv_cols = [c for c in unified.columns if c.startswith("tv_")]
    kp_cols = [c for c in unified.columns if c.startswith("kp_")]
    sr_cols = [c for c in unified.columns if c.startswith("sr_")]
    other_cols = [c for c in unified.columns if not any(c.startswith(p) for p in ["tv_", "kp_", "sr_"])]
    print(f"  Torvik: {len(tv_cols)} cols")
    print(f"  KenPom: {len(kp_cols)} cols")
    print(f"  SportsRef: {len(sr_cols)} cols")
    print(f"  Derived/Meta: {len(other_cols)} cols")

    return unified


def build_range(start_year: int, end_year: int, skip_kenpom: bool = False,
                skip_sportsref: bool = False) -> pd.DataFrame | None:
    """Build unified dataset across multiple years and stack them."""
    all_years = []
    for year in range(start_year, end_year + 1):
        df = build_team_dataset(year, skip_kenpom=skip_kenpom, skip_sportsref=skip_sportsref)
        if df is not None:
            all_years.append(df)

    if not all_years:
        print("ERROR: No data built for any year")
        return None

    combined = pd.concat(all_years, ignore_index=True)
    outpath = TMP_DIR / f"unified_dataset_{start_year}_{end_year}.csv"
    combined.to_csv(outpath, index=False)
    print(f"\nCombined dataset: {len(combined)} rows across {len(all_years)} seasons → {outpath}")
    return combined


# ─── CLI ───────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Build unified NCAAM dataset")
    parser.add_argument("--year", type=int, default=2026, help="Season year")
    parser.add_argument("--range", nargs=2, type=int, metavar=("START", "END"),
                        help="Build for a range of years")
    parser.add_argument("--skip-kenpom", action="store_true", help="Skip KenPom data")
    parser.add_argument("--skip-sportsref", action="store_true", help="Skip Sports-Reference data")

    args = parser.parse_args()

    if args.range:
        build_range(args.range[0], args.range[1],
                    skip_kenpom=args.skip_kenpom, skip_sportsref=args.skip_sportsref)
    else:
        build_team_dataset(args.year, skip_kenpom=args.skip_kenpom, skip_sportsref=args.skip_sportsref)


if __name__ == "__main__":
    main()
