"""
Torvik Data Scraper
===================
Pulls team ratings, game data, and predictions from barttorvik.com
using direct file downloads and page scraping.

Note: The old api.cbbstat.com is defunct. This script uses:
  - Direct JSON/CSV downloads from barttorvik.com (no auth needed)
  - Page scraping with ?json=1 parameter for filtered data
  - For richer API access, register at https://cbbdata.aweatherman.com/

Usage:
    python tools/torvik_scraper.py --year 2026 --all
    python tools/torvik_scraper.py --year 2026 --ratings
    python tools/torvik_scraper.py --year 2026 --games
    python tools/torvik_scraper.py --year 2026 --range 2020 2026

Data is saved to .tmp/torvik/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

# Resolve project root relative to this script
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp" / "torvik"

FILE_BASE = "https://barttorvik.com"

# Polite delay between requests (seconds)
REQUEST_DELAY = 2.0
MAX_RETRIES = 3

# Headers to avoid being blocked
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) NCAAM-Model/1.0",
    "Accept": "application/json, text/csv, text/html, */*",
}


def ensure_dirs():
    TMP_DIR.mkdir(parents=True, exist_ok=True)


def is_bot_blocked(resp: requests.Response) -> bool:
    """Check if response is a bot-verification page instead of real data."""
    return "<html" in resp.text[:500].lower() and "verifying" in resp.text[:500].lower()


def fetch_url(url: str, as_json: bool = False) -> requests.Response | None:
    """Fetch a URL with retry logic and polite headers."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=30)
            if resp.status_code == 429:
                wait = 2 ** (attempt + 2)
                print(f"  Rate limited. Waiting {wait}s before retry...")
                time.sleep(wait)
                continue
            if resp.status_code == 404:
                print(f"  Not found: {url}")
                return None
            resp.raise_for_status()
            if is_bot_blocked(resp):
                print(f"  Bot-blocked: {url}")
                return None
            return resp
        except requests.exceptions.RequestException as e:
            if attempt < MAX_RETRIES - 1:
                wait = 2 ** (attempt + 1)
                print(f"  Request failed: {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"  ERROR: Failed after {MAX_RETRIES} attempts: {e}")
                return None
    return None


# ─── Data Pull Functions ───────────────────────────────────────────────────────


def pull_ratings(year: int) -> pd.DataFrame | None:
    """
    Pull team ratings from barttorvik.com.

    Primary source: {year}_team_results.csv — one row per D-I team with named
    columns (rank, team, conf, adjoe, adjde, barthag, adjt, SOS, WAB, etc.).

    Fallback: trank.php?json=1 (often bot-blocked).
    """
    print(f"Pulling Torvik ratings for {year}...")

    # Primary: direct CSV download — cleanest source with named columns
    df = None
    url = f"{FILE_BASE}/{year}_team_results.csv"
    resp = fetch_url(url)
    if resp:
        try:
            df = pd.read_csv(StringIO(resp.text))
        except Exception as e:
            print(f"  ERROR parsing team_results CSV: {e}")

    # Fallback: trank.php JSON endpoint (may be bot-blocked)
    if df is None:
        print("  team_results CSV unavailable, trying trank.php fallback...")
        url = f"{FILE_BASE}/trank.php?year={year}&json=1"
        resp = fetch_url(url)
        if resp:
            try:
                data = resp.json()
                df = pd.DataFrame(data)
            except (json.JSONDecodeError, ValueError):
                pass

    if df is None:
        print(f"  ERROR: All rating sources failed for {year}")
        return None

    outpath = TMP_DIR / f"ratings_{year}.csv"
    df.to_csv(outpath, index=False)
    print(f"  Saved {len(df)} teams → {outpath}")
    return df


def pull_team_results(year: int) -> pd.DataFrame | None:
    """Download bulk team results (schedule + results for all teams)."""
    print(f"Pulling Torvik team results for {year}...")

    # Try JSON first, then CSV
    for ext in ["json", "csv"]:
        url = f"{FILE_BASE}/{year}_team_results.{ext}"
        resp = fetch_url(url)
        if resp:
            try:
                if ext == "json":
                    data = resp.json()
                    df = pd.DataFrame(data)
                else:
                    df = pd.read_csv(StringIO(resp.text))

                outpath = TMP_DIR / f"team_results_{year}.csv"
                df.to_csv(outpath, index=False)
                print(f"  Saved {len(df)} rows → {outpath}")
                return df
            except Exception as e:
                print(f"  ERROR parsing {ext}: {e}")
                continue

    print(f"  ERROR: Could not fetch team results for {year}")
    return None


def pull_games(year: int) -> pd.DataFrame | None:
    """Pull game-by-game results for the season."""
    print(f"Pulling Torvik games for {year}...")

    # Try the game results endpoint
    url = f"{FILE_BASE}/gamestat.php?year={year}&csv=1"
    resp = fetch_url(url)
    if resp:
        try:
            df = pd.read_csv(StringIO(resp.text))
            outpath = TMP_DIR / f"games_{year}.csv"
            df.to_csv(outpath, index=False)
            print(f"  Saved {len(df)} games → {outpath}")
            return df
        except Exception as e:
            print(f"  ERROR parsing games: {e}")

    # Fallback: try JSON format
    url = f"{FILE_BASE}/gamestat.php?year={year}&json=1"
    resp = fetch_url(url)
    if resp:
        try:
            data = resp.json()
            df = pd.DataFrame(data)
            outpath = TMP_DIR / f"games_{year}.csv"
            df.to_csv(outpath, index=False)
            print(f"  Saved {len(df)} games → {outpath}")
            return df
        except Exception as e:
            print(f"  ERROR parsing games JSON: {e}")

    return None


def pull_player_stats(year: int) -> pd.DataFrame | None:
    """Pull advanced player stats for the season."""
    print(f"Pulling Torvik player stats for {year}...")

    url = f"{FILE_BASE}/playerstat.php?year={year}&csv=1"
    resp = fetch_url(url)
    if resp:
        try:
            df = pd.read_csv(StringIO(resp.text))
            outpath = TMP_DIR / f"player_stats_{year}.csv"
            df.to_csv(outpath, index=False)
            print(f"  Saved {len(df)} players → {outpath}")
            return df
        except Exception as e:
            print(f"  ERROR parsing player stats: {e}")

    # Fallback JSON
    url = f"{FILE_BASE}/playerstat.php?year={year}&json=1"
    resp = fetch_url(url)
    if resp:
        try:
            data = resp.json()
            df = pd.DataFrame(data)
            outpath = TMP_DIR / f"player_stats_{year}.csv"
            df.to_csv(outpath, index=False)
            print(f"  Saved {len(df)} players → {outpath}")
            return df
        except Exception as e:
            print(f"  ERROR: {e}")

    return None


def pull_tournament_projections() -> dict | None:
    """Pull current tournament seeding projections."""
    print("Pulling tournament projections...")
    resp = fetch_url(f"{FILE_BASE}/now_seeding.json")
    if resp:
        try:
            data = resp.json()
            outpath = TMP_DIR / "tournament_projections.json"
            with open(outpath, "w") as f:
                json.dump(data, f, indent=2)
            print(f"  Saved tournament projections → {outpath}")
            return data
        except Exception as e:
            print(f"  ERROR: {e}")
    return None


def pull_pbp_stats(year: int) -> pd.DataFrame | None:
    """Pull play-by-play team stats."""
    print(f"Pulling Torvik PBP stats for {year}...")

    url = f"{FILE_BASE}/{year}_pbp_teamstats.json"
    resp = fetch_url(url)
    if resp:
        try:
            data = resp.json()
            df = pd.DataFrame(data)
            outpath = TMP_DIR / f"pbp_stats_{year}.csv"
            df.to_csv(outpath, index=False)
            print(f"  Saved {len(df)} rows → {outpath}")
            return df
        except Exception as e:
            print(f"  ERROR: {e}")
    return None


# ─── Orchestration ─────────────────────────────────────────────────────────────


def pull_all(year: int):
    """Pull all available data for a given year."""
    results = {}
    ensure_dirs()

    results["ratings"] = pull_ratings(year)
    time.sleep(REQUEST_DELAY)

    results["team_results"] = pull_team_results(year)
    time.sleep(REQUEST_DELAY)

    results["games"] = pull_games(year)
    time.sleep(REQUEST_DELAY)

    results["player_stats"] = pull_player_stats(year)
    time.sleep(REQUEST_DELAY)

    results["pbp_stats"] = pull_pbp_stats(year)
    time.sleep(REQUEST_DELAY)

    results["tournament_projections"] = pull_tournament_projections()

    # Summary
    print("\n=== Pull Summary ===")
    for key, val in results.items():
        if val is None:
            print(f"  {key}: FAILED")
        elif isinstance(val, pd.DataFrame):
            print(f"  {key}: {len(val)} rows")
        else:
            print(f"  {key}: OK")

    return results


def pull_range(start_year: int, end_year: int):
    """Pull ratings and team results for a range of years."""
    ensure_dirs()
    for year in range(start_year, end_year + 1):
        print(f"\n{'='*60}")
        print(f"  YEAR {year}")
        print(f"{'='*60}")
        pull_ratings(year)
        time.sleep(REQUEST_DELAY)
        pull_team_results(year)
        time.sleep(REQUEST_DELAY)
        pull_games(year)
        time.sleep(REQUEST_DELAY)


# ─── CLI ───────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Pull data from Bart Torvik / T-Rank")
    parser.add_argument("--year", type=int, default=2026, help="Season year (default: 2026)")
    parser.add_argument("--all", action="store_true", help="Pull all data for the year")
    parser.add_argument("--ratings", action="store_true", help="Pull team ratings only")
    parser.add_argument("--games", action="store_true", help="Pull game results only")
    parser.add_argument("--team-results", action="store_true", help="Pull team results only")
    parser.add_argument("--players", action="store_true", help="Pull player stats only")
    parser.add_argument("--range", nargs=2, type=int, metavar=("START", "END"),
                        help="Pull ratings/games for a range of years")
    parser.add_argument("--tournament", action="store_true", help="Pull tournament projections")

    args = parser.parse_args()
    ensure_dirs()

    if args.range:
        pull_range(args.range[0], args.range[1])
    elif args.all:
        pull_all(args.year)
    elif args.ratings:
        pull_ratings(args.year)
    elif args.games:
        pull_games(args.year)
    elif args.team_results:
        pull_team_results(args.year)
    elif args.players:
        pull_player_stats(args.year)
    elif args.tournament:
        pull_tournament_projections()
    else:
        print("No action specified. Use --all, --ratings, --games, --players, --team-results, or --range")
        parser.print_help()


if __name__ == "__main__":
    main()
