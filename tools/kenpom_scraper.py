"""
KenPom Data Scraper
====================
Pulls team ratings and efficiency data from kenpom.com using the kenpompy package.
Requires a KenPom web subscription ($25/yr).

Setup:
    1. pip install kenpompy
    2. Add to .env:
       KENPOM_EMAIL=your_email@example.com
       KENPOM_PASSWORD=your_password

Usage:
    python tools/kenpom_scraper.py --year 2026 --all
    python tools/kenpom_scraper.py --year 2026 --ratings
    python tools/kenpom_scraper.py --year 2026 --fourfactors
    python tools/kenpom_scraper.py --range 2020 2026

Data is saved to .tmp/kenpom/
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp" / "kenpom"

# Try loading .env manually (avoid dependency on python-dotenv)
ENV_PATH = PROJECT_ROOT / ".env"


def load_env():
    """Load environment variables from .env file."""
    if ENV_PATH.exists():
        with open(ENV_PATH) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def get_browser():
    """Authenticate with KenPom and return a browser session."""
    try:
        from kenpompy.utils import login
    except ImportError:
        print("ERROR: kenpompy not installed. Run: pip install kenpompy")
        sys.exit(1)

    load_env()
    email = os.environ.get("KENPOM_EMAIL")
    password = os.environ.get("KENPOM_PASSWORD")

    if not email or not password:
        print("ERROR: KENPOM_EMAIL and KENPOM_PASSWORD must be set in .env")
        sys.exit(1)

    print("Logging into KenPom...")
    try:
        browser = login(email, password)
        print("  Login successful")
        return browser
    except Exception as e:
        print(f"  ERROR: Login failed: {e}")
        sys.exit(1)


def ensure_dirs():
    TMP_DIR.mkdir(parents=True, exist_ok=True)


# ─── Data Pull Functions ───────────────────────────────────────────────────────


def pull_efficiency(browser, year: int) -> pd.DataFrame | None:
    """Pull team efficiency ratings (the main KenPom table)."""
    from kenpompy.summary import get_efficiency
    print(f"Pulling KenPom efficiency ratings for {year}...")
    try:
        df = get_efficiency(browser, season=str(year))
        outpath = TMP_DIR / f"efficiency_{year}.csv"
        df.to_csv(outpath, index=False)
        print(f"  Saved {len(df)} teams → {outpath}")
        return df
    except Exception as e:
        print(f"  ERROR: {e}")
        return None


def pull_fourfactors(browser, year: int) -> pd.DataFrame | None:
    """Pull four factors data."""
    from kenpompy.summary import get_fourfactors
    print(f"Pulling KenPom four factors for {year}...")
    try:
        df = get_fourfactors(browser, season=str(year))
        outpath = TMP_DIR / f"fourfactors_{year}.csv"
        df.to_csv(outpath, index=False)
        print(f"  Saved {len(df)} teams → {outpath}")
        return df
    except Exception as e:
        print(f"  ERROR: {e}")
        return None


def pull_team_stats(browser, year: int) -> pd.DataFrame | None:
    """Pull detailed team stats (points per possession breakdown)."""
    from kenpompy.summary import get_teamstats
    print(f"Pulling KenPom team stats for {year}...")
    try:
        df = get_teamstats(browser, season=str(year))
        outpath = TMP_DIR / f"team_stats_{year}.csv"
        df.to_csv(outpath, index=False)
        print(f"  Saved {len(df)} teams → {outpath}")
        return df
    except Exception as e:
        print(f"  ERROR: {e}")
        return None


def pull_pointdist(browser, year: int) -> pd.DataFrame | None:
    """Pull point distribution data."""
    from kenpompy.summary import get_pointdist
    print(f"Pulling KenPom point distribution for {year}...")
    try:
        df = get_pointdist(browser, season=str(year))
        outpath = TMP_DIR / f"pointdist_{year}.csv"
        df.to_csv(outpath, index=False)
        print(f"  Saved {len(df)} teams → {outpath}")
        return df
    except Exception as e:
        print(f"  ERROR: {e}")
        return None


def pull_height(browser, year: int) -> pd.DataFrame | None:
    """Pull team height/experience data."""
    from kenpompy.summary import get_height
    print(f"Pulling KenPom height/experience for {year}...")
    try:
        df = get_height(browser, season=str(year))
        outpath = TMP_DIR / f"height_{year}.csv"
        df.to_csv(outpath, index=False)
        print(f"  Saved {len(df)} teams → {outpath}")
        return df
    except Exception as e:
        print(f"  ERROR: {e}")
        return None


def pull_kenpom_fanmatch(browser, date: str = None) -> pd.DataFrame | None:
    """Pull FanMatch game predictions for a given date."""
    from kenpompy.FanMatch import get_fanmatch
    print(f"Pulling KenPom FanMatch" + (f" for {date}" if date else "") + "...")
    try:
        df = get_fanmatch(browser, date=date)
        suffix = f"_{date}" if date else ""
        outpath = TMP_DIR / f"fanmatch{suffix}.csv"
        df.to_csv(outpath, index=False)
        print(f"  Saved {len(df)} games → {outpath}")
        return df
    except Exception as e:
        print(f"  ERROR: {e}")
        return None


# ─── Orchestration ─────────────────────────────────────────────────────────────


def pull_all(browser, year: int):
    """Pull all available KenPom data for a year."""
    results = {}
    ensure_dirs()

    results["efficiency"] = pull_efficiency(browser, year)
    time.sleep(1)
    results["fourfactors"] = pull_fourfactors(browser, year)
    time.sleep(1)
    results["team_stats"] = pull_team_stats(browser, year)
    time.sleep(1)
    results["pointdist"] = pull_pointdist(browser, year)
    time.sleep(1)
    results["height"] = pull_height(browser, year)

    print("\n=== KenPom Pull Summary ===")
    for key, val in results.items():
        if val is None:
            print(f"  {key}: FAILED")
        elif isinstance(val, pd.DataFrame):
            print(f"  {key}: {len(val)} rows")
        else:
            print(f"  {key}: OK")

    return results


def pull_range(browser, start_year: int, end_year: int):
    """Pull all KenPom data for a range of years."""
    ensure_dirs()
    for year in range(start_year, end_year + 1):
        print(f"\n{'='*60}")
        print(f"  YEAR {year}")
        print(f"{'='*60}")
        pull_efficiency(browser, year)
        time.sleep(1)
        pull_fourfactors(browser, year)
        time.sleep(1)
        pull_team_stats(browser, year)
        time.sleep(1)
        pull_pointdist(browser, year)
        time.sleep(1)
        pull_height(browser, year)
        time.sleep(1)


# ─── CLI ───────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Pull data from KenPom")
    parser.add_argument("--year", type=int, default=2026, help="Season year (default: 2026)")
    parser.add_argument("--all", action="store_true", help="Pull all data for the year")
    parser.add_argument("--ratings", action="store_true", help="Pull efficiency ratings only")
    parser.add_argument("--fourfactors", action="store_true", help="Pull four factors only")
    parser.add_argument("--teamstats", action="store_true", help="Pull team stats only")
    parser.add_argument("--fanmatch", action="store_true", help="Pull FanMatch predictions")
    parser.add_argument("--date", type=str, help="Date for FanMatch (YYYY-MM-DD)")
    parser.add_argument("--range", nargs=2, type=int, metavar=("START", "END"),
                        help="Pull data for a range of years")

    args = parser.parse_args()
    ensure_dirs()
    browser = get_browser()

    if args.range:
        pull_range(browser, args.range[0], args.range[1])
    elif args.all:
        pull_all(browser, args.year)
    elif args.ratings:
        pull_efficiency(browser, args.year)
    elif args.fourfactors:
        pull_fourfactors(browser, args.year)
    elif args.teamstats:
        pull_team_stats(browser, args.year)
    elif args.fanmatch:
        pull_kenpom_fanmatch(browser, args.date)
    else:
        print("No action specified. Use --all, --ratings, --fourfactors, --teamstats, or --range")
        parser.print_help()


if __name__ == "__main__":
    main()
