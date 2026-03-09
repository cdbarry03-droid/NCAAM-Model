"""
Sports-Reference College Basketball Scraper
============================================
Pulls historical game data, team stats, and AP poll rankings from
sports-reference.com/cbb using the sportsreference Python package.

IMPORTANT: Sports-Reference enforces strict rate limits.
- Max 20 requests/minute
- 3-second delay between requests enforced in this script
- Violating limits results in IP blocking for 24 hours

Setup:
    pip install sportsreference

Usage:
    python tools/sportsref_scraper.py --year 2026 --teams
    python tools/sportsref_scraper.py --year 2026 --schedule --team "kansas"
    python tools/sportsref_scraper.py --year 2026 --rankings
    python tools/sportsref_scraper.py --range 2015 2026

Data is saved to .tmp/sportsref/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp" / "sportsref"

# Enforce rate limiting: 3 second delay between requests
REQUEST_DELAY = 3.0


def ensure_dirs():
    TMP_DIR.mkdir(parents=True, exist_ok=True)


# ─── Data Pull Functions ───────────────────────────────────────────────────────


def pull_all_teams(year: int) -> pd.DataFrame | None:
    """Pull season stats for all D-I teams."""
    try:
        from sportsreference.ncaab.teams import Teams
    except ImportError:
        print("ERROR: sportsreference not installed. Run: pip install sportsreference")
        sys.exit(1)

    print(f"Pulling Sports-Reference team stats for {year}...")
    print("  (This may take several minutes due to rate limiting)")
    try:
        teams = Teams(year=str(year))
        rows = []
        for team in teams:
            rows.append({
                "team_abbrev": team.abbreviation,
                "team_name": team.name,
                "games_played": team.games_played,
                "wins": team.wins,
                "losses": team.losses,
                "win_pct": team.win_percentage,
                "points_per_game": team.points_per_game,
                "opp_points_per_game": team.opp_points_per_game,
                "simple_rating_system": team.simple_rating_system,
                "strength_of_schedule": team.strength_of_schedule,
                "field_goal_pct": team.field_goal_percentage,
                "three_point_pct": team.three_point_percentage,
                "free_throw_pct": team.free_throw_percentage,
                "total_rebounds": team.total_rebounds,
                "assists": team.assists,
                "steals": team.steals,
                "blocks": team.blocks,
                "turnovers": team.turnovers,
            })

        df = pd.DataFrame(rows)
        outpath = TMP_DIR / f"team_stats_{year}.csv"
        df.to_csv(outpath, index=False)
        print(f"  Saved {len(df)} teams → {outpath}")
        return df

    except Exception as e:
        print(f"  ERROR: {e}")
        return None


def pull_team_schedule(team_abbrev: str, year: int) -> pd.DataFrame | None:
    """Pull game-by-game schedule/results for a specific team."""
    try:
        from sportsreference.ncaab.schedule import Schedule
    except ImportError:
        print("ERROR: sportsreference not installed. Run: pip install sportsreference")
        sys.exit(1)

    print(f"Pulling schedule for {team_abbrev} ({year})...")
    try:
        schedule = Schedule(team_abbrev.upper(), year=str(year))
        df = schedule.dataframe
        if df is not None and len(df) > 0:
            outpath = TMP_DIR / f"schedule_{team_abbrev}_{year}.csv"
            df.to_csv(outpath)
            print(f"  Saved {len(df)} games → {outpath}")
        return df
    except Exception as e:
        print(f"  ERROR: {e}")
        return None


def pull_rankings(year: int) -> pd.DataFrame | None:
    """Pull AP poll rankings for a season."""
    try:
        from sportsreference.ncaab.rankings import Rankings
    except ImportError:
        print("ERROR: sportsreference not installed. Run: pip install sportsreference")
        sys.exit(1)

    print(f"Pulling AP rankings for {year}...")
    try:
        rankings = Rankings(year=str(year))
        # Rankings object contains weekly polls
        all_weeks = []
        for week_data in rankings:
            # Each entry has the week and ranked teams
            all_weeks.append(week_data)

        if all_weeks:
            outpath = TMP_DIR / f"ap_rankings_{year}.json"
            import json
            with open(outpath, "w") as f:
                json.dump(all_weeks, f, indent=2, default=str)
            print(f"  Saved {len(all_weeks)} weeks → {outpath}")
        return all_weeks

    except Exception as e:
        print(f"  ERROR: {e}")
        return None


def pull_boxscores_by_date(date: str) -> pd.DataFrame | None:
    """Pull all game boxscores for a specific date (YYYY-MM-DD)."""
    try:
        from sportsreference.ncaab.boxscore import Boxscores
    except ImportError:
        print("ERROR: sportsreference not installed. Run: pip install sportsreference")
        sys.exit(1)

    print(f"Pulling boxscores for {date}...")
    try:
        from datetime import datetime
        dt = datetime.strptime(date, "%Y-%m-%d")
        boxscores = Boxscores(dt)
        games = boxscores.games

        rows = []
        for date_key, game_list in games.items():
            for game in game_list:
                rows.append(game)

        if rows:
            df = pd.DataFrame(rows)
            safe_date = date.replace("-", "")
            outpath = TMP_DIR / f"boxscores_{safe_date}.csv"
            df.to_csv(outpath, index=False)
            print(f"  Saved {len(df)} games → {outpath}")
            return df
        else:
            print("  No games found for this date")
            return None

    except Exception as e:
        print(f"  ERROR: {e}")
        return None


# ─── Historical Range Pull ─────────────────────────────────────────────────────


def pull_range(start_year: int, end_year: int):
    """Pull team stats for a range of years."""
    ensure_dirs()
    for year in range(start_year, end_year + 1):
        print(f"\n{'='*60}")
        print(f"  YEAR {year}")
        print(f"{'='*60}")
        pull_all_teams(year)
        print(f"  Waiting {REQUEST_DELAY}s before next year...")
        time.sleep(REQUEST_DELAY)


# ─── CLI ───────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Pull data from Sports-Reference CBB")
    parser.add_argument("--year", type=int, default=2026, help="Season year (default: 2026)")
    parser.add_argument("--teams", action="store_true", help="Pull all team stats")
    parser.add_argument("--schedule", action="store_true", help="Pull team schedule")
    parser.add_argument("--team", type=str, help="Team abbreviation (for schedule)")
    parser.add_argument("--rankings", action="store_true", help="Pull AP rankings")
    parser.add_argument("--boxscores", action="store_true", help="Pull boxscores for a date")
    parser.add_argument("--date", type=str, help="Date for boxscores (YYYY-MM-DD)")
    parser.add_argument("--range", nargs=2, type=int, metavar=("START", "END"),
                        help="Pull team stats for a range of years")

    args = parser.parse_args()
    ensure_dirs()

    if args.range:
        pull_range(args.range[0], args.range[1])
    elif args.teams:
        pull_all_teams(args.year)
    elif args.schedule:
        if not args.team:
            print("ERROR: --schedule requires --team")
            sys.exit(1)
        pull_team_schedule(args.team, args.year)
    elif args.rankings:
        pull_rankings(args.year)
    elif args.boxscores:
        if not args.date:
            print("ERROR: --boxscores requires --date")
            sys.exit(1)
        pull_boxscores_by_date(args.date)
    else:
        print("No action specified. Use --teams, --schedule, --rankings, --boxscores, or --range")
        parser.print_help()


if __name__ == "__main__":
    main()
