"""
ESPN College Basketball Scraper
===============================
Pulls game results, team box scores, and AP/Coaches poll rankings from
ESPN's public API. Replaces the defunct sportsreference scraper.

No API key or authentication required.

Usage:
    python tools/espn_scraper.py --year 2026 --games
    python tools/espn_scraper.py --year 2026 --rankings
    python tools/espn_scraper.py --year 2026 --all
    python tools/espn_scraper.py --date 2026-03-08 --boxscores
    python tools/espn_scraper.py --range 2020 2026

Data is saved to .tmp/espn/
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp" / "espn"

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/mens-college-basketball"

# Group 50 = Division I
D1_GROUP = "50"

# Polite delay between requests
REQUEST_DELAY = 0.5
MAX_RETRIES = 3

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) NCAAM-Model/1.0",
}


def ensure_dirs():
    TMP_DIR.mkdir(parents=True, exist_ok=True)


def fetch_json(url: str, params: dict = None) -> dict | None:
    """Fetch JSON from ESPN API with retry logic."""
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if resp.status_code == 429:
                wait = 2 ** (attempt + 2)
                print(f"  Rate limited. Waiting {wait}s...")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except requests.exceptions.RequestException as e:
            if attempt < MAX_RETRIES - 1:
                wait = 2 ** (attempt + 1)
                print(f"  Request failed: {e}. Retrying in {wait}s...")
                time.sleep(wait)
            else:
                print(f"  ERROR: Failed after {MAX_RETRIES} attempts: {e}")
                return None
    return None


# ─── Season Date Ranges ──────────────────────────────────────────────────────


def get_season_dates(year: int) -> tuple[str, str]:
    """Return (start_date, end_date) for an NCAAM season in YYYYMMDD format.

    The NCAAM season labeled 'year' typically runs from early November of
    year-1 through early April of year.
    """
    start = f"{year - 1}1101"
    end = f"{year}0410"
    return start, end


# ─── Data Pull Functions ─────────────────────────────────────────────────────


def pull_games_for_date(date_str: str) -> list[dict]:
    """Pull all D-I game results for a single date (YYYYMMDD format)."""
    data = fetch_json(
        f"{ESPN_BASE}/scoreboard",
        params={"dates": date_str, "groups": D1_GROUP, "limit": "300"},
    )
    if not data:
        return []

    rows = []
    for event in data.get("events", []):
        comp = event["competitions"][0]
        status = comp["status"]["type"]["name"]
        if status != "STATUS_FINAL":
            continue

        teams = {}
        for side in comp["competitors"]:
            ha = side["homeAway"]
            team = side["team"]
            stats = {s["name"]: s["displayValue"] for s in side.get("statistics", [])}
            rank = side.get("curatedRank", {}).get("current", 99)
            teams[ha] = {
                "team_id": team["id"],
                "team_name": team.get("displayName", team.get("location", "")),
                "team_abbrev": team.get("abbreviation", ""),
                "score": int(side.get("score", 0)),
                "rank": rank if rank <= 25 else None,
                "winner": side.get("winner", False),
                **stats,
            }

        if "home" not in teams or "away" not in teams:
            continue

        h, a = teams["home"], teams["away"]
        rows.append({
            "game_id": event["id"],
            "date": date_str,
            "home_team": h["team_name"],
            "home_abbrev": h["team_abbrev"],
            "home_id": h["team_id"],
            "home_score": h["score"],
            "home_rank": h["rank"],
            "away_team": a["team_name"],
            "away_abbrev": a["team_abbrev"],
            "away_id": a["team_id"],
            "away_score": a["score"],
            "away_rank": a["rank"],
            # Home team stats
            "home_fgm": h.get("fieldGoalsMade"),
            "home_fga": h.get("fieldGoalsAttempted"),
            "home_fg_pct": h.get("fieldGoalPct"),
            "home_3pm": h.get("threePointFieldGoalsMade"),
            "home_3pa": h.get("threePointFieldGoalsAttempted"),
            "home_3p_pct": h.get("threePointFieldGoalPct"),
            "home_ftm": h.get("freeThrowsMade"),
            "home_fta": h.get("freeThrowsAttempted"),
            "home_ft_pct": h.get("freeThrowPct"),
            "home_reb": h.get("rebounds"),
            "home_ast": h.get("assists"),
            # Away team stats
            "away_fgm": a.get("fieldGoalsMade"),
            "away_fga": a.get("fieldGoalsAttempted"),
            "away_fg_pct": a.get("fieldGoalPct"),
            "away_3pm": a.get("threePointFieldGoalsMade"),
            "away_3pa": a.get("threePointFieldGoalsAttempted"),
            "away_3p_pct": a.get("threePointFieldGoalPct"),
            "away_ftm": a.get("freeThrowsMade"),
            "away_fta": a.get("freeThrowsAttempted"),
            "away_ft_pct": a.get("freeThrowPct"),
            "away_reb": a.get("rebounds"),
            "away_ast": a.get("assists"),
        })

    return rows


def pull_games(year: int) -> pd.DataFrame | None:
    """Pull all D-I game results for a full season, day by day."""
    print(f"Pulling ESPN game results for {year} season...")
    start_str, end_str = get_season_dates(year)
    start = datetime.strptime(start_str, "%Y%m%d")
    end = datetime.strptime(end_str, "%Y%m%d")

    all_rows = []
    current = start
    total_days = (end - start).days
    day_count = 0

    while current <= end:
        day_count += 1
        date_str = current.strftime("%Y%m%d")
        rows = pull_games_for_date(date_str)
        if rows:
            all_rows.extend(rows)
            if day_count % 20 == 0 or len(rows) > 0:
                print(f"  {current.strftime('%Y-%m-%d')}: {len(rows)} games "
                      f"({len(all_rows)} total, day {day_count}/{total_days})")
        current += timedelta(days=1)
        time.sleep(REQUEST_DELAY)

    if not all_rows:
        print(f"  ERROR: No games found for {year} season")
        return None

    df = pd.DataFrame(all_rows)
    outpath = TMP_DIR / f"games_{year}.csv"
    df.to_csv(outpath, index=False)
    print(f"  Saved {len(df)} games → {outpath}")
    return df


def pull_rankings(year: int) -> pd.DataFrame | None:
    """Pull current AP and Coaches poll rankings."""
    print(f"Pulling ESPN rankings for {year}...")

    data = fetch_json(
        f"{ESPN_BASE}/rankings",
        params={"season": str(year)},
    )
    if not data:
        return None

    all_rows = []
    for ranking in data.get("rankings", []):
        poll_name = ranking.get("name", "Unknown")
        poll_type = ranking.get("type", "unknown")
        for entry in ranking.get("ranks", []):
            team = entry.get("team", {})
            all_rows.append({
                "poll": poll_name,
                "poll_type": poll_type,
                "rank": entry.get("current"),
                "prev_rank": entry.get("previous"),
                "team_name": team.get("nickname", team.get("location", "")),
                "team_location": team.get("location", ""),
                "team_id": team.get("id"),
                "record": entry.get("recordSummary", ""),
                "points": entry.get("points"),
                "first_place_votes": entry.get("firstPlaceVotes"),
                "trend": entry.get("trend"),
            })

    if not all_rows:
        print("  No rankings found")
        return None

    df = pd.DataFrame(all_rows)
    outpath = TMP_DIR / f"rankings_{year}.csv"
    df.to_csv(outpath, index=False)
    print(f"  Saved {len(df)} ranked teams → {outpath}")
    return df


def pull_boxscores_for_date(date: str) -> pd.DataFrame | None:
    """Pull game results with box score stats for a specific date (YYYY-MM-DD)."""
    print(f"Pulling ESPN boxscores for {date}...")
    date_str = date.replace("-", "")
    rows = pull_games_for_date(date_str)

    if not rows:
        print("  No completed games found")
        return None

    df = pd.DataFrame(rows)
    safe_date = date.replace("-", "")
    outpath = TMP_DIR / f"boxscores_{safe_date}.csv"
    df.to_csv(outpath, index=False)
    print(f"  Saved {len(df)} games → {outpath}")
    return df


def pull_all(year: int):
    """Pull all available ESPN data for a season."""
    results = {}
    ensure_dirs()

    results["rankings"] = pull_rankings(year)
    time.sleep(REQUEST_DELAY)

    results["games"] = pull_games(year)

    print("\n=== ESPN Pull Summary ===")
    for key, val in results.items():
        if val is None:
            print(f"  {key}: FAILED")
        elif isinstance(val, pd.DataFrame):
            print(f"  {key}: {len(val)} rows")
        else:
            print(f"  {key}: OK")

    return results


def pull_range(start_year: int, end_year: int):
    """Pull games and rankings for a range of years."""
    ensure_dirs()
    for year in range(start_year, end_year + 1):
        print(f"\n{'='*60}")
        print(f"  YEAR {year}")
        print(f"{'='*60}")
        pull_rankings(year)
        time.sleep(REQUEST_DELAY)
        pull_games(year)
        time.sleep(REQUEST_DELAY)


# ─── CLI ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Pull NCAAM data from ESPN API")
    parser.add_argument("--year", type=int, default=2026, help="Season year (default: 2026)")
    parser.add_argument("--all", action="store_true", help="Pull all data for the year")
    parser.add_argument("--games", action="store_true", help="Pull all game results for the season")
    parser.add_argument("--rankings", action="store_true", help="Pull AP/Coaches poll rankings")
    parser.add_argument("--boxscores", action="store_true", help="Pull boxscores for a date")
    parser.add_argument("--date", type=str, help="Date for boxscores (YYYY-MM-DD)")
    parser.add_argument("--range", nargs=2, type=int, metavar=("START", "END"),
                        help="Pull data for a range of years")

    args = parser.parse_args()
    ensure_dirs()

    if args.range:
        pull_range(args.range[0], args.range[1])
    elif args.all:
        pull_all(args.year)
    elif args.games:
        pull_games(args.year)
    elif args.rankings:
        pull_rankings(args.year)
    elif args.boxscores:
        if not args.date:
            print("ERROR: --boxscores requires --date")
            return
        pull_boxscores_for_date(args.date)
    else:
        print("No action specified. Use --all, --games, --rankings, --boxscores, or --range")
        parser.print_help()


if __name__ == "__main__":
    main()
