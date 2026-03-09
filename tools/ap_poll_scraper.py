"""
AP Poll Scraper — Preseason & Week 6
====================================
Scrapes historical AP Top 25 polls from Sports Reference.
Extracts preseason rank and ~week 6 rank for each team.

Week 6 = approximately 6 weeks into the season (mid-December).
The "Week 6 AP Top 12 contains the champion" stat has held for 20+ years.

Usage:
    python tools/ap_poll_scraper.py                    # Scrape all years 2008-2026
    python tools/ap_poll_scraper.py --years 2020 2025  # Specific range

Output:
    .tmp/ap_polls/ap_preseason_{year}.csv
    .tmp/ap_polls/ap_week6_{year}.csv
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pandas as pd

try:
    import urllib.request
except ImportError:
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp"
AP_DIR = TMP_DIR / "ap_polls"

SREF_BASE = "https://www.sports-reference.com/cbb/seasons/men"


def fetch_ap_polls(year: int) -> pd.DataFrame | None:
    """
    Fetch AP poll table from Sports Reference for a given season.
    Returns DataFrame with columns: team, conf, Pre, week_dates...

    Sports Reference uses the ending year for seasons (2024-25 = 2025).
    """
    url = f"{SREF_BASE}/{year}-polls.html"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)"
    })

    try:
        resp = urllib.request.urlopen(req, timeout=15)
        html = resp.read().decode("utf-8", errors="replace")
    except Exception as e:
        print(f"  {year}: fetch error — {e}")
        return None

    # Find the AP polls table
    table_match = re.search(
        r'<table[^>]*id="ap-polls"[^>]*>(.*?)</table>', html, re.DOTALL
    )
    if not table_match:
        print(f"  {year}: no AP polls table found")
        return None

    table = table_match.group(1)
    rows = re.findall(r'<tr[^>]*>(.*?)</tr>', table, re.DOTALL)

    # Find the subheader row with week dates
    week_headers = None
    all_data = []

    for row in rows:
        cells = re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', row, re.DOTALL)
        clean = [re.sub(r'<[^>]+>', '', c).strip() for c in cells]

        if clean and clean[0] == "School":
            week_headers = clean
            continue

        if week_headers and len(clean) >= 3 and clean[0]:
            all_data.append(clean)

    if not week_headers or not all_data:
        print(f"  {year}: could not parse table")
        return None

    # Build DataFrame — pad short rows
    max_cols = len(week_headers)
    padded = [r + [""] * (max_cols - len(r)) if len(r) < max_cols else r[:max_cols]
              for r in all_data]
    df = pd.DataFrame(padded, columns=week_headers)

    return df


def extract_preseason_and_week6(df: pd.DataFrame, year: int) -> tuple:
    """
    Extract preseason rankings and ~week 6 rankings from the full poll table.

    Week 6 ≈ 6th weekly column after preseason, which is typically mid-December.
    The CBB season starts in early November, so:
      Week 1 ≈ 11/11, Week 6 ≈ 12/16 (give or take)

    Returns (preseason_df, week6_df) each with columns: team, rank
    """
    # Identify column indices
    cols = list(df.columns)

    # Preseason is always "Pre"
    pre_idx = None
    if "Pre" in cols:
        pre_idx = cols.index("Pre")

    # Week columns are date-like: "11/11", "11/18", etc.
    # Week 6 = index 6 after preseason (which is the 7th poll column)
    week_cols = [i for i, c in enumerate(cols) if re.match(r'\d{1,2}/\d{1,2}', c)]

    # Week 6 target: ~6th weekly poll, or fallback to closest available
    week6_idx = None
    if len(week_cols) >= 6:
        week6_idx = week_cols[5]  # 0-indexed: [0]=wk1, [5]=wk6
    elif week_cols:
        week6_idx = week_cols[-1]  # fallback to last available

    results = {}

    for label, col_idx in [("preseason", pre_idx), ("week6", week6_idx)]:
        if col_idx is None:
            results[label] = pd.DataFrame(columns=["team", "rank"])
            continue

        col_name = cols[col_idx]
        sub = df[["School", col_name]].copy()
        sub.columns = ["team", "rank"]

        # Clean: empty or non-numeric ranks mean unranked
        sub["rank"] = pd.to_numeric(sub["rank"], errors="coerce")
        sub = sub[sub["rank"].notna()].copy()
        sub["rank"] = sub["rank"].astype(int)
        sub = sub.sort_values("rank").reset_index(drop=True)

        results[label] = sub
        actual_date = col_name if col_idx != pre_idx else "Preseason"
        print(f"    {label} ({actual_date}): {len(sub)} ranked teams, "
              f"#1={sub.iloc[0]['team'] if len(sub) > 0 else 'N/A'}")

    return results["preseason"], results["week6"]


def scrape_ap_polls(start_year: int = 2008, end_year: int = 2026):
    """Scrape AP polls for all years and save to CSV."""
    AP_DIR.mkdir(parents=True, exist_ok=True)

    for year in range(start_year, end_year + 1):
        print(f"  {year}:", end="")
        df = fetch_ap_polls(year)
        if df is None:
            continue

        preseason, week6 = extract_preseason_and_week6(df, year)

        if len(preseason) > 0:
            path = AP_DIR / f"ap_preseason_{year}.csv"
            preseason.to_csv(path, index=False)

        if len(week6) > 0:
            path = AP_DIR / f"ap_week6_{year}.csv"
            week6.to_csv(path, index=False)

        # Be respectful to Sports Reference
        time.sleep(3)

    print(f"\nDone. Saved to {AP_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Scrape AP polls")
    parser.add_argument("--years", type=int, nargs=2, default=[2008, 2026],
                        metavar=("START", "END"))
    args = parser.parse_args()
    scrape_ap_polls(args.years[0], args.years[1])
