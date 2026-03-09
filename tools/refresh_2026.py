"""
2026 Season Data Refresh Pipeline
==================================
One-command script that refreshes all data sources, rebuilds the training set,
retrains the model, and generates predictions for the 2026 tournament.

Run this after Selection Sunday (March 15, 2026) when the bracket is set,
or any time you want to update ratings mid-season.

Pipeline steps:
  1. Scrape Torvik ratings for 2026
  2. Scrape KenPom ratings for 2026
  3. Scrape AP polls for 2026 (if not already scraped)
  4. Rebuild training set (2008-2025 historical + 2026 ratings available for predictions)
  5. Retrain model with backtest
  6. Generate predictions for the bracket (if bracket.json exists)

Usage:
    # Full refresh (scrape + rebuild + retrain + predict)
    python tools/refresh_2026.py

    # Skip scraping (just rebuild + retrain + predict)
    python tools/refresh_2026.py --skip-scrape

    # Only scrape (no rebuild/retrain)
    python tools/refresh_2026.py --scrape-only

    # Only predict (model already trained, bracket just posted)
    python tools/refresh_2026.py --predict-only

Prerequisites:
    - KenPom credentials in .env (KENPOM_EMAIL, KENPOM_PASSWORD)
    - Evan Miya 2026 data manually downloaded (.tmp/evanmiya/team_ratings_2026.csv)
    - bracket.json in .tmp/survivor/ (for predictions; created from bracketology or Selection Sunday)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp"
SURVIVOR_DIR = TMP_DIR / "survivor"


def run_tool(cmd: list, description: str, check: bool = True) -> bool:
    """Run a tool and report status."""
    print(f"\n{'─'*60}")
    print(f"  {description}")
    print(f"  $ {' '.join(cmd)}")
    print(f"{'─'*60}")

    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))

    if result.returncode != 0:
        print(f"\n  ⚠ {description} failed (exit code {result.returncode})")
        if check:
            return False
    else:
        print(f"\n  ✓ {description} complete")
    return True


def step_scrape():
    """Step 1-3: Scrape all data sources."""
    py = sys.executable

    print(f"\n{'='*60}")
    print(f"  STEP 1: SCRAPE DATA SOURCES")
    print(f"{'='*60}")

    # Torvik
    ok = run_tool(
        [py, "tools/torvik_scraper.py", "--year", "2026", "--all"],
        "Scraping Torvik ratings for 2026"
    )
    if not ok:
        print("  Torvik scraping failed — continuing with existing data")

    # KenPom
    ok = run_tool(
        [py, "tools/kenpom_scraper.py", "--year", "2026", "--all"],
        "Scraping KenPom ratings for 2026",
        check=False,  # Don't fail if KenPom creds are missing
    )

    # AP Polls (only if not already scraped)
    ap_dir = TMP_DIR / "ap_polls"
    if not (ap_dir / "ap_preseason_2026.csv").exists():
        run_tool(
            [py, "tools/ap_poll_scraper.py", "--year", "2026"],
            "Scraping AP polls for 2026",
            check=False,
        )
    else:
        print("\n  AP polls for 2026 already exist, skipping")

    # Check Evan Miya
    em_path = TMP_DIR / "evanmiya" / "team_ratings_2026.csv"
    if em_path.exists():
        print(f"\n  ✓ Evan Miya 2026 data found at {em_path}")
    else:
        print(f"\n  ⚠ Evan Miya 2026 data NOT found.")
        print(f"    Download from evanmiya.com and save as:")
        print(f"    {em_path}")
        print(f"    (Or place .numbers file in project root and convert)")


def step_rebuild():
    """Step 4: Rebuild training set."""
    py = sys.executable

    print(f"\n{'='*60}")
    print(f"  STEP 2: REBUILD TRAINING SET")
    print(f"{'='*60}")

    return run_tool(
        [py, "tools/build_training_set.py", "--years", "2008", "2025"],
        "Building training set (2008-2025)"
    )


def step_retrain():
    """Step 5: Retrain model with backtest."""
    py = sys.executable

    print(f"\n{'='*60}")
    print(f"  STEP 3: RETRAIN MODEL")
    print(f"{'='*60}")

    return run_tool(
        [py, "tools/train_model.py", "--model", "all", "--backtest"],
        "Training model with walk-forward backtest"
    )


def step_predict():
    """Step 6: Generate bracket predictions."""
    py = sys.executable

    print(f"\n{'='*60}")
    print(f"  STEP 4: GENERATE PREDICTIONS")
    print(f"{'='*60}")

    bracket_path = SURVIVOR_DIR / "bracket.json"
    if not bracket_path.exists():
        print(f"\n  ⚠ No bracket found at {bracket_path}")
        print(f"    Create bracket.json after Selection Sunday to generate predictions.")
        print(f"    You can also parse bracketology screenshots.")
        return False

    return run_tool(
        [py, "tools/predict_matchup.py", "--bracket", str(bracket_path), "--year", "2026"],
        "Generating bracket predictions for 2026"
    )


def main():
    parser = argparse.ArgumentParser(
        description="2026 Season Data Refresh Pipeline",
        epilog="""
Run this after Selection Sunday to prepare for the tournament.
Evan Miya data must be downloaded manually from evanmiya.com.

Examples:
    python tools/refresh_2026.py                    # Full pipeline
    python tools/refresh_2026.py --skip-scrape      # Skip scraping, just rebuild
    python tools/refresh_2026.py --predict-only     # Just generate predictions
    python tools/refresh_2026.py --scrape-only      # Just scrape, don't retrain
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--skip-scrape", action="store_true",
                        help="Skip data scraping (use existing .tmp/ data)")
    parser.add_argument("--scrape-only", action="store_true",
                        help="Only scrape data, don't rebuild/retrain")
    parser.add_argument("--predict-only", action="store_true",
                        help="Only generate predictions (model must already exist)")

    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  2026 TOURNAMENT REFRESH PIPELINE")
    print(f"{'='*60}")

    if args.predict_only:
        step_predict()
        return

    if not args.skip_scrape:
        step_scrape()

    if args.scrape_only:
        print(f"\n  Scrape-only mode — done.")
        return

    ok = step_rebuild()
    if not ok:
        print("\n  Training set rebuild failed — stopping.")
        return

    ok = step_retrain()
    if not ok:
        print("\n  Model training failed — stopping.")
        return

    step_predict()

    print(f"\n{'='*60}")
    print(f"  PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"\n  Next steps:")
    print(f"    1. Review backtest results in .tmp/evaluation/")
    print(f"    2. Run bracket optimizer:")
    print(f"       python tools/bracket_optimizer.py --pool-size 200 --sims 10000")
    print(f"    3. Run survivor optimizer:")
    print(f"       python tools/survivor_optimizer.py optimize --round 1 --entries 5")
    print(f"    4. Review picks and fill brackets!")


if __name__ == "__main__":
    main()
