# NCAAM Tournament Model — Master Overview

**Last updated:** 2026-03-09

This document is the single source of truth for understanding the full system lifecycle.
It covers every stage from initial setup through tournament prediction and optimization.
Each section links to the detailed workflow for that stage.

---

## System Architecture at a Glance

The system is a calibrated stacking ensemble that produces win probabilities for any NCAAM
tournament matchup, then uses those probabilities to optimize bracket picks and survivor
pool strategy. The goal is to outperform the bracket-picking public — not to beat sportsbooks.

**Model:** StackingClassifier (XGBoost + LightGBM + ScaledLogisticRegression) with
LogisticRegression meta-learner and recent-only calibration (2019+).

**Performance:** +20.8% log-loss improvement over logistic baseline, 13/13 backtest
seasons won (2012-2025). ~82% accuracy, well-calibrated across all probability bins.

**Two downstream optimizers:**
| Optimizer | Purpose | Architecture | Workflow |
|-----------|---------|-------------|
| Bracket Optimizer | ESPN/Yahoo bracket pool | Champion-first Monte Carlo (works backwards from champion pick) | `workflows/bracket_pool.md` |
| Survivor Optimizer | Survivor pool picks | Leverage scoring (early rounds) + scenario enumeration (late rounds) | `workflows/survivor_pool.md` |

---

## Full Lifecycle — Stage by Stage

```
┌─────────────────────────────────────────────────────────────────┐
│ ONE-TIME SETUP (done)                                           │
│  1. Environment & Dependencies                                  │
│  2. Historical Data Collection         (Torvik, KenPom, Kaggle) │
│  3. Evan Miya Data Download            (manual, 2010-2026)      │
│  4. AP Poll Scraping                   (2008-2026, automated)   │
│  5. Training Set Build                 (2008-2025)              │
│  6. Model Training & Backtest                                   │
├─────────────────────────────────────────────────────────────────┤
│ PRE-TOURNAMENT (Selection Sunday, March 15)                     │
│  7. Data Refresh                       (latest Torvik/KenPom)   │
│  8. Evan Miya 2026 Update              (manual download)        │
│  9. Bracket Entry                      (bracket.json)           │
│  10. Model Retrain                     (with latest data)       │
│  11. Generate Predictions                                       │
├─────────────────────────────────────────────────────────────────┤
│ TOURNAMENT OPTIMIZATION                                         │
│  12. Get Public Pick Data              (ESPN/Yahoo)             │
│  13. Run Bracket Optimizer             (champion-first MC)      │
│  14. Run Survivor Optimizer            (per-round, multi-entry) │
│  15. Fill Brackets & Submit Picks                               │
├─────────────────────────────────────────────────────────────────┤
│ DURING TOURNAMENT (per round)                                   │
│  16. Update Survivor Pool State        (results, eliminations)  │
│  17. Re-run Survivor for Next Round    (updated pool state)     │
│  18. Late-Round Scenario Analysis      (E8+, opponent tracking) │
├─────────────────────────────────────────────────────────────────┤
│ POST-TOURNAMENT                                                 │
│  19. Add 2026 Results to Training Data                          │
│  20. Retrain & Evaluate                                         │
│  21. Update Workflows with Lessons Learned                      │
└─────────────────────────────────────────────────────────────────┘
```

---

## Stage 1: Environment & Dependencies

> **When:** Once, before anything else. Repeat when setting up a new machine.

```bash
# Create dedicated venv (avoid path with spaces)
python3 -m venv ~/Desktop/NCAAM_venv
source ~/Desktop/NCAAM_venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Required Credentials (in `.env`)
| Service | Key | Cost | Used By |
|---------|-----|------|---------|
| KenPom | `KENPOM_EMAIL`, `KENPOM_PASSWORD` | $25/yr | `kenpom_scraper.py` |

### Key Python Dependencies
`xgboost==2.0.3`, `lightgbm==4.1.0`, `scikit-learn==1.3.2`, `numpy==1.26.4`, `pandas==2.0.3`, `scipy==1.11.4`, `requests>=2.28`, `numbers-parser>=4.1.0`

### External Data (manual download)
| Data | Source | Location |
|------|--------|----------|
| Kaggle NCAA datasets | kaggle.com | `.tmp/kaggle/` |
| Evan Miya team ratings (2010-2026) | evanmiya.com | `.tmp/evanmiya/team_ratings_YYYY.csv` |

**Detailed reference:** `workflows/data_pipeline.md`

---

## Stage 2: Historical Data Collection

> **When:** Once during setup. Existing data is in `.tmp/`.
> **Current state: COMPLETE** — Torvik, KenPom, Kaggle data for 2008-2025 collected.

```bash
# Torvik (all years)
python3 tools/torvik_scraper.py --range 2008 2025 --all

# KenPom (all years)
python3 tools/kenpom_scraper.py --range 2008 2025 --all

# AP Polls (all years)
python3 tools/ap_poll_scraper.py --range 2008 2026
```

**Detailed reference:** `workflows/data_pipeline.md`

---

## Stage 3: Evan Miya Data Preparation

> **When:** Once during setup, then update with new season data each year.
> **Current state: COMPLETE** — 2010-2026 data converted and loaded.

1. Download team ratings from evanmiya.com for each year (2010-2026)
2. If `.numbers` format: convert to CSV using numbers-parser
3. Place as `.tmp/evanmiya/team_ratings_YYYY.csv`

**Column structure varies by year** (22 → 27 → 29 columns). The pipeline handles this
automatically. Key features: `obpr`, `dbpr`, `bpr`, `opponent_adjust`.

---

## Stage 4: AP Poll Data

> **Current state: COMPLETE** — 2008-2026 scraped from Sports Reference.

```bash
python3 tools/ap_poll_scraper.py --range 2008 2026
```

**Note:** AP poll features tested as redundant with seed + efficiency data and are NOT in
the production model. Data is retained in the pipeline for future experimentation.

---

## Stage 5: Training Set Build

> **Current state: COMPLETE** — 2,258 rows, 87 columns.

```bash
python3 tools/build_training_set.py --years 2008 2025
```

**Output:** `.tmp/training/tournament_training.csv`
**Coverage:** 99.2% EM, 99.4% KenPom, 88.7% BPR (100% for 2010-2025)

**Detailed reference:** `workflows/win_probability_model.md`

---

## Stage 6: Model Training & Backtest

> **Current state: COMPLETE** — 38 features, 13/13 backtest wins, +20.8% vs baseline.

```bash
python3 tools/train_model.py --model all --backtest
```

**What this does:**
1. Tunes decay λ via walk-forward CV (default: λ=0.15)
2. Trains logistic baseline
3. Trains stacking ensemble (XGB + LGB + LR)
4. Calibrates on 2019+ data (recent-only calibration)
5. Runs full walk-forward backtest (2012-2025)

**Output:**
- `.tmp/models/stack_calibrated.pkl` ← primary model
- `.tmp/models/logistic_baseline.pkl`
- `.tmp/evaluation/backtest_results.csv`

**Key settings:**
- `--cal-recent 2019` — calibrate on 2019+ only (default, critical for post-portal era)
- `--cal-recent 0` — calibrate on all data (old behavior, not recommended)
- `--decay 0.15` — override λ

**Detailed reference:** `workflows/win_probability_model.md`

---

## Stage 7-11: Pre-Tournament Refresh (Selection Sunday)

> **When:** After Selection Sunday (bracket is set). Run `refresh_2026.py` for full pipeline.

### Quick Path (one command)
```bash
python3 tools/refresh_2026.py
```

This runs stages 7-11 automatically: scrape → rebuild → retrain → predict.

### Manual Path (step by step)

**Stage 7: Scrape Latest Ratings**
```bash
python3 tools/torvik_scraper.py --year 2026 --all
python3 tools/kenpom_scraper.py --year 2026 --all
```

**Stage 8: Update Evan Miya**
Download latest 2026 team ratings from evanmiya.com → `.tmp/evanmiya/team_ratings_2026.csv`

**Stage 9: Enter Bracket**
Create `.tmp/survivor/bracket.json` with 32 first-round matchups:
```json
{
  "round_1": [
    {"team_a": "Duke", "team_b": "Vermont", "seed_a": 1, "seed_b": 16, "region": "East"},
    ...
  ]
}
```

**Stage 10: Retrain Model**
```bash
python3 tools/build_training_set.py --years 2008 2025
python3 tools/train_model.py --model all --backtest
```

**Stage 11: Generate Predictions**
```bash
python3 tools/predict_matchup.py --bracket .tmp/survivor/bracket.json --year 2026
```

---

## Stage 12-15: Tournament Optimization

### Stage 12: Get Public Pick Data
Scrape or manually enter ESPN/Yahoo bracket pick percentages into `.tmp/survivor/public_picks.json`:
```json
{
  "Duke": {"1": 0.95, "2": 0.85, "3": 0.70, "4": 0.55, "5": 0.35, "6": 0.20},
  "Vermont": {"1": 0.05, "2": 0.02},
  ...
}
```

Also need `matchup_probs.json` — generated from model predictions or manually from
sportsbook implied odds.

### Stage 13: Run Bracket Optimizer
```bash
# For a medium bracket pool (100-250 people)
python tools/bracket_optimizer.py --pool-size 200 --sims 10000

# For a smaller pool
python tools/bracket_optimizer.py --pool-size 50 --sims 10000

# Regional pool with local team bias
python tools/bracket_optimizer.py --pool-size 200 --pub-boost "Iowa St.:2.0"
```

**Output:** `.tmp/brackets/optimal_bracket.json`, `.tmp/brackets/bracket_summary.txt`

### Stage 14: Run Survivor Optimizer
```bash
# Initialize pool
python tools/survivor_optimizer.py init --pool-size 500 --buy-in 20

# Get picks for Round 1 (5 entries)
python tools/survivor_optimizer.py optimize --round 1 --entries 5

# Single entry
python tools/survivor_optimizer.py optimize --round 1
```

### Stage 15: Fill Brackets & Submit Picks
Use the bracket optimizer output to fill ESPN/Yahoo brackets.
Use survivor optimizer picks for each entry in the survivor pool.

**Detailed references:** `workflows/bracket_pool.md` (bracket), `workflows/survivor_pool.md` (survivor)

---

## Stage 16-18: During Tournament (Per Round)

### Stage 16: Update Pool State After Each Round
```bash
python tools/survivor_optimizer.py update --round 1 --my-pick "Duke" --result win --eliminated 85
```

### Stage 17: Get Next Round's Picks
```bash
python tools/survivor_optimizer.py optimize --round 2 --entries 5
```

### Stage 18: Late-Round Analysis (Elite 8+)
```bash
# Scenario enumeration with opponent tracking
python tools/survivor_optimizer.py scenarios --round 4

# Load opponent data if available
python tools/survivor_optimizer.py opponents --file .tmp/survivor/opponent_data.csv
```

---

## Stage 19-21: Post-Tournament

### Stage 19: Add 2026 Results
After tournament completes, download 2026 results to Kaggle format and add to training data.

### Stage 20: Retrain & Evaluate
```bash
python3 tools/build_training_set.py --years 2008 2026
python3 tools/train_model.py --model all --backtest
```

Check if 2026 is won by the stack. If not, investigate.

### Stage 21: Update Workflows
Document any lessons learned, edge cases, or improvements discovered during the tournament.
Update all relevant workflow files including this master overview.

---

## File Structure

```
NCAAM Model/
├── .env                          # KenPom credentials (gitignored)
├── .tmp/                         # All intermediate and generated data
│   ├── torvik/                   # Torvik ratings and games
│   │   └── ratings_YYYY.csv
│   ├── kenpom/                   # KenPom efficiency and height
│   │   ├── efficiency_YYYY.csv
│   │   └── height_YYYY.csv
│   ├── evanmiya/                 # Evan Miya BPR ratings (manual download)
│   │   └── team_ratings_YYYY.csv
│   ├── ap_polls/                 # AP poll data (scraped from Sports Reference)
│   │   ├── ap_preseason_YYYY.csv
│   │   └── ap_week6_YYYY.csv
│   ├── kaggle/                   # Kaggle NCAA tournament data
│   ├── espn/                     # ESPN game and ranking data
│   ├── training/                 # Built training set
│   │   └── tournament_training.csv
│   ├── models/                   # Trained model artifacts
│   │   ├── stack_calibrated.pkl  # ← primary model for predictions
│   │   ├── stack_primary.pkl
│   │   ├── logistic_baseline.pkl
│   │   └── tuned_params.json
│   ├── evaluation/               # Backtest results
│   │   ├── backtest_results.csv
│   │   └── backtest_predictions.csv
│   ├── predictions/              # Model predictions
│   │   └── bracket_2026.csv
│   ├── survivor/                 # Survivor pool data
│   │   ├── bracket.json
│   │   ├── matchup_probs.json
│   │   ├── public_picks.json
│   │   └── pool_state.json
│   └── brackets/                 # Bracket optimizer output
│       ├── optimal_bracket.json
│       └── bracket_summary.txt
├── tools/                        # Python scripts (deterministic execution)
│   ├── torvik_scraper.py         # Scrape Torvik ratings
│   ├── kenpom_scraper.py         # Scrape KenPom ratings
│   ├── espn_scraper.py           # Scrape ESPN data
│   ├── ap_poll_scraper.py        # Scrape AP polls from Sports Reference
│   ├── team_mapper.py            # Team name normalization
│   ├── build_dataset.py          # Build unified dataset
│   ├── build_training_set.py     # Build tournament training set
│   ├── train_model.py            # Train model + backtest
│   ├── predict_matchup.py        # Generate predictions
│   ├── bracket_optimizer.py      # Champion-first bracket optimizer (v2)
│   ├── survivor_optimizer.py     # Survivor pool optimizer + multi-entry
│   ├── refresh_2026.py           # One-command data refresh pipeline
│   ├── experiment_recent_years.py # Calibration/decay experiments
│   └── team_name_map.json        # Team name mapping table
├── workflows/                    # Markdown SOPs (living documentation)
│   ├── master_overview.md        # ← THIS FILE
│   ├── data_pipeline.md          # Data collection & preparation
│   ├── win_probability_model.md  # Model architecture & training
│   ├── bracket_pool.md           # Bracket pool optimizer (champion-first v2)
│   └── survivor_pool.md          # Survivor pool optimizer + multi-entry
└── requirements.txt              # Pinned Python dependencies
```

---

## Key Decisions & Rationale

### Why Stacking Ensemble (not standalone XGBoost)?
Standalone XGBoost lost to the logistic baseline by -4.1% log-loss. The stacking ensemble
(XGB + LGB + LR with LogisticRegression meta-learner) hedges between models and prevents
overfitting on ~130 tournament games per year. Ported from the MLB algorithm.

### Why Recent-Only Calibration (cal≥2019)?
The post-portal/NIL era (2021+) changed the sport. Calibration trained on 15+ years of
pre-portal data made the model overconfident in 2023-2025. Fitting calibration on 2019+
only cut the recent-year penalty from -21.8% to -2.2%.

### Why Evan Miya BPR?
Player-based ratings (BPR) capture roster turnover from the transfer portal better than
team-level metrics (Torvik, KenPom). Adding BPR completed the post-portal fix: 10/13 →
13/13 backtest seasons beating baseline.

### Why Champion-First Bracket Optimizer?
ESPN scoring (10/20/40/80/160/320) is massively back-loaded. The champion pick (320 pts)
is worth more than all 32 R1 games combined. Building forward from R1 optimizes the wrong
thing. Working backwards from champion ensures the most valuable picks are optimized first.

### Why AP Poll Features Were Excluded
Tested preseason AP rank and week 6 top-12 flag. Both are redundant with seed + efficiency
data the model already has. Including them slightly hurt performance (13/13 → 12/13 wins).
Data remains in the pipeline for future experimentation.
