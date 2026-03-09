# Data Pipeline Workflow

## Objective
Pull advanced efficiency metrics, team ratings, and historical game data from multiple sources into a unified dataset for NCAAM basketball modeling.

## Data Sources (Priority Order)

### Tier 1: Efficiency Backbone
| Source | Access | Cost | Tool |
|--------|--------|------|------|
| **Bart Torvik / T-Rank** | CSV/JSON downloads from barttorvik.com | Free | `tools/torvik_scraper.py` |
| **KenPom** | Web scraping via `kenpompy` | $25/yr subscription | `tools/kenpom_scraper.py` |
| **Evan Miya** | Manual download (no API) | Free basic / $30/mo premium | Manual → `.tmp/evanmiya/` |

### Tier 2: Historical & Game Data
| Source | Access | Cost | Tool |
|--------|--------|------|------|
| **ESPN API** | Public REST API (no auth) | Free | `tools/espn_scraper.py` |
| **Kaggle NCAA datasets** | Direct download | Free | Manual → `.tmp/kaggle/` |

### Tier 3: Supplemental
| Source | Use Case | Tool |
|--------|----------|------|
| **AP Polls** | Preseason rank + Week 6 top-12 flag | `tools/ap_poll_scraper.py` |
| **Sports Reference** | Historical AP poll data (ESPN API doesn't support historical weekly polls) | `tools/ap_poll_scraper.py` |

> **Deprecated:** `tools/sportsref_scraper.py` — the `sportsreference` package is defunct (broken HTML parsing). Replaced by ESPN API scraper. However, AP poll scraping still uses Sports Reference directly (HTML parsing, not the package).

## Pipeline Steps

### Step 1: Pull Torvik Data
**Tool:** `tools/torvik_scraper.py`
**What it pulls:**
- Team ratings (T-Rank, Barthag, AdjOE, AdjDE, tempo, SOS, WAB) — all D-I teams
- Game-by-game results with four factors
- Game predictions (projected scores, win probabilities)

**Endpoints used:**
- `barttorvik.com/YYYY_team_results.csv` — Bulk team results (primary, not bot-blocked)
- `getadvstats.php` — Static files (still working)

**Output:** `.tmp/torvik/ratings_YYYY.csv`, `.tmp/torvik/games_YYYY.csv`, etc.

**Known issue — CSV column offset:** The Torvik CSV header has 45 fields but data rows have
44 fields (missing first column). The scraper detects and corrects this automatically. If
Torvik features show <20% population rate, this bug has resurfaced — check the scraper.

### Step 2: Pull KenPom Data
**Tool:** `tools/kenpom_scraper.py`
**Requires:** KenPom credentials in `.env` (`KENPOM_EMAIL`, `KENPOM_PASSWORD`)
**What it pulls:**
- Adjusted efficiency margins (AdjOE, AdjDE, AdjEM)
- Tempo, luck ratings
- Strength of schedule
- Height and experience metrics

**Output:**
- `.tmp/kenpom/efficiency_YYYY.csv` — AdjOE, AdjDE, AdjEM, tempo
- `.tmp/kenpom/height_YYYY.csv` — average height, experience

### Step 3: Prepare Evan Miya Data
**Manual process** — no API available.
1. Download team ratings from evanmiya.com for each year
2. Files come as Apple `.numbers` format (or CSV)
3. If `.numbers`: convert using `numbers-parser` library (installed via pip)
4. Save as `.tmp/evanmiya/team_ratings_YYYY.csv`

**Column structure (varies by year):**
- 2010-2022: 22 columns (obpr, dbpr, bpr, opponent_adjust, pace_adjust, tempo, etc.)
- 2023-2025: 27 columns (adds runs_per_game, runs_margin — "kill shots")
- 2026: 29 columns (adds roster_rank, rank_inj)

**Key features used:** `obpr` (offensive BPR), `dbpr` (defensive BPR), `bpr` (overall),
`opponent_adjust` (SOS correction). These are player-based ratings and critical for
post-transfer-portal accuracy.

**Note:** Some team names include emoji characters (trophy, flame, etc.). These are
stripped automatically during loading in `build_training_set.py` and `predict_matchup.py`.

### Step 4: Pull AP Poll Data
**Tool:** `tools/ap_poll_scraper.py`
**What it pulls:**
- Preseason AP Top 25 rankings (team, rank)
- Week 6 AP Top 25 rankings (team, rank) — approximately mid-December

**Source:** Sports Reference (`sports-reference.com/cbb/seasons/men/{year}-polls.html`)
**Why not ESPN:** ESPN rankings API only returns the current week's polls — no historical
weekly poll support. Tested extensively; all season/week parameters return current data.

**Output:** `.tmp/ap_polls/ap_preseason_YYYY.csv`, `.tmp/ap_polls/ap_week6_YYYY.csv`

**Usage in model:** Preseason rank (numeric 1-25) and week 6 top-12 flag (binary). These
features are in the training CSV but NOT in the production ENSEMBLE_FEATURES (they tested
as redundant with seed + efficiency data). Kept in pipeline for future experimentation.

### Step 5: Pull ESPN Game Data
**Tool:** `tools/espn_scraper.py`
**What it pulls:**
- Game-by-game results with team box score stats (FG%, 3P%, FT%, REB, AST) for all D-I games
- AP Top 25 and Coaches Poll rankings with points and first-place votes
- Single-date boxscores for daily updates

**API:** ESPN public scoreboard API — no auth, no rate limit issues, ~0.5s/day
**Output:** `.tmp/espn/games_YYYY.csv`, `.tmp/espn/rankings_YYYY.csv`

### Step 6: Normalize & Join
**Tool:** `tools/team_mapper.py`
**Problem:** Team names differ across sources (e.g., "UConn" vs "Connecticut" vs "CONN")
**Solution:** Canonical team ID mapping table that translates each source's naming convention
**Output:** `tools/team_name_map.json`

### Step 7: Build Training Set
**Tool:** `tools/build_training_set.py --years 2008 2025`
**What it does:**
1. Loads Kaggle tournament results and seeds
2. Loads Torvik + KenPom + Evan Miya ratings for each year
3. Loads AP poll data for each year
4. Maps team names to canonical IDs via team_name_map.json and fuzzy matching
5. Constructs feature vectors for each tournament game (2 rows per game — both perspectives)
6. Outputs unified training CSV

**Output:** `.tmp/training/tournament_training.csv` (2,258 rows, 87 columns)

**Feature coverage (current):**
- Torvik (adjoe, adjde, barthag, etc.): 99.6%
- KenPom (kp_adjoe, kp_adjde, etc.): 99.4%
- Evan Miya BPR (obpr, dbpr, bpr): 88.7% (100% for 2010-2025, 0% for 2008-2009)
- AP Polls (preseason rank): 44.7% (only 25 of 68 teams are ranked)
- AP Polls (week 6 top-12 flag): 100% (defaults to 0 for unranked)

### Step 8: One-Command Refresh (Selection Sunday)
**Tool:** `tools/refresh_2026.py`
**What it does:**
1. Scrapes Torvik + KenPom + AP polls for 2026
2. Checks for Evan Miya data (manual download required)
3. Rebuilds training set (2008-2025)
4. Retrains model with backtest
5. Generates bracket predictions (if bracket.json exists)

**Usage:**
```bash
python tools/refresh_2026.py                    # Full pipeline
python tools/refresh_2026.py --skip-scrape      # Use existing data
python tools/refresh_2026.py --predict-only     # Just predict (model must exist)
python tools/refresh_2026.py --scrape-only      # Just scrape
```

## Scheduling
- **During season:** Run scrapers periodically to get updated ratings
- **Off-season:** Run once to build historical training set
- **Pre-tournament (Selection Sunday):** Run `refresh_2026.py` for full pipeline
- **After bracket is set:** Run `refresh_2026.py --predict-only` to generate predictions

## Error Handling
- If Torvik API returns 429 (rate limit): back off exponentially, retry 3x
- If KenPom login fails: log error, skip KenPom, continue with other sources
- If ESPN API returns empty: check date format (YYYYMMDD), verify season has started
- If Evan Miya data missing: model still works but BPR features will be NaN (lower accuracy)
- Always log which sources succeeded/failed so partial data is still usable

## Edge Cases & Lessons Learned
*(Updated as we encounter issues — this section grows over time)*

### Data Source Issues
- Torvik bot protection: `trank.php`, `gamestat.php`, `playerstat.php` are bot-blocked as of March 2026. Static files (`{YYYY}_team_results.csv`, `getadvstats.php`) still work. See `is_bot_blocked()` in torvik_scraper.py.
- Torvik CSV column offset bug: Header has 45 fields, data rows have 44. Fixed in scraper but can resurface if Torvik changes format. Symptom: Torvik features at 18% instead of 99.6%.
- `sportsreference` package is dead: v0.5.2 can't parse current Sports-Reference HTML. `sportsipy` fork also abandoned (last commit Jan 2021). Use ESPN API instead.
- ESPN API quirks: scoreboard endpoint uses `groups=50` for D-I. Rankings endpoint returns current week only (no historical weekly polls).
- ESPN rankings API limitation: All attempts to get historical weekly polls (season parameter, week parameter, date parameter) return current week's data. Use Sports Reference for historical AP polls instead.

### Evan Miya Specifics
- Data available from 2010 onward only. 2008-2009 will have NaN for BPR features.
- Apple `.numbers` files require `numbers-parser` library. Install with `pip install numbers-parser`.
- Column structure changes across years (22 → 27 → 29 columns). The loader handles this.
- Emoji characters in team names (trophy, flame icons) are stripped via regex in loading.

### Team Name Matching
- Team name mismatches: Add new mappings to `team_name_map.json` as discovered
- Fuzzy matching in `predict_matchup.py` handles: St./State, apostrophes, hyphens, substrings
- `build_training_set.py` uses Kaggle's spelling index for historical name resolution
- Mid-season conference realignment: Check conference affiliations per-season, not globally

### Local Environment
- Use a dedicated Python venv for NCAAM (separate from MLB or system Python)
- Pinned versions in `requirements.txt`: numpy==1.26.4, pandas==2.0.3, scikit-learn==1.3.2, xgboost==2.0.3, lightgbm==4.1.0, scipy==1.11.4, numbers-parser>=4.1.0
- Recommended venv location: `~/Desktop/NCAAM_venv` (avoid paths with spaces)
