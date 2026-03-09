# Win Probability Model Workflow

## Objective
Build a calibrated win probability model for any NCAAM tournament matchup. This model
is the foundation for both bracket predictions and survivor pool optimization.

The goal is NOT to beat sportsbook lines. It's to produce better-calibrated probabilities
than the average bracket-picking public, who overweight brand names, seeding, and recency.

## Architecture

### Model Stack

**Baseline: Logistic Regression**
- Input: Ensemble efficiency margin (avg of Torvik AdjEM + KenPom AdjEM)
- Output: Win probability
- Purpose: Sanity check. If the full model can't beat this, it's overfitting.
- Expected accuracy: ~74% on historical tournament games
- Implementation: `ScaledLogisticRegression` wrapper (handles sample_weight routing)

**Primary: Stacking Ensemble (XGBoost + LightGBM + Logistic Regression)**
- Architecture: `sklearn.ensemble.StackingClassifier` with `LogisticRegression` meta-learner
- Base estimators:
  - XGBoost: max_depth=4, learning_rate=0.05, n_estimators=1000, gamma=1.0, early_stopping_rounds=50
  - LightGBM: max_depth=4, learning_rate=0.05, n_estimators=1000, min_child_samples=20
  - ScaledLogisticRegression: C=1.0, max_iter=1000 (wrapper class that routes sample_weight correctly)
- Training: All available historical data (2008-2025), weighted by time decay
- Time decay: `sample_weight = e^(-λ * years_ago)`, λ=0.15 default (tuned via walk-forward CV)
- Current best performance: +20.8% log-loss improvement over logistic baseline, 13/13 backtest seasons won

**Calibration Layer: Sigmoid vs Isotonic Regression (Recent-Only)**
- Both sigmoid (Platt) and isotonic calibration are fitted
- The one with the lower Brier score on held-out data is selected
- **Recent-only calibration (cal≥2019):** Calibration is fitted using only 2019+ data to
  address post-portal/NIL era shifts. The full model trains on all years (2008-2025) to
  learn general patterns, but the calibration layer only sees recent seasons so it doesn't
  get thrown off by pre-portal overconfidence. This was the single biggest improvement —
  cut 2023-2025 underperformance from -21.8% to -2.2%.
- CLI: `--cal-recent 2019` (default), `--cal-recent 0` to disable

### Techniques Ported from MLB Model
These were adapted from the MLB algorithm project's stacking ensemble:
1. **ScaledLogisticRegression wrapper** — routes `sample_weight` through sklearn's StackingClassifier
2. **Stacking architecture** — meta-learner naturally hedges between base models, preventing overfitting
3. **gamma=1.0 regularization** — prevents small-sample overfitting on tournament data (~130 games/year)
4. **Sigmoid vs isotonic comparison by Brier score** — auto-selects best calibration
5. **ECE (Expected Calibration Error)** as first-class metric
6. **Early stopping** with n_estimators=1000 ceiling — prevents overtraining
7. **Finer decay lambda grid** — [0, 0.03, 0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30]

### Feature Set (38 features)

**Core Efficiency (highest signal)**
- `em_delta` — difference in ensemble EM between the two teams (primary feature)
- `team_ensemble_em` / `opp_ensemble_em` — avg of Torvik + KenPom efficiency margins
- `team_adjoe` / `team_adjde` / `opp_adjoe` / `opp_adjde` — Torvik raw efficiencies
- `team_barthag` / `opp_barthag` — Torvik win probability metric

**KenPom Features**
- `team_kp_adjoe` / `team_kp_adjde` / `opp_kp_adjoe` / `opp_kp_adjde` — KenPom efficiencies
- `team_kp_tempo` / `opp_kp_tempo` — KenPom adjusted tempo
- `team_kp_avg_hgt` / `opp_kp_avg_hgt` — average height
- `team_kp_experience` / `opp_kp_experience` — team experience

**Tempo & Style**
- `team_adjt` / `opp_adjt` — adjusted tempo
- `tempo_delta` — tempo difference (mismatches create variance)

**Schedule Strength & Record Quality**
- `team_sos` / `opp_sos` — strength of schedule
- `team_wab` / `opp_wab` — wins above bubble (Torvik)

**Tournament-Specific**
- `team_seed` / `opp_seed` — tournament seeds
- `seed_delta` — seed difference
- `round` — tournament round number

**Evan Miya BPR (Player-Based Ratings)**
- `team_obpr` / `opp_obpr` — offensive Bayesian Performance Rating
- `team_dbpr` / `opp_dbpr` — defensive Bayesian Performance Rating
- `team_bpr` / `opp_bpr` — overall BPR (core metric)
- `team_opp_adjust` / `opp_opp_adjust` — opponent strength adjustment
- Coverage: 100% for 2010-2025, 0% for 2008-2009 (data not available before 2010)
- **Key insight:** BPR is player-based, making it better than team-level metrics in the
  post-transfer-portal era. Adding BPR took the model from 10/13 to 13/13 backtest wins.

**AP Poll Features (tested, NOT in production model)**
- `team_ap_preseason` / `opp_ap_preseason` — preseason AP rank (1-25, NaN if unranked)
- `team_ap_week6_top12` / `opp_ap_week6_top12` — binary flag (1 if ranked ≤12 in week 6)
- Data is in the training CSV and pipeline but NOT included in ENSEMBLE_FEATURES.
- **Why excluded:** Testing showed AP poll features are redundant with seeds + efficiency
  ratings. Adding them slightly hurt performance (13/13 → 12/13 wins, +20.8% → +19.3%).
  The model already captures AP-level information through seed_delta, em_delta, and barthag.

### Training Data Structure

Each row is a single tournament game from the perspective of one team:
```
season | team | opp | team_seed | opp_seed | em_delta | ... | result (1=win, 0=loss)
```

**Data scope:** 2008-2025 tournament games. 2,258 rows (1,129 games × 2 perspectives).
Coverage: 99.2% EM, 99.4% KenPom, 88.7% Evan Miya BPR (100% for 2010-2025).

**Important:** Training uses ONLY tournament games, not regular season. Regular season data
computes the features (efficiency ratings), but the training target is tournament outcomes.

### Time Decay Tuning

The decay parameter λ controls how much to discount older seasons:
- λ = 0: All seasons weighted equally
- λ = 0.05: A season 5 years ago gets weight 0.78
- λ = 0.10: A season 5 years ago gets weight 0.61
- λ = 0.15: A season 5 years ago gets weight 0.47 ← current default
- λ = 0.20: A season 5 years ago gets weight 0.37

**Tuning approach:** Walk-forward grid search. For each λ, train on all years before
holdout year, predict holdout, iterate through all years. Pick λ that minimizes average
log-loss. Default is λ=0.15 (heavier decay for post-portal era).

**Note:** The tuner may select a different λ each time based on current data. The default
of 0.15 can be overridden with `--decay 0.20` or by letting the tuner pick (`--model all`).

### Recent-Only Calibration (cal≥2019)

**Problem:** The model trained on all data (2008-2025) was losing to the logistic baseline
in 2023, 2024, and 2025 — three consecutive years of underperformance. Root cause: the
calibration layer was trained on 15+ years of pre-portal data where the model's confidence
patterns were different. Post-NIL/transfer-portal (2021+), the sport changed enough that
old calibration patterns caused systematic overconfidence.

**Solution:** Train the full model on all years (to learn general patterns), but fit the
calibration layer on 2019+ data only. This gives the calibrator ~6 seasons of "modern" data.

**Impact:**
- Before: 2023 = -36.7%, 2024 = -17.6%, 2025 = -11.1% (vs baseline)
- After cal≥2019: 2023 = -0.9%, 2024 = -2.2%, 2025 = -3.1%
- After cal≥2019 + Evan Miya BPR: 2023 = +2.9%, 2024 = +1.5%, 2025 = +4.2% (all winning)

**Implementation:** `train_model.py` has `--cal-recent YEAR` flag (default: 2019). Set to
0 to use all data (old behavior). The backtest header shows "cal≥2019" when active.

### Evaluation Metrics

**Primary: Log-loss (cross-entropy)**
- Measures probability calibration, not just accuracy
- Stack beats logistic baseline by +20.8% average log-loss, 13/13 holdout seasons won

**Secondary: Brier score**
- Used to select between sigmoid and isotonic calibration

**ECE (Expected Calibration Error)**
- Bins predictions into deciles, measures average gap between predicted and actual win rate
- Current model: 8/9 bins within 3% of perfect calibration

**Tertiary: Accuracy**
- Stack: ~82.2%, Baseline: ~74.1%
- Useful for sanity checking but NOT the optimization target

## Pipeline Steps

### Step 1: Build Training Set
**Tool:** `tools/build_training_set.py --years 2008 2025`
**Input:** Kaggle tournament results + Torvik/KenPom/Evan Miya ratings + AP polls from `.tmp/`
**Output:** `.tmp/training/tournament_training.csv`

Data sources loaded by this step:
- Kaggle game results and seeds
- Torvik ratings (`.tmp/torvik/ratings_YYYY.csv`)
- KenPom efficiency + height (`.tmp/kenpom/efficiency_YYYY.csv`, `height_YYYY.csv`)
- Evan Miya BPR (`.tmp/evanmiya/team_ratings_YYYY.csv`) — 2010-2026
- AP Polls (`.tmp/ap_polls/ap_preseason_YYYY.csv`, `ap_week6_YYYY.csv`) — 2008-2026

### Step 2: Train Everything (Recommended)
**Tool:** `tools/train_model.py --model all --backtest`
**What it does:**
1. Tunes decay parameter λ via walk-forward CV
2. Trains logistic baseline with best λ
3. Trains stacking ensemble (XGB + LGB + LR) with best λ
4. Compares sigmoid vs isotonic calibration (on 2019+ data), picks winner
5. Runs full walk-forward backtest comparing stack vs baseline
**Output:**
- `.tmp/models/logistic_baseline.pkl`
- `.tmp/models/stack_primary.pkl`
- `.tmp/models/stack_calibrated.pkl` (← this is the one to use)
- `.tmp/models/tuned_params.json`
- `.tmp/evaluation/backtest_results.csv`
- `.tmp/evaluation/backtest_predictions.csv`

**CLI flags:**
- `--decay 0.15` — override λ (default: tuner picks)
- `--cal-recent 2019` — calibrate on 2019+ only (default)
- `--cal-recent 0` — calibrate on all data (old behavior)
- `--model logistic` — baseline only
- `--model stack` — stacking ensemble only
- `--tune-decay` — tune λ only

### Step 3: Predict Matchups
**Tool:** `tools/predict_matchup.py`
**Usage:**
```bash
# Single matchup
python3 tools/predict_matchup.py "Duke" "Houston" --seed-a 1 --seed-b 4

# All R1 matchups from bracket
python3 tools/predict_matchup.py --bracket .tmp/survivor/bracket.json

# Devig sportsbook lines
python3 tools/predict_matchup.py --from-lines -350 280
```
**Output:** Win probability or `.tmp/predictions/bracket_YYYY.csv`

**Important:** `predict_matchup.py` loads Torvik + KenPom + Evan Miya BPR ratings for the
prediction year. All 38 features are populated when generating predictions. If Evan Miya
data is missing for the prediction year, those 8 features will be NaN (model handles this
gracefully but predictions will be less accurate).

### Step 4: Refresh All Data (Selection Sunday)
**Tool:** `tools/refresh_2026.py`
**What it does:**
1. Scrapes Torvik + KenPom + AP polls for 2026
2. Rebuilds training set (2008-2025)
3. Retrains model with backtest
4. Generates bracket predictions (if bracket.json exists)

**CLI flags:**
- `--skip-scrape` — use existing data, just rebuild/retrain
- `--scrape-only` — only scrape, don't retrain
- `--predict-only` — just generate predictions (model must exist)

## Error Handling
- If KenPom data is missing, fall back to Torvik-only efficiency margin
- If Evan Miya data is missing, BPR features will be NaN (model trained to handle this)
- If a team has no ratings, `build_matchup_features()` fills NaN with 0 for stack, median for baseline
- If `stack_calibrated.pkl` is missing, `load_model()` falls back to `logistic_baseline.pkl`
- **Pickle deserialization:** `predict_matchup.py` dynamically registers `ScaledLogisticRegression`
  on `__main__` before unpickling, since pickle looks up classes in `__main__` when they were
  defined there during training

## Edge Cases & Lessons Learned

### Architecture Decisions
- **XGBoost alone loses to logistic baseline** — standalone XGBoost was -4.1% log-loss vs baseline.
  The stacking ensemble fixes this: meta-learner hedges between models, gamma=1.0 regularization
  prevents overfitting on ~130 tournament games per year.
- **Isotonic calibration wins over sigmoid** — likely because the calibration curve is non-linear
  (model is overconfident in the 70-90% range).

### Post-Portal Era Fix (2023-2025)
- **Problem:** Three consecutive years (2023-2025) losing to baseline. Caused by transfer
  portal + NIL changing the sport. Pre-portal calibration data made the model overconfident.
- **Solution 1 — Recent-only calibration (cal≥2019):** Cut the penalty from -21.8% to -2.2%.
  Train on all years, calibrate on recent only.
- **Solution 2 — Evan Miya BPR:** Player-based ratings (BPR) capture roster turnover better
  than team-level metrics. Adding BPR completed the fix: 13/13 seasons now winning.
- **Combined effect:** 2023 went from -36.7% to +2.9%, 2024 from -17.6% to +1.5%, 2025
  from -11.1% to +4.2%.

### Experiment Results (experiment_recent_years.py)
- Tested 4 λ values × 5 calibration configs. Winner: cal_2019+ with λ=0.15.
- Pure time-decay increase (λ=0.30) helped but wasn't sufficient on its own.
- Recent-only calibration was the key insight — much more effective than heavier decay.

### AP Poll Features
- Tested preseason AP rank (numeric) and week 6 AP top-12 flag (binary).
- AP poll scraper built and working (`tools/ap_poll_scraper.py`) — scrapes from
  Sports Reference. ESPN API doesn't support historical weekly polls.
- **Result:** Features are redundant with seed + efficiency data. Model slightly worse
  with AP polls (12/13 vs 13/13 wins). Not included in production ENSEMBLE_FEATURES.
- Data remains in pipeline and training CSV for future experimentation.

### General
- **COVID year (2020):** No tournament. Exclude from training.
- **First Four games:** Include in training — they're tournament games.
- **Team name matching:** `fuzzy_match()` in predict_matchup.py handles common variations
  (St./State, apostrophes, hyphens). Check `.tmp/torvik/ratings_YYYY.csv` for exact names.
- **Torvik CSV parsing bug (fixed):** Header had 45 fields, data had 44. This caused Torvik
  features to be 18% populated instead of 99.6%. Fixed by detecting and correcting the
  column offset in the scraper. Always verify feature coverage after rebuilding.
- **Local environment isolation:** Use a dedicated venv for NCAAM (separate from MLB or
  system Python). Pinned versions in `requirements.txt`:
  numpy==1.26.4, pandas==2.0.3, scikit-learn==1.3.2, xgboost==2.0.3, lightgbm==4.1.0
- **Evan Miya .numbers files:** Data is downloaded as Apple .numbers files. Converted to CSV
  using `numbers-parser` library. Column structure varies by year (22 cols 2010-2022, 27 cols
  2023-2025, 29 cols 2026). Some team names include emoji characters — these are stripped
  during loading.
