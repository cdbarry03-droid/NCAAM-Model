# Bracket Pool Optimizer Workflow (v2 — Champion-First Architecture)

## Objective
Optimize a full 63-game bracket for standard bracket pools (ESPN, Yahoo, CBS) where scoring
is back-loaded: 10/20/40/80/160/320 per correct pick in R1 through Championship. The goal
is to maximize P(winning the pool), not just accuracy. This requires balancing model-based
probabilities with contrarian differentiation from the public.

## Why Champion-First?

ESPN scoring is 10/20/40/80/160/320. The champion alone (320 pts) is worth more than all
32 first-round games combined (32 × 10 = 320). Getting the Final Four and champion right
dominates everything else. The old v1 optimizer built forward (R1 → Championship), picking
upsets independently of who it needed to win the championship. The v2 architecture works
backwards: pick champion first, then build the bracket to support that pick.

## How It Works

1. **Compute championship probabilities** for all teams via 50K Monte Carlo tournament sims
2. **Rank champion candidates** by blended score: `(1-w) × P(champ) + w × (leverage + P(champ))`
   where leverage = `P(champ) × (P(champ) - public_champ%)` and w = contrarian weight
3. **For each champion candidate**, build a full bracket working backwards:
   - Champion is fixed → must win their region
   - Other 3 regional champions selected by model prob × contrarian value
   - Each region built from regional champ backwards to R1
   - Upsets sprinkled in early rounds for differentiation (based on risk profile)
4. **Monte Carlo evaluation**: simulate N tournaments, score each candidate bracket against
   a field of simulated public brackets, find the one that wins the pool most often

---

## Quick Start (Tournament Week)

Once the bracket is announced (Selection Sunday), run these steps in order.

### 1. Pull Fresh Ratings & Retrain

If you haven't already done this for your survivor pool, run:

```bash
# One-command option (recommended)
python3 tools/refresh_2026.py

# Or step by step:
python3 tools/torvik_scraper.py --year 2026 --all
python3 tools/kenpom_scraper.py --year 2026 --all
python3 tools/build_training_set.py --years 2008 2025
python3 tools/train_model.py --model all --backtest
```

If you already ran these steps for the survivor pool, skip ahead — the model and ratings are shared.

### 2. Create the Bracket File

Create `.tmp/survivor/bracket.json` with all 32 first-round matchups:

```json
{
  "round_1": [
    {"team_a": "Duke", "team_b": "Vermont", "seed_a": 1, "seed_b": 16, "region": "East"},
    {"team_a": "Michigan St.", "team_b": "Bryant", "seed_a": 8, "seed_b": 9, "region": "East"}
  ]
}
```

Team names must match Torvik/KenPom spelling (check `.tmp/torvik/ratings_2026.csv`).

Then generate win probabilities:

```bash
python3 tools/predict_matchup.py --bracket .tmp/survivor/bracket.json --year 2026
```

### 3. Get Public Pick Data

Go to Yahoo's bracket pick distribution page (usually live by Tuesday of tournament week):
`https://tournament.fantasysports.yahoo.com/mens-basketball-bracket/pickdistribution`

Create `.tmp/survivor/public_picks.json`:

```json
{
  "Duke": {"1": 0.35, "2": 0.25, "3": 0.18, "4": 0.12, "5": 0.08, "6": 0.05},
  "Houston": {"1": 0.32, "2": 0.22, "3": 0.15, "4": 0.10, "5": 0.06, "6": 0.03}
}
```

### 4. Generate Your Bracket

```bash
python3 tools/bracket_optimizer.py --pool-size 200 --sims 10000
```

Replace `200` with your actual pool size. The optimizer auto-selects a risk profile and tests
multiple champion candidates via Monte Carlo simulation.

---

## Risk Profiles (auto-selected by pool size)

| Profile | Pool Size | Champion Candidates | Contrarian Weight | Style |
|---------|-----------|--------------------:|------------------:|-------|
| Conservative | ≤50 | 2 | 20% | Near-chalk |
| Moderate | 50-200 | 4 | 35% | Balanced |
| Aggressive | 200-500 | 6 | 50% | Contrarian champion pick |
| Max | 500+ | 8 | 65% | Maximum differentiation |

Override with `--risk conservative|moderate|aggressive|max`.

```bash
# Force aggressive even for a 100-person pool
python3 tools/bracket_optimizer.py --pool-size 100 --risk aggressive

# Play it safe in a 300-person pool
python3 tools/bracket_optimizer.py --pool-size 300 --risk moderate
```

---

## Scoring Systems

Use `--scoring` to match your pool's system:

| System | Points by Round | Flag |
|--------|----------------|------|
| ESPN (default) | 10-20-40-80-160-320 | `--scoring espn` |
| Yahoo | 1-2-4-8-16-32 | `--scoring yahoo` |
| CBS | 1-2-4-8-16-32 | `--scoring cbs` |
| Upset bonus | 17 per correct pick (seed-based) | `--scoring upset` |

All of these are back-loaded, so the champion-first approach applies regardless. The relative
weights differ slightly — ESPN's doubling makes the champion even more dominant than Yahoo's.

---

## Upset Selection

Upsets are selected by **upset value** = `P(underdog wins) × P(public picks favorite)`.
The upset_aggression threshold scales with risk profile. In the champion's path, no upsets
are picked (the champion must win every round). Upsets concentrate in the other regions'
early rounds where they provide differentiation without undermining late-round picks.

---

## Required Inputs

| Input | Source | Location |
|-------|--------|----------|
| Model predictions | `predict_matchup.py` | `.tmp/predictions/bracket_2026.csv` |
| Bracket structure | Manual or bracketology | `.tmp/survivor/bracket.json` |
| Public pick percentages | ESPN/Yahoo | `.tmp/survivor/public_picks.json` |
| Trained model | `train_model.py` | `.tmp/models/stack_calibrated.pkl` |

**Important:** The optimizer needs `public_picks.json` for contrarian value to be meaningful.
Without it, all champion candidates have similar leverage and the optimizer effectively picks
by model probability alone. Get public pick data from ESPN/Yahoo as soon as it's available.

---

## All Commands

```bash
# Auto-calibrate risk based on pool size (recommended)
python tools/bracket_optimizer.py --pool-size 200 --sims 10000

# Override risk level
python tools/bracket_optimizer.py --pool-size 200 --risk aggressive

# Chalk baseline (useful for comparison)
python tools/bracket_optimizer.py --strategy chalk

# Regional pool bias (local team over-picked)
python tools/bracket_optimizer.py --pool-size 200 --pub-boost "Iowa St.:2.0"

# Yahoo scoring instead of ESPN
python tools/bracket_optimizer.py --pool-size 200 --scoring yahoo
```

---

## Output Format

**Output files:**
- `.tmp/brackets/optimal_bracket.json` — full 63-game bracket
- `.tmp/brackets/bracket_summary.txt` — human-readable summary with champion, F4, upsets

```
=== Bracket Optimizer — Champion-First (v2) ===

Pool Size: 200 | Risk: Moderate | Sims: 10,000
Champion Candidates Evaluated: 4

Champion: Houston (P=12.3%, Public=15.8%, Leverage=+0.038)

BRACKET:
  Champion: Houston
  Final Four: Houston, Duke, Florida, Auburn
  Elite 8: Houston, Tennessee, Duke, Purdue, Florida, Texas A&M, Auburn, St. Mary's

  R1 Upsets (4):
    (10) Colorado St. over (7) Clemson — upset value 0.084
    (11) Drake over (6) BYU — upset value 0.071
    ...

Monte Carlo Results:
  P(win pool): 3.8% (vs 0.5% baseline)
  Expected rank: 14th / 200
```

---

## Key Concepts

**Pool size is everything.** In a 25-person pool, chalk can win — you don't need upsets. In a
500-person pool, chalk has essentially 0% win rate because too many people have similar brackets.
The optimizer handles this automatically.

**Upsets are investments, not gambles.** Every upset pick lowers your expected score but increases
your expected *payout*. The optimizer only picks upsets where the model gives the underdog a real
chance (≥25-35% depending on risk level) and the public is heavily on the favorite.

**The champion pick matters most.** Getting the champion right is worth 320 points in ESPN
scoring — more than the entire first round combined. The v2 architecture ensures this is
optimized first, then builds the rest of the bracket around it.

---

## File Reference

| File | Purpose |
|---|---|
| `tools/bracket_optimizer.py` | Champion-first bracket optimizer (v2) |
| `tools/predict_matchup.py` | Predict any matchup using trained model |
| `tools/train_model.py` | Train the win probability model |
| `tools/refresh_2026.py` | One-command data refresh pipeline |
| `.tmp/brackets/optimal_bracket.json` | Best bracket from optimizer |
| `.tmp/brackets/bracket_summary.txt` | Human-readable bracket summary |
| `.tmp/survivor/bracket.json` | Tournament bracket structure (shared with survivor) |
| `.tmp/survivor/matchup_probs.json` | Win probabilities (shared with survivor) |
| `.tmp/survivor/public_picks.json` | Public pick distribution (shared with survivor) |
| `workflows/win_probability_model.md` | Full design doc for the model |

---

## Troubleshooting

**"No trained model found"** — Run `python3 tools/train_model.py --model all` first.

**Team name not matching** — Check `.tmp/torvik/ratings_2026.csv` for the exact spelling.
Common issues: "St. Mary's" vs "Saint Mary's", "UConn" vs "Connecticut".

**Model gives weird probabilities** — Check that 2026 ratings are fresh. Run
`python3 tools/torvik_scraper.py` and `python3 tools/kenpom_scraper.py` to pull the latest.

**Chalk winning at 0.0%** — This is expected in large pools (200+). It means you need upsets
to differentiate. The optimizer handles this automatically.

**Want to change risk after seeing results** — Just re-run with `--risk <level>`. The
optimizer is fast enough to iterate.

---

## Edge Cases & Lessons Learned

### General
- If public pick data is unavailable, the optimizer degrades gracefully to model-probability-only
  selection. This is still better than chalk but loses the contrarian edge.
- Regional pool bias (`--pub-boost`) should be used when you know your pool skews toward a
  local team. Example: an Iowa State fan pool will over-pick Iowa State, creating contrarian
  value in picking against them.
- Chalk strategy (`--strategy chalk`) is useful as a comparison baseline, not as a submission
  strategy. In pools of 100+ people, chalk almost never wins.
- The optimizer works on any scoring system that's back-loaded. If the pool uses non-ESPN
  scoring, the champion-first approach is still valid as long as late-round picks are worth
  more than early-round picks.

### From Testing
- 50K MC sims for championship probs is sufficient — variance stabilizes well below that.
  The tournament-level sims for bracket evaluation (controlled by `--sims`) can be lower
  (10K is a good balance of speed and accuracy).
- With 4 champion candidates (moderate profile), the optimizer typically evaluates 4 complete
  brackets. Each bracket sim takes ~2 seconds per 1K sims, so total runtime is about 80-120
  seconds for 10K sims.
