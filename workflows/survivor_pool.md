# Survivor Pool Optimizer Workflow

## Objective
Maximize expected value of each pick in a March Madness survivor pool where:
- You pick one team to win each round
- You can't reuse a team
- If your team loses, you're eliminated (single elimination)
- You can't see other players' picks until each round's first game tips off
- Goal: outlast the field, not just survive each round

## The Core Insight

The naive strategy is "pick the biggest favorite available." That's wrong for two reasons:

1. **Waste problem:** If there's a 97% favorite and a 94% favorite in the same round, the
   public will flock to the 97% team. If both win, you gain no edge. You've burned a premium
   team for zero differentiation. The 94% team — with fewer people on it — gives you almost
   the same safety with much better future option value.

2. **Correlation problem:** If 60% of the pool picks the same team and that team wins, nothing
   changes. But if they lose, 60% of the pool dies instantly and your survival odds skyrocket.
   Picks that are moderately safe but contrarian are often higher EV than the consensus lock.

The optimal strategy balances three factors:
- **Safety:** How likely is this team to win? (from win probability model)
- **Leverage:** What fraction of the remaining field is on this team? Less popular = more leverage.
- **Future value:** How much will I need this team in later rounds? Don't burn a top-4 team in Round 1.

**When in doubt, trust the model over your gut.** The stacking ensemble was trained on 17 years
of tournament data with time-decay weighting. It knows that 12-seeds beat 5-seeds 35% of the time
and that EM delta is the single best predictor of tournament outcomes. Your gut overweights brand
names and recent memory — which is exactly what the public does, and exactly what creates your edge.

---

## Quick Start (Tournament Week)

Once the bracket is announced (Selection Sunday), run these steps in order.

### 1. Pull Fresh Ratings & Retrain

```bash
# One-command option (recommended)
python3 tools/refresh_2026.py

# Or step by step:
python3 tools/torvik_scraper.py --year 2026 --all
python3 tools/kenpom_scraper.py --year 2026 --all
python3 tools/build_training_set.py --years 2008 2025
python3 tools/train_model.py --model all --backtest
```

Verify 2026 files exist:
```bash
ls .tmp/torvik/ratings_2026.csv
ls .tmp/kenpom/efficiency_2026.csv
```

Check the backtest output — the stack should beat the logistic baseline on average log-loss.
If it doesn't, fall back to the logistic baseline for predictions.

### 2. Create the Bracket File

Create `.tmp/survivor/bracket.json` with the actual tournament matchups:

```json
{
  "round_1": [
    {"team_a": "Duke", "team_b": "Vermont", "seed_a": 1, "seed_b": 16, "region": "East"},
    {"team_a": "Michigan St.", "team_b": "Bryant", "seed_a": 8, "seed_b": 9, "region": "East"}
  ]
}
```

Include all 32 first-round matchups. Team names must match Torvik/KenPom spelling (check
`.tmp/torvik/ratings_2026.csv` for exact names).

### 3. Generate Predictions

```bash
python3 tools/predict_matchup.py --bracket .tmp/survivor/bracket.json --year 2026
```

**Better option for deep-round probabilities:** If sportsbooks have published "To Make Sweet 16"
or "To Win Championship" futures, use those instead of seed-based decay. Futures capture path
dependencies that single-game models miss. Format them in `.tmp/survivor/sportsbook_lines.csv`:

```csv
team,R1,R2,R3,R4,R5,R6
Duke,0.97,0.85,0.65,0.45,0.30,0.18
Houston,0.95,0.82,0.60,0.40,0.25,0.15
```

### 4. Get Public Pick Data

Go to Yahoo's bracket pick distribution page (usually live by Tuesday of tournament week):
`https://tournament.fantasysports.yahoo.com/mens-basketball-bracket/pickdistribution`

Create `.tmp/survivor/public_picks.json`:

```json
{
  "Duke": {"1": 0.35, "2": 0.25, "3": 0.18, "4": 0.12, "5": 0.08, "6": 0.05},
  "Houston": {"1": 0.32, "2": 0.22, "3": 0.15, "4": 0.10, "5": 0.06, "6": 0.03}
}
```

Round 1 percentages are the most important. For later rounds, use Yahoo's "advancing past round N"
percentages if available, otherwise scale R1 down by ~70% per round. ESPN is also useful but Yahoo
had more granular round-by-round data.

### 5. Initialize Your Pool

```bash
python3 tools/survivor_optimizer.py init --pool-size 500 --buy-in 20 --name "2026 Office Pool"
```

Replace `500` and `20` with your actual pool size and buy-in.

### 6. Get Your Pick

```bash
# Single entry
python3 tools/survivor_optimizer.py optimize --round 1

# Multi-entry (5 entries in same pool)
python3 tools/survivor_optimizer.py optimize --round 1 --entries 5
```

---

## Probability Sources

### Primary: Win Probability Model
The `win_probability_model` workflow produces calibrated P(win) for every possible matchup.
This is the preferred source once the model is trained and validated.

### Alternative: Sportsbook Implied Odds (Devigged)
Sportsbook moneylines (e.g., MGM, DraftKings) converted to implied probabilities. These are
a strong starting point and were the primary source in the 2025 model.

**Conversion formula:**
```
If line < 0: implied_odds = (-line) / ((-line) + 100)
If line > 0: implied_odds = 100 / (line + 100)
```

**Important: Remove the vig.** Raw implied odds from both sides of a line sum to >100%.
To devig, normalize: `true_prob = implied_odds / sum(both_sides_implied)`. Books shade
lines toward the public, so devigging slightly favors underdogs — which is actually what
we want for upset detection.

For round-by-round advancement probabilities, use futures (e.g., "To Make Sweet 16" odds)
rather than computing them from game-by-game lines, since futures capture path dependencies.

### Public Pick Distribution (Estimated)
Since picks are hidden until tip-off, we need to estimate what the pool will do.

**Method 1: Yahoo/ESPN bracket pick percentages**
Yahoo publishes what % of brackets have each team advancing past each round. ESPN does
the same. These are strong proxies for casual survivor pool behavior — most people pick
similarly to how they fill brackets. Both sources should be pulled and averaged.

**Method 2: Seed-based heuristic**
Historical data on how the public picks by seed. Use as a fallback when bracket data
isn't available yet (pre-tournament).

**Method 3: Manual input**
If you have intel on your specific pool (friends who always pick Duke, contrarians who
love 12-seeds, etc.), enter manual adjustments.

---

## Analytical Framework

The model operates in two modes depending on the tournament stage.

### Mode 1: Early Rounds (Pre-Tournament through Sweet 16)
Use the **leverage + future value** scoring system. Many games, many opponents, the
pool is large enough that individual opponent tracking doesn't matter.

### Mode 2: Late Rounds (Elite 8 onward)
Switch to **scenario enumeration** with full opponent inventory tracking. The pool is
small enough to model every surviving opponent and their remaining team options.

---

## Mode 1: Leverage Scoring (Early Rounds)

### Leverage Formula
For each team in each round, compute:

```
leverage = (model_odds - public_pct) × model_odds
```

This captures two things at once:
- The gap between your model and the public (the edge)
- Weighted by the probability the team actually wins (so high-edge longshots don't dominate)

Positive leverage means the public is undervaluing the team. Negative leverage means the
public is overvaluing them — these are teams where you gain by NOT picking them and
letting the public ride them.

### Round-Weighted Expected Points (ePoints)
Scale leverage by round importance. Later rounds are worth more because:
- Fewer opponents remain, so each elimination is more valuable
- The teams available in late rounds are scarcer commodities

```
ePoints_R1 = leverage_R1 × 10
ePoints_R2 = leverage_R2 × 20
ePoints_R3 = leverage_R3 × 40
ePoints_R4 = leverage_R4 × 80
ePoints_R5 = leverage_R5 × 160
ePoints_R6 = leverage_R6 × 320
```

The doubling reflects that each round halves the remaining field. A correct contrarian
pick in the Elite 8 is worth 8x a correct contrarian pick in the Round of 64.

### Survivor Future Value
For each team, compute the opportunity cost of using them in round R vs saving them:

```
Survivor_R1 = 2×P(R1) - P(R2) - P(R3) - P(R4) - P(R5) - P(Champ)
Survivor_R2 = 2×P(R2) - P(R3) - P(R4) - P(R5) - P(Champ)
Survivor_R3 = 2×P(R3) - P(R4) - P(R5) - P(Champ)
Survivor_R4 = P(R4) - P(R5) - P(Champ)
Survivor_R5 = P(R5) - P(Champ)
Survivor_R6 = P(Champ)
```

**Interpretation:** A high Survivor_R1 value means the team is strong enough to win
Round 1 but drops off sharply in later rounds — making them a good early pick since
you're not sacrificing much future value. A low Survivor_R1 but high Survivor_R4
means save this team for later.

The `2×P(current)` term in the formula means "the value of winning this round" while
the subtracted terms represent "the value you lose by not having this team available
in future rounds."

### Combined Scoring
For each candidate pick in a given round:

```
score = α × safety + β × leverage + γ × future_value
```

Where α, β, γ are weights that shift across rounds:
- Early rounds: β (leverage) and γ (future value) weighted higher
- Late rounds: α (safety) weighted higher, switch to Mode 2

---

## Mode 2: Scenario Enumeration (Late Rounds)

When the pool is small (roughly ≤30 opponents alive, typically Elite 8 onward), switch
from aggregate scoring to full scenario analysis.

### Opponent Inventory Tracking
Track every surviving opponent's complete pick history and remaining team inventory:

```
Opponent | R1 Pick    | R2 Pick   | R3 Pick   | R4 Pick | Teams Left | Status
---------|------------|-----------|-----------|---------|------------|-------
Player1  | Tennessee  | Houston   | Florida   | ???     | 2          | ALIVE
Player2  | Alabama    | Florida   | Houston   | ???     | 2          | ALIVE
Player3  | Houston    | Purdue    | Alabama   | ???     | 2          | ALIVE
```

### Championship Path Enumeration
Enumerate every possible path to the championship (which teams make each round):

```
Scenario         | P(scenario) | Opponents who can survive | My options
-----------------|-------------|---------------------------|----------
Duke/Florida     | 25.0%       | 176 available             | Duke or Florida
Duke/Auburn      | 19.2%       | 99 available              | Duke or Auburn
Houston/Florida  | 10.5%       | 114 available             | Houston or Florida
Houston/Auburn   | 7.1%        | 62 available              | Houston or Auburn
```

### Decision Matrix
For each possible pick sequence across remaining rounds:

```
My Pick Sequence     | P(survive all) | E[opponents left] | P(top N)
---------------------|----------------|-------------------|----------
Duke/Houston>Florida | 34.4%          | 95.4              | 2.6-3.3%
Florida>Houston      | 10.5%          | 27.8              | 2.8-3.3%
Florida>Duke         | 15.6%          | 74.5              | 1.6-1.8%
```

The "conditional" picks (e.g., "Duke/Houston>Florida" meaning pick Duke in R5, then
Houston if Florida is the opponent, or Florida if Houston is the opponent) are important
because your R2 pick depends on which teams advance.

### EV Calculation for Late Rounds
For each pick option, the true EV accounts for:

```
EV = P(survive all remaining rounds) × (prize / expected_survivors)
```

Where `expected_survivors` is derived from simulating all opponents' optimal play given
their remaining inventories. A pick that gives you 34% survival with 95 opponents left
might be worse than 10% survival with only 28 opponents left — because in the second
scenario, fewer people can possibly beat you.

### Opponent Pick Prediction (Hidden Picks)
Since you can't see picks until games start, predict opponent behavior:

1. **Inventory-constrained opponents** — If an opponent has only 1 team left, they MUST
   pick that team. These are "forced" picks and are known with certainty.
2. **Multi-option opponents** — Estimate which team they'll pick based on public
   tendencies (higher seed preference, name brand bias).
3. **"Available" vs "Forced" counts** — Track how many opponents have flexibility vs
   how many are locked into a specific pick. Forced picks are free information.

---

## Multi-Entry Survivor Diversification

For pools where you have multiple entries (e.g., 5 entries in a 500-person pool), use the
`--entries N` flag to generate diversified picks. Each entry is individually strong but
picks a different team, maximizing P(at least one entry survives).

**Tool:** `tools/survivor_optimizer.py optimize --round 1 --entries 5`

### How It Works
The diversification logic applies a penalty (0.15 per prior use) to teams already picked
by earlier entries:
- Entry 1 picks the overall best team (by combined score)
- Entry 2 picks the best team that isn't Entry 1's pick (penalized, not excluded — if
  nothing else is close, it could still duplicate)
- Entries 3-5 continue spreading across different outcomes

### Output
Shows per-entry pick, individual stats (P(Win), Public%, Leverage, Score), coverage
analysis (unique teams), and P(at least 1 entry survives) computed as
`1 - Π(1 - p_i)` when all picks are different.

### When to Use
- Early rounds (R1-R3) where the pool is large and diversification matters most
- Late rounds (R4-R6) still use single-entry scenario enumeration since the pool is
  small enough that diversification is less impactful

---

## Between Rounds

After each round completes, update the pool state and optimize the next round.

### Update Pool State

```bash
python3 tools/survivor_optimizer.py update \
  --round 1 \
  --my-pick "Vanderbilt" \
  --result win \
  --eliminated 85
```

- `--my-pick`: the team you picked
- `--result`: `win` or `loss` (if loss, the pool is over for you)
- `--eliminated`: how many pool players got eliminated this round (ask your pool admin or estimate)

### Optimize Next Round

```bash
python3 tools/survivor_optimizer.py optimize --round 2
```

The optimizer automatically excludes teams you've already used.

### Refresh Probabilities Between Rounds

After each round, the bracket is updated with actual results. Re-generate `matchup_probs.json`
with the new matchups. The model predicts based on ratings, not bracket position, so you just
need to update which teams are playing each other.

---

## Late Rounds (Elite 8 Onward) — Detailed Procedure

When the pool is down to ~30 players or fewer, switch to scenario enumeration.

### Enter Opponent Data

After Round 3's games tip off, your pool reveals everyone's picks. Record them in a CSV:

```csv
player_id,status,R1,R2,R3,teams_remaining
player_1,ALIVE,Tennessee,Houston,Florida,"Auburn,Duke"
player_2,ALIVE,Alabama,Florida,Houston,"Duke,Tennessee"
player_3,DEAD,Houston,,,
```

- `teams_remaining`: comma-separated list of teams this opponent hasn't used yet that are
  still alive in the tournament
- Players marked DEAD are eliminated

Load it:

```bash
python3 tools/survivor_optimizer.py opponents --file .tmp/survivor/opponent_data.csv
```

### Run Scenario Analysis

```bash
python3 tools/survivor_optimizer.py scenarios --round 4
```

This enumerates every valid pick sequence across the remaining rounds, accounting for the
no-reuse constraint. It shows survival probability, expected opponents remaining, and dollar
EV for each sequence.

Pay special attention to **forced picks** — opponents with only one viable team left. These
are free information. If 8 opponents are forced to pick Duke and Duke loses, that's 8 instant
eliminations regardless of what you do.

---

## Pipeline Steps (Reference)

### Step 1: Load Win Probabilities
**Tool:** `tools/survivor_optimizer.py --load-probs`
**Input:** `.tmp/predictions/tournament_2027.csv` OR manual entry of sportsbook lines
**Output:** Win probability lookup table for all matchups

### Step 2: Load Public Pick Data
**Tool:** `tools/survivor_optimizer.py --load-public`
**Input:** Yahoo bracket percentages (scraped or manual), ESPN bracket percentages
**Source:** `https://tournament.fantasysports.yahoo.com/mens-basketball-bracket/pickdistribution`
**Output:** `.tmp/survivor/public_picks.json`

### Step 3: Compute Leverage & Future Value (Mode 1)
**Tool:** `tools/survivor_optimizer.py --score --round N`
**Output:** `.tmp/survivor/scores_round_N.csv` with columns:
  Team | P(Win) | Public% | Leverage | ePoints | Survivor_R1..R6 | Combined Score

### Step 4: Configure Pool State
**Tool:** `tools/survivor_optimizer.py --config`
**Input:** Pool size, players remaining, used teams, opponent inventories (if known)
**Source:** `.tmp/survivor/pool_state.json`

### Step 5: Run Optimizer
**Tool:** `tools/survivor_optimizer.py --optimize --round N`
- Rounds 1-3: Mode 1 (leverage scoring)
- Rounds 4-6: Mode 2 (scenario enumeration + Monte Carlo)
**Output:** `.tmp/survivor/recommendations_round_N.csv`

### Step 6: (After round completes) Update State
**Tool:** `tools/survivor_optimizer.py --update`
**Input:** My pick, game results, opponent eliminations
**Updates:** Pool state file, used teams, advances to next round

### Step 7: (Late rounds) Enter Opponent Data
**Tool:** `tools/survivor_optimizer.py --opponents`
**Input:** Opponent pick histories (revealed after each round starts)
**Output:** Updated opponent inventories, forced pick analysis

---

## Configuration File Format

Save pool state between rounds in `.tmp/survivor/pool_state.json`:
```json
{
  "pool_name": "Office Pool 2027",
  "pool_size": 252,
  "buy_in": 20,
  "payout_structure": {"1st": 3500, "2nd": 1000, "3rd": 500},
  "current_round": 1,
  "players_remaining": 252,
  "my_used_teams": [],
  "rounds": {
    "1": { "my_pick": null, "result": null, "eliminations": null }
  },
  "opponents": []
}
```

When opponent data becomes available (late rounds), the opponents array is populated:
```json
{
  "opponents": [
    {
      "id": "player_1",
      "status": "ALIVE",
      "picks": {"1": "Tennessee", "2": "Houston", "3": "Florida"},
      "teams_remaining": ["Auburn", "Duke"],
      "forced_picks": {}
    }
  ]
}
```

The payout structure matters for EV calculation — if only first place pays, you need to
be more aggressive. If top 3 pay, a conservative survival-maximizing strategy has higher EV.

---

## Output Format

### Early Rounds
```
=== Survivor Pool — Round of 64 ===

Rank | Team          | P(Win) | Public% | Leverage | FutureVal | Survivor Score
  1  | St. Mary's    | 65.8%  |  58.1%  |  +0.051  |   0.919   |  0.847
  2  | Colorado St.  | 53.3%  |  33.8%  |  +0.104  |   0.792   |  0.831
  3  | Texas A&M     | 74.4%  |  76.3%  |  -0.014  |   0.841   |  0.815
  ...

PICK: St. Mary's
Reasoning: Best leverage — public is fading them as a 7-seed but the line says 65.8%.
Future value is high (0.919) meaning you're not sacrificing much by using them now.
```

### Late Rounds
```
=== Survivor Pool — Final Four (252 started, 24 alive) ===

Opponent Inventory Analysis:
  Forced picks: 8 opponents must pick Duke, 3 must pick Houston
  Flexible: 13 opponents have 2+ options

Pick Sequence         | P(survive) | E[left] | P(top 3) | EV ($)
Duke, then Houston    | 19.2%      | 38.2    | 4.0%     | $142
Florida, then Houston | 10.5%      | 27.8    | 3.0%     | $118
Houston, then Duke    | 7.1%       | 67.9    | 0.8%     | $63
...

PICK: Duke this round (then Houston if available, Florida otherwise)
Reasoning: 19.2% survival with thin field after. If Duke loses, 8 forced opponents
die immediately giving you leverage even through a loss scenario.
```

---

## Key Principles

**Leverage is the edge.** The formula `(model_odds - public%) × model_odds` finds teams
where your model disagrees with the crowd. A 65% team that only 5% of the pool is on gives
you way more edge than a 95% team that 40% of the pool is on.

**Don't burn premium teams early.** The future value formula penalizes using Duke/Houston/Florida
in Round 1 because you'll desperately need them in the Final Four. Use mid-tier teams (6-10
seeds with high win probability) in early rounds.

**The late-round mode is where you win.** In 2025, the Florida-over-Houston pick in the
Elite 8 was the highest-EV play because the math showed fewer opponents could survive that
path. The scenario enumeration makes this systematic instead of intuitive.

---

## File Reference

| File | Purpose |
|---|---|
| `tools/survivor_optimizer.py` | Full survivor pool optimizer + multi-entry |
| `tools/predict_matchup.py` | Predict any matchup using trained model |
| `tools/train_model.py` | Train the win probability model |
| `tools/build_training_set.py` | Build training data |
| `tools/refresh_2026.py` | One-command data refresh pipeline |
| `.tmp/models/stack_calibrated.pkl` | Trained & calibrated stacking ensemble |
| `.tmp/models/logistic_baseline.pkl` | Logistic regression fallback |
| `.tmp/survivor/pool_state.json` | Pool state between rounds |
| `.tmp/survivor/bracket.json` | Tournament bracket structure |
| `.tmp/survivor/matchup_probs.json` | Win probabilities for all teams |
| `.tmp/survivor/public_picks.json` | Estimated public pick distribution |
| `workflows/win_probability_model.md` | Full design doc for the model |

---

## Backtesting

Backtest the optimizer against historical tournaments:
1. Replay each tournament year (2015-2025, excluding 2020)
2. Simulate a 250-person pool where opponents use seed-based heuristic picks
3. Run the optimizer's recommended strategy vs:
   - Naive "pick biggest favorite" strategy
   - Random strategy (control)
   - Last year's Excel model strategy (benchmark)
4. Track survival rate and expected payout across hundreds of simulated pools

**Tool:** `tools/backtest_survivor.py --years 2015 2025 --pool-size 250 --simulations 1000`
**Output:** `.tmp/evaluation/survivor_backtest.csv`

---

## Troubleshooting

**"No trained model found"** — Run `python3 tools/train_model.py --model all` first.

**Team name not matching** — Check `.tmp/torvik/ratings_2026.csv` for the exact spelling.
Common issues: "St. Mary's" vs "Saint Mary's", "UConn" vs "Connecticut".

**Model gives weird probabilities** — Check that 2026 ratings are fresh. Run
`python3 tools/torvik_scraper.py` and `python3 tools/kenpom_scraper.py` to pull the latest.

**Pool state got messed up** — Delete `.tmp/survivor/pool_state.json` and re-initialize
with `survivor_optimizer.py init`.

**Want to use sportsbook lines instead of the model** — Create
`.tmp/survivor/sportsbook_lines.csv` with columns `team,line` (American odds) or
`team,R1,R2,...,R6` (direct probabilities). The optimizer will devig and use these.

---

## Edge Cases & Lessons Learned
*(Updated as we discover issues)*

### From 2025 Tournament
- Yahoo pick percentages are the best public proxy — ESPN is also useful but Yahoo had
  more granular round-by-round data
- Sportsbook implied odds (devigged) were reliable enough as probability inputs without
  a full custom model — but our win probability model should outperform since it doesn't
  carry vig artifacts
- The Survivor_R1 formula correctly identified St. Mary's and Colorado St. as strong early
  picks: high enough win probability, low public ownership, and not needed in later rounds
- Late-round scenario enumeration was essential — aggregate scoring breaks down when you can
  count individual opponents and their forced picks
- "Forced pick" identification is free edge: when an opponent has used every strong team
  and only has one viable option left, you know exactly what they'll pick

### General
- First Four: Clarify if these are pickable rounds in the pool.
- Play-in winners: If a First Four winner upsets a 1-seed, the public dramatically
  underestimates this. Good leverage opportunity.
- Payout structure affects strategy: Winner-take-all → be aggressive. Top-N payouts → survive.
- COVID year (2020): No tournament. Exclude from backtesting.
