"""
Survivor Pool Optimizer
========================
Maximizes expected value of each pick in a March Madness survivor pool.

Two operating modes:
  Mode 1 (Rounds 1-3): Leverage scoring with future value
  Mode 2 (Rounds 4-6): Scenario enumeration with opponent inventory tracking

Core formula: leverage = (model_odds - public_pct) × model_odds

Usage:
    # Initialize a new pool
    python tools/survivor_optimizer.py init --pool-size 252 --buy-in 20

    # Score all teams for a round (Mode 1)
    python tools/survivor_optimizer.py score --round 1

    # Full optimization with pick recommendation
    python tools/survivor_optimizer.py optimize --round 1

    # Update after a round completes
    python tools/survivor_optimizer.py update --round 1 --my-pick "Duke" --result win --eliminated 45

    # Late-round scenario analysis (Mode 2)
    python tools/survivor_optimizer.py scenarios --round 4

    # Add opponent data (late rounds)
    python tools/survivor_optimizer.py opponents --file .tmp/survivor/opponent_data.csv

Output:
    .tmp/survivor/pool_state.json
    .tmp/survivor/scores_round_N.csv
    .tmp/survivor/recommendations_round_N.csv
"""

from __future__ import annotations

import argparse
import json
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp"
SURVIVOR_DIR = TMP_DIR / "survivor"
MODEL_DIR = TMP_DIR / "models"

# Round importance multipliers (doubling each round)
ROUND_WEIGHTS = {1: 10, 2: 20, 3: 40, 4: 80, 5: 160, 6: 320}


def ensure_dirs():
    SURVIVOR_DIR.mkdir(parents=True, exist_ok=True)


# ─── Pool State Management ────────────────────────────────────────────────────


def default_pool_state() -> dict:
    return {
        "pool_name": "My Survivor Pool",
        "pool_size": 252,
        "buy_in": 20,
        "payout_structure": {"1st": 3500, "2nd": 1000, "3rd": 500},
        "current_round": 1,
        "players_remaining": 252,
        "my_used_teams": [],
        "rounds": {},
        "opponents": [],
    }


def load_pool_state() -> dict:
    path = SURVIVOR_DIR / "pool_state.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return default_pool_state()


def save_pool_state(state: dict):
    ensure_dirs()
    path = SURVIVOR_DIR / "pool_state.json"
    with open(path, "w") as f:
        json.dump(state, f, indent=2)
    print(f"  Saved pool state → {path}")


# ─── Probability Loading ──────────────────────────────────────────────────────


def load_matchup_probs() -> dict:
    """
    Load win probabilities from the model's predictions or manual input.
    Returns: {team_name: {round: P(advancing past this round)}}

    Looks for:
    1. .tmp/survivor/matchup_probs.json (manual or model-generated)
    2. .tmp/predictions/bracket_2026.csv (from predict_matchup.py)
    3. .tmp/survivor/sportsbook_lines.csv (fallback to devigged lines)
    """
    # Try manual / model-generated probs
    probs_path = SURVIVOR_DIR / "matchup_probs.json"
    if probs_path.exists():
        with open(probs_path) as f:
            data = json.load(f)
        print(f"  Loaded matchup probs from {probs_path} ({len(data)} teams)")
        return data

    # Try bracket predictions
    bracket_path = TMP_DIR / "predictions" / "bracket_2026.csv"
    if bracket_path.exists():
        df = pd.read_csv(bracket_path)
        probs = {}
        for _, row in df.iterrows():
            probs[row["team_a"]] = probs.get(row["team_a"], {})
            probs[row["team_a"]][str(row["round"])] = row["prob_a"]
            probs[row["team_b"]] = probs.get(row["team_b"], {})
            probs[row["team_b"]][str(row["round"])] = row["prob_b"]
        print(f"  Loaded bracket predictions ({len(probs)} teams)")
        return probs

    # Try sportsbook lines
    lines_path = SURVIVOR_DIR / "sportsbook_lines.csv"
    if lines_path.exists():
        df = pd.read_csv(lines_path)
        probs = {}
        for _, row in df.iterrows():
            team = row["team"]
            # Devig from moneyline
            if "line" in row and pd.notna(row["line"]):
                line = int(row["line"])
                if line < 0:
                    imp = (-line) / ((-line) + 100)
                else:
                    imp = 100 / (line + 100)
                probs[team] = {"1": imp}  # only R1 from lines
            # Direct probability columns (R1, R2, etc.)
            for r in range(1, 7):
                col = f"R{r}"
                if col in row and pd.notna(row[col]):
                    if team not in probs:
                        probs[team] = {}
                    probs[team][str(r)] = float(row[col])
        print(f"  Loaded sportsbook lines ({len(probs)} teams)")
        return probs

    print("  ERROR: No probability source found.")
    print("  Create one of:")
    print("    .tmp/survivor/matchup_probs.json")
    print("    .tmp/predictions/bracket_2026.csv")
    print("    .tmp/survivor/sportsbook_lines.csv")
    return {}


def load_public_picks() -> dict:
    """
    Load estimated public pick percentages.
    Returns: {team_name: {round: pct_of_pool_picking_this_team}}

    Looks for:
    1. .tmp/survivor/public_picks.json (manual or scraped)
    2. .tmp/survivor/yahoo_brackets.csv
    """
    # Manual / scraped JSON
    pub_path = SURVIVOR_DIR / "public_picks.json"
    if pub_path.exists():
        with open(pub_path) as f:
            data = json.load(f)
        print(f"  Loaded public pick data ({len(data)} teams)")
        return data

    # Yahoo bracket CSV
    yahoo_path = SURVIVOR_DIR / "yahoo_brackets.csv"
    if yahoo_path.exists():
        df = pd.read_csv(yahoo_path)
        picks = {}
        for _, row in df.iterrows():
            team = row["team"]
            picks[team] = {}
            for r in range(1, 7):
                col = f"R{r}_pct"
                if col in row and pd.notna(row[col]):
                    picks[team][str(r)] = float(row[col])
        print(f"  Loaded Yahoo bracket data ({len(picks)} teams)")
        return picks

    # Fallback: estimate from seed (crude heuristic)
    print("  Warning: No public pick data found. Using seed-based heuristic.")
    return {}


def estimate_public_from_seed(seed: int) -> float:
    """Crude heuristic: higher seeds get more public picks."""
    # Typical R1 public pick distribution by seed
    seed_pct = {
        1: 0.40, 2: 0.30, 3: 0.20, 4: 0.12, 5: 0.08, 6: 0.06,
        7: 0.05, 8: 0.04, 9: 0.03, 10: 0.03, 11: 0.02, 12: 0.02,
        13: 0.01, 14: 0.01, 15: 0.005, 16: 0.002,
    }
    return seed_pct.get(seed, 0.03)


# ─── Mode 1: Leverage Scoring ─────────────────────────────────────────────────


def compute_leverage(model_prob: float, public_pct: float) -> float:
    """
    Leverage = (model_odds - public_pct) × model_odds

    Positive = public is undervaluing this team (good pick for us)
    Negative = public is overvaluing this team (let them ride it)
    """
    return (model_prob - public_pct) * model_prob


def compute_epoints(leverage: float, round_num: int) -> float:
    """Scale leverage by round importance."""
    return leverage * ROUND_WEIGHTS.get(round_num, 10)


def compute_future_value(team_probs: dict, current_round: int) -> float:
    """
    Survivor future value — opportunity cost of using a team now vs saving them.

    Survivor_R = 2*P(R) - sum(P(future_rounds))

    High value = good to use NOW (strong this round, drops off later)
    Low value = save for LATER (even more valuable in future rounds)
    """
    rounds = sorted([int(r) for r in team_probs.keys()])
    current_p = team_probs.get(str(current_round), 0)

    future_sum = sum(
        team_probs.get(str(r), 0)
        for r in rounds
        if r > current_round
    )

    return 2 * current_p - future_sum


def score_teams(matchup_probs: dict, public_picks: dict,
                pool_state: dict, round_num: int) -> pd.DataFrame:
    """
    Score all available teams for a given round using Mode 1 leverage scoring.
    Returns DataFrame sorted by combined score.
    """
    used = set(t.lower() for t in pool_state.get("my_used_teams", []))
    rows = []

    for team, probs in matchup_probs.items():
        if team.lower() in used:
            continue

        win_prob = probs.get(str(round_num), 0)
        if win_prob <= 0:
            continue

        # Public pick %
        pub = public_picks.get(team, {}).get(str(round_num))
        if pub is None:
            # Fallback to seed heuristic if we have seed info
            pub = 0.05  # default moderate

        leverage = compute_leverage(win_prob, pub)
        epoints = compute_epoints(leverage, round_num)
        future_val = compute_future_value(probs, round_num)

        # Combined score: weighted blend
        # Early rounds: weight leverage + future value more
        # Late rounds: weight safety more
        if round_num <= 3:
            alpha, beta, gamma = 0.3, 0.4, 0.3  # safety, leverage, future
        else:
            alpha, beta, gamma = 0.5, 0.35, 0.15

        combined = alpha * win_prob + beta * leverage + gamma * future_val

        rows.append({
            "team": team,
            "round": round_num,
            "win_prob": win_prob,
            "public_pct": pub,
            "leverage": leverage,
            "epoints": epoints,
            "future_value": future_val,
            "combined_score": combined,
        })

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("combined_score", ascending=False).reset_index(drop=True)
        df.index = df.index + 1  # 1-indexed rank
    return df


# ─── Multi-Entry Diversification ─────────────────────────────────────────────


def score_teams_multi(matchup_probs: dict, public_picks: dict,
                       pool_state: dict, round_num: int,
                       n_entries: int = 1) -> list:
    """
    Generate diversified picks for multiple entries in the same pool.

    Strategy: Each entry is individually strong, but collectively they cover
    different outcomes. If Entry 1 picks Duke, Entry 2 is penalized for also
    picking Duke — so it'll pick a different team with similar EV but different
    correlation. This maximizes the probability that at least one entry survives.

    Returns: list of (entry_num, scores_df, pick_name) tuples
    """
    if n_entries <= 1:
        scores = score_teams(matchup_probs, public_picks, pool_state, round_num)
        top = scores.iloc[0]["team"] if len(scores) > 0 else "?"
        return [(1, scores, top)]

    entries = []
    used_picks = []  # teams already picked by earlier entries
    diversity_penalty = 0.15  # penalize teams already picked by prior entries

    for entry_num in range(1, n_entries + 1):
        used = set(t.lower() for t in pool_state.get("my_used_teams", []))
        rows = []

        for team, probs in matchup_probs.items():
            if team.lower() in used:
                continue

            win_prob = probs.get(str(round_num), 0)
            if win_prob <= 0:
                continue

            pub = public_picks.get(team, {}).get(str(round_num))
            if pub is None:
                pub = 0.05

            leverage = compute_leverage(win_prob, pub)
            epoints = compute_epoints(leverage, round_num)
            future_val = compute_future_value(probs, round_num)

            if round_num <= 3:
                alpha, beta, gamma = 0.3, 0.4, 0.3
            else:
                alpha, beta, gamma = 0.5, 0.35, 0.15

            combined = alpha * win_prob + beta * leverage + gamma * future_val

            # Apply diversity penalty for teams already picked by prior entries
            if team in used_picks:
                count = used_picks.count(team)
                combined -= diversity_penalty * count

            rows.append({
                "team": team,
                "round": round_num,
                "win_prob": win_prob,
                "public_pct": pub,
                "leverage": leverage,
                "epoints": epoints,
                "future_value": future_val,
                "combined_score": combined,
            })

        df = pd.DataFrame(rows)
        if len(df) > 0:
            df = df.sort_values("combined_score", ascending=False).reset_index(drop=True)
            df.index = df.index + 1

            pick = df.iloc[0]["team"]
            used_picks.append(pick)
            entries.append((entry_num, df, pick))
        else:
            entries.append((entry_num, pd.DataFrame(), "?"))

    return entries


def display_multi_entry(entries: list, pool_state: dict, round_num: int):
    """Display multi-entry diversified picks."""
    round_name = ROUND_NAMES.get(round_num, f"Round {round_num}")
    remaining = pool_state.get("players_remaining", "?")

    print(f"\n{'='*75}")
    print(f"  Survivor Pool — {round_name} ({remaining} players remaining)")
    print(f"  MULTI-ENTRY PICKS ({len(entries)} entries)")
    print(f"{'='*75}")

    for entry_num, scores, pick in entries:
        print(f"\n  ── Entry {entry_num}: PICK → {pick} ──")
        if len(scores) > 0:
            top = scores.iloc[0]
            print(f"     P(Win): {top['win_prob']:.1%} | "
                  f"Public: {top['public_pct']:.1%} | "
                  f"Leverage: {top['leverage']:+.3f} | "
                  f"Score: {top['combined_score']:.3f}")

    # Coverage analysis
    picks = [p for _, _, p in entries if p != "?"]
    unique = set(picks)
    print(f"\n  Coverage: {len(unique)} unique teams across {len(picks)} entries")
    if len(unique) < len(picks):
        from collections import Counter
        counts = Counter(picks)
        dupes = {t: c for t, c in counts.items() if c > 1}
        if dupes:
            print(f"  Overlap: {dupes}")

    # Survival analysis
    probs = []
    for _, scores, pick in entries:
        if len(scores) > 0:
            row = scores[scores["team"] == pick]
            if len(row) > 0:
                probs.append(row.iloc[0]["win_prob"])
    if probs:
        # P(at least one survives) = 1 - product(1 - p_i) when picks are different
        if len(unique) == len(picks):
            p_at_least_one = 1 - np.prod([1 - p for p in probs])
            print(f"  P(at least 1 entry survives): {p_at_least_one:.1%}")
        else:
            # When there's overlap, the calc is more complex; just show individual probs
            avg_p = np.mean(probs)
            print(f"  Average P(survive): {avg_p:.1%}")


# ─── Mode 2: Scenario Enumeration ─────────────────────────────────────────────


def analyze_opponents(pool_state: dict, round_num: int) -> dict:
    """
    Analyze opponent inventories for late-round scenario planning.
    Returns summary of forced picks, flexible opponents, etc.
    """
    opponents = pool_state.get("opponents", [])
    alive = [o for o in opponents if o.get("status") == "ALIVE"]

    forced = {}  # team -> count of opponents forced to pick them
    flexible = 0
    flexible_options = {}  # team -> count of opponents who CAN pick them

    for opp in alive:
        remaining = opp.get("teams_remaining", [])
        if len(remaining) == 1:
            team = remaining[0]
            forced[team] = forced.get(team, 0) + 1
        elif len(remaining) > 1:
            flexible += 1
            for team in remaining:
                flexible_options[team] = flexible_options.get(team, 0) + 1

    return {
        "alive_count": len(alive),
        "forced_picks": forced,
        "flexible_count": flexible,
        "flexible_options": flexible_options,
    }


def enumerate_scenarios(matchup_probs: dict, pool_state: dict,
                         remaining_rounds: list) -> pd.DataFrame:
    """
    Enumerate pick sequences for remaining rounds and compute survival EV.

    For each possible sequence of picks across remaining rounds:
    - P(survive all) = product of individual win probs
    - E[opponents left] = estimated from opponent analysis
    - EV = P(survive) × (prize / expected_survivors)
    """
    used = set(t.lower() for t in pool_state.get("my_used_teams", []))
    payout = pool_state.get("payout_structure", {})
    first_prize = payout.get("1st", 0)
    players_remaining = pool_state.get("players_remaining", 1)

    # Get teams available for each remaining round
    available_by_round = {}
    for r in remaining_rounds:
        r_str = str(r)
        available = []
        for team, probs in matchup_probs.items():
            if team.lower() not in used and probs.get(r_str, 0) > 0:
                available.append((team, probs.get(r_str, 0)))
        available_by_round[r] = sorted(available, key=lambda x: x[1], reverse=True)

    # Only consider top N teams per round (to keep enumeration tractable)
    MAX_PER_ROUND = 8
    for r in remaining_rounds:
        available_by_round[r] = available_by_round[r][:MAX_PER_ROUND]

    # Enumerate sequences
    rows = []
    round_teams = [available_by_round[r] for r in remaining_rounds]

    # Generate combinations (no reuse)
    def generate_sequences(round_idx, used_in_seq, current_seq):
        if round_idx == len(remaining_rounds):
            # Compute metrics for this sequence
            survival_prob = 1.0
            for team, prob in current_seq:
                survival_prob *= prob

            # Estimate opponents remaining (crude: assume average survival)
            avg_opp_survival = 0.7 ** len(remaining_rounds)
            expected_opp = players_remaining * avg_opp_survival

            # EV calculation
            if expected_opp > 0:
                ev = survival_prob * (first_prize / max(1, expected_opp))
            else:
                ev = survival_prob * first_prize

            rows.append({
                "sequence": " → ".join([t for t, _ in current_seq]),
                "teams": [t for t, _ in current_seq],
                "survival_prob": survival_prob,
                "expected_opponents": expected_opp,
                "ev_dollars": ev,
            })
            return

        for team, prob in round_teams[round_idx]:
            if team.lower() in used_in_seq:
                continue
            generate_sequences(
                round_idx + 1,
                used_in_seq | {team.lower()},
                current_seq + [(team, prob)]
            )

    generate_sequences(0, used, [])

    df = pd.DataFrame(rows)
    if len(df) > 0:
        df = df.sort_values("ev_dollars", ascending=False).reset_index(drop=True)
        df.index = df.index + 1
    return df


# ─── Display Functions ─────────────────────────────────────────────────────────


ROUND_NAMES = {
    1: "Round of 64", 2: "Round of 32", 3: "Sweet 16",
    4: "Elite 8", 5: "Final Four", 6: "Championship"
}


def display_scores(scores: pd.DataFrame, pool_state: dict, round_num: int):
    """Pretty-print the scoring table."""
    round_name = ROUND_NAMES.get(round_num, f"Round {round_num}")
    remaining = pool_state.get("players_remaining", "?")

    print(f"\n{'='*75}")
    print(f"  Survivor Pool — {round_name} ({remaining} players remaining)")
    print(f"{'='*75}")

    if len(scores) == 0:
        print("  No teams available.")
        return

    print(f"\n{'Rank':>4s} | {'Team':<20s} | {'P(Win)':>7s} | {'Public%':>7s} | "
          f"{'Leverage':>9s} | {'FutVal':>7s} | {'Score':>7s}")
    print(f"  {'-'*75}")

    for rank, row in scores.head(20).iterrows():
        print(f"  {rank:>2d}  | {row['team']:<20s} | {row['win_prob']:>6.1%} | "
              f"{row['public_pct']:>6.1%} | {row['leverage']:>+8.3f} | "
              f"{row['future_value']:>6.3f} | {row['combined_score']:>6.3f}")

    # Pick recommendation
    top = scores.iloc[0]
    print(f"\n  PICK: {top['team']}")
    if top["leverage"] > 0:
        print(f"  Reasoning: Best leverage — model gives {top['win_prob']:.1%} "
              f"but only {top['public_pct']:.1%} of public is on them.")
    else:
        print(f"  Reasoning: Best combined score — strong safety ({top['win_prob']:.1%}) "
              f"with good future value ({top['future_value']:.3f}).")


def display_scenarios(scenarios: pd.DataFrame, pool_state: dict):
    """Pretty-print scenario enumeration results."""
    remaining = pool_state.get("players_remaining", "?")

    print(f"\n{'='*80}")
    print(f"  Late-Round Scenario Analysis ({remaining} players remaining)")
    print(f"{'='*80}")

    if len(scenarios) == 0:
        print("  No valid sequences found.")
        return

    print(f"\n{'Rank':>4s} | {'Pick Sequence':<35s} | {'P(survive)':>10s} | "
          f"{'E[opp left]':>11s} | {'EV ($)':>8s}")
    print(f"  {'-'*80}")

    for rank, row in scenarios.head(15).iterrows():
        print(f"  {rank:>2d}  | {row['sequence']:<35s} | {row['survival_prob']:>9.1%} | "
              f"{row['expected_opponents']:>10.1f} | ${row['ev_dollars']:>7.2f}")

    top = scenarios.iloc[0]
    print(f"\n  RECOMMENDED SEQUENCE: {top['sequence']}")
    print(f"  Survival probability: {top['survival_prob']:.1%}")
    print(f"  Expected EV: ${top['ev_dollars']:.2f}")


# ─── CLI Commands ──────────────────────────────────────────────────────────────


def cmd_init(args):
    """Initialize a new pool."""
    state = default_pool_state()
    if args.pool_size:
        state["pool_size"] = args.pool_size
        state["players_remaining"] = args.pool_size
    if args.buy_in:
        state["buy_in"] = args.buy_in
    if args.name:
        state["pool_name"] = args.name

    save_pool_state(state)
    print(f"  Pool '{state['pool_name']}' initialized: {state['pool_size']} players, "
          f"${state['buy_in']} buy-in")


def cmd_score(args):
    """Score teams for a round (Mode 1)."""
    pool_state = load_pool_state()
    round_num = args.round or pool_state.get("current_round", 1)

    matchup_probs = load_matchup_probs()
    public_picks = load_public_picks()

    if not matchup_probs:
        return

    scores = score_teams(matchup_probs, public_picks, pool_state, round_num)
    display_scores(scores, pool_state, round_num)

    # Save
    ensure_dirs()
    outpath = SURVIVOR_DIR / f"scores_round_{round_num}.csv"
    scores.to_csv(outpath, index=True, index_label="rank")
    print(f"\n  Saved scores → {outpath}")


def cmd_optimize(args):
    """Full optimization with pick recommendation."""
    pool_state = load_pool_state()
    round_num = args.round or pool_state.get("current_round", 1)
    n_entries = getattr(args, "entries", 1) or 1

    matchup_probs = load_matchup_probs()
    public_picks = load_public_picks()

    if not matchup_probs:
        return

    if round_num <= 3:
        if n_entries > 1:
            # Multi-entry diversified picks
            entries = score_teams_multi(
                matchup_probs, public_picks, pool_state, round_num, n_entries
            )
            display_multi_entry(entries, pool_state, round_num)

            # Save each entry's scores
            ensure_dirs()
            for entry_num, scores, pick in entries:
                outpath = SURVIVOR_DIR / f"recommendations_round_{round_num}_entry{entry_num}.csv"
                scores.to_csv(outpath, index=True, index_label="rank")
            print(f"\n  Saved {n_entries} entry recommendations → {SURVIVOR_DIR}")
        else:
            # Single entry: Mode 1 leverage scoring
            scores = score_teams(matchup_probs, public_picks, pool_state, round_num)
            display_scores(scores, pool_state, round_num)

            ensure_dirs()
            outpath = SURVIVOR_DIR / f"recommendations_round_{round_num}.csv"
            scores.to_csv(outpath, index=True, index_label="rank")
            print(f"\n  Saved recommendations → {outpath}")
    else:
        # Mode 2: Scenario enumeration (works for single entry; multi-entry
        # in late rounds is less useful since the field is small)
        remaining_rounds = list(range(round_num, 7))
        scenarios = enumerate_scenarios(matchup_probs, pool_state, remaining_rounds)
        display_scenarios(scenarios, pool_state)

        # Also show opponent analysis if available
        opp_analysis = analyze_opponents(pool_state, round_num)
        if opp_analysis["alive_count"] > 0:
            print(f"\n  Opponent Analysis:")
            print(f"    Alive: {opp_analysis['alive_count']}")
            print(f"    Forced picks: {opp_analysis['forced_picks']}")
            print(f"    Flexible: {opp_analysis['flexible_count']}")

        ensure_dirs()
        outpath = SURVIVOR_DIR / f"recommendations_round_{round_num}.csv"
        scenarios.to_csv(outpath, index=True, index_label="rank")
        print(f"\n  Saved recommendations → {outpath}")


def cmd_update(args):
    """Update pool state after a round completes."""
    pool_state = load_pool_state()
    round_num = args.round or pool_state.get("current_round", 1)

    # Record my pick and result
    pool_state["rounds"][str(round_num)] = {
        "my_pick": args.my_pick,
        "result": args.result,
        "eliminations": args.eliminated,
    }

    if args.my_pick:
        pool_state["my_used_teams"].append(args.my_pick)

    if args.eliminated:
        pool_state["players_remaining"] -= args.eliminated

    pool_state["current_round"] = round_num + 1

    save_pool_state(pool_state)
    print(f"  Round {round_num}: Picked {args.my_pick}, result={args.result}")
    print(f"  {pool_state['players_remaining']} players remaining → Round {round_num + 1}")


def cmd_scenarios(args):
    """Run late-round scenario enumeration."""
    pool_state = load_pool_state()
    round_num = args.round or pool_state.get("current_round", 4)

    matchup_probs = load_matchup_probs()
    if not matchup_probs:
        return

    remaining_rounds = list(range(round_num, 7))
    scenarios = enumerate_scenarios(matchup_probs, pool_state, remaining_rounds)
    display_scenarios(scenarios, pool_state)

    # Opponent analysis
    opp_analysis = analyze_opponents(pool_state, round_num)
    if opp_analysis["alive_count"] > 0:
        print(f"\n  Opponent Analysis:")
        print(f"    Alive: {opp_analysis['alive_count']}")
        for team, count in sorted(opp_analysis["forced_picks"].items(),
                                    key=lambda x: x[1], reverse=True):
            print(f"    Forced: {count} opponents must pick {team}")
        print(f"    Flexible: {opp_analysis['flexible_count']} opponents have options")


def cmd_opponents(args):
    """Load opponent data from file."""
    pool_state = load_pool_state()

    if args.file:
        df = pd.read_csv(args.file)
        opponents = []
        for _, row in df.iterrows():
            opp = {
                "id": row.get("player_id", row.get("name", f"player_{_}")),
                "status": row.get("status", "ALIVE"),
                "picks": {},
                "teams_remaining": [],
            }
            # Parse pick columns (R1, R2, etc.)
            for r in range(1, 7):
                col = f"R{r}"
                if col in row and pd.notna(row[col]):
                    opp["picks"][str(r)] = row[col]
            # Parse remaining teams
            if "teams_remaining" in row and pd.notna(row["teams_remaining"]):
                opp["teams_remaining"] = [t.strip() for t in str(row["teams_remaining"]).split(",")]
            opponents.append(opp)

        pool_state["opponents"] = opponents
        save_pool_state(pool_state)
        print(f"  Loaded {len(opponents)} opponents")

        # Quick analysis
        alive = [o for o in opponents if o["status"] == "ALIVE"]
        forced = sum(1 for o in alive if len(o.get("teams_remaining", [])) == 1)
        print(f"  Alive: {len(alive)} | Forced picks: {forced} | "
              f"Flexible: {len(alive) - forced}")


# ─── Main CLI ──────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Survivor Pool Optimizer")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # init
    p_init = subparsers.add_parser("init", help="Initialize a new pool")
    p_init.add_argument("--pool-size", type=int, default=252)
    p_init.add_argument("--buy-in", type=int, default=20)
    p_init.add_argument("--name", type=str, default=None)

    # score
    p_score = subparsers.add_parser("score", help="Score teams for a round")
    p_score.add_argument("--round", type=int, default=None)

    # optimize
    p_opt = subparsers.add_parser("optimize", help="Full optimization")
    p_opt.add_argument("--round", type=int, default=None)
    p_opt.add_argument("--entries", type=int, default=1,
                        help="Number of entries to diversify across (default: 1). "
                             "Each entry gets a different pick to maximize P(at least 1 survives).")

    # update
    p_upd = subparsers.add_parser("update", help="Update after round completes")
    p_upd.add_argument("--round", type=int, default=None)
    p_upd.add_argument("--my-pick", type=str, required=True)
    p_upd.add_argument("--result", choices=["win", "loss"], required=True)
    p_upd.add_argument("--eliminated", type=int, default=0)

    # scenarios
    p_scen = subparsers.add_parser("scenarios", help="Late-round scenarios")
    p_scen.add_argument("--round", type=int, default=4)

    # opponents
    p_opp = subparsers.add_parser("opponents", help="Load opponent data")
    p_opp.add_argument("--file", type=str, required=True)

    args = parser.parse_args()

    if args.command == "init":
        cmd_init(args)
    elif args.command == "score":
        cmd_score(args)
    elif args.command == "optimize":
        cmd_optimize(args)
    elif args.command == "update":
        cmd_update(args)
    elif args.command == "scenarios":
        cmd_scenarios(args)
    elif args.command == "opponents":
        cmd_opponents(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
