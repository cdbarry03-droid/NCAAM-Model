"""
Bracket Pool Optimizer (v2 — Champion-First Architecture)
=========================================================
Generates an optimal bracket for any pool size by maximizing expected payout
(not expected points). Works BACKWARDS from champion pick to first round.

Key insight: ESPN scoring is 10/20/40/80/160/320. The champion alone (320 pts)
is worth more than all 32 first-round games combined (32 × 10 = 320). Getting
the Final Four and champion right dominates everything else.

Architecture:
  1. Pick champion candidates (top N by P(championship) × contrarian value)
  2. For each champion, build Final Four around that path
  3. Fill Elite 8, Sweet 16, R32, R64 to support late-round picks
  4. Monte Carlo: simulate tournaments, score candidates, find pool-winner

Usage:
    # Auto-calibrate risk based on pool size (recommended)
    python tools/bracket_optimizer.py --pool-size 200 --sims 10000

    # Override risk level regardless of pool size
    python tools/bracket_optimizer.py --pool-size 200 --risk aggressive

    # Generate chalk bracket (baseline)
    python tools/bracket_optimizer.py --strategy chalk

    # Custom scoring (ESPN standard: 10-20-40-80-160-320)
    python tools/bracket_optimizer.py --scoring espn --pool-size 200

Output:
    .tmp/brackets/optimal_bracket.json
    .tmp/brackets/bracket_summary.txt
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
TMP_DIR = PROJECT_ROOT / ".tmp"
SURVIVOR_DIR = TMP_DIR / "survivor"
BRACKET_DIR = TMP_DIR / "brackets"

# Scoring systems
SCORING = {
    "espn":     {1: 10, 2: 20, 3: 40, 4: 80, 5: 160, 6: 320},
    "yahoo":    {1: 1,  2: 2,  3: 4,  4: 8,  5: 16,  6: 32},
    "cbs":      {1: 1,  2: 2,  3: 4,  4: 8,  5: 16,  6: 32},
    "upset":    {1: 17, 2: 17, 3: 17, 4: 17, 5: 17,  6: 17},  # seed-based bonus
}

ROUND_NAMES = {
    1: "R64", 2: "R32", 3: "S16", 4: "E8", 5: "F4", 6: "CHAMP"
}

# ─── Risk Profiles ───────────────────────────────────────────────────────────

RISK_PROFILES = {
    "conservative": {
        "n_champion_candidates": 2,   # only top 2 champion options
        "upset_aggression": 0.15,     # low upset tolerance
        "min_dog_prob": 0.30,
        "contrarian_weight": 0.2,     # low weight on contrarian value
        "description": "Near-chalk. Best for small pools (≤50).",
    },
    "moderate": {
        "n_champion_candidates": 4,
        "upset_aggression": 0.25,
        "min_dog_prob": 0.25,
        "contrarian_weight": 0.35,
        "description": "Balanced chalk + upsets. Good for medium pools (50-200).",
    },
    "aggressive": {
        "n_champion_candidates": 6,
        "upset_aggression": 0.35,
        "min_dog_prob": 0.22,
        "contrarian_weight": 0.50,
        "description": "Contrarian champion pick, moderate upsets. Good for large pools (200-500).",
    },
    "max": {
        "n_champion_candidates": 8,
        "upset_aggression": 0.45,
        "min_dog_prob": 0.20,
        "contrarian_weight": 0.65,
        "description": "Maximum chaos. Best for massive pools (500+).",
    },
}


def get_risk_profile(pool_size: int, risk_override: str = None) -> tuple:
    if risk_override and risk_override in RISK_PROFILES:
        return risk_override, RISK_PROFILES[risk_override]
    if pool_size <= 50:
        name = "conservative"
    elif pool_size <= 200:
        name = "moderate"
    elif pool_size <= 500:
        name = "aggressive"
    else:
        name = "max"
    return name, RISK_PROFILES[name]


def ensure_dirs():
    BRACKET_DIR.mkdir(parents=True, exist_ok=True)


# ─── Data Loading ──────────────────────────────────────────────────────────────


def load_bracket_and_probs() -> tuple:
    """
    Load the tournament bracket structure and win probabilities.
    Returns:
        bracket: list of R1 matchup dicts (team_a, team_b, seed_a, seed_b, region)
        matchup_probs: dict {team: {round: prob}}
    """
    bracket_path = SURVIVOR_DIR / "bracket.json"
    if not bracket_path.exists():
        raise FileNotFoundError(
            f"Bracket not found at {bracket_path}. "
            "Create it with first-round matchups."
        )
    with open(bracket_path) as f:
        bracket_data = json.load(f)

    bracket = bracket_data.get("round_1", bracket_data.get("R1", []))

    probs_path = SURVIVOR_DIR / "matchup_probs.json"
    if probs_path.exists():
        with open(probs_path) as f:
            matchup_probs = json.load(f)
    else:
        matchup_probs = {}

    # Ensure each R1 matchup has prob_a
    for m in bracket:
        if "prob_a" not in m:
            team_probs = matchup_probs.get(m["team_a"], {})
            m["prob_a"] = team_probs.get("1", 0.5)

    print(f"  Loaded bracket: {len(bracket)} first-round matchups")
    return bracket, matchup_probs


def load_public_picks(pub_boosts: dict = None) -> dict:
    """Load public bracket pick distribution with optional overrides."""
    path = SURVIVOR_DIR / "public_picks.json"
    if path.exists():
        with open(path) as f:
            public = json.load(f)
    else:
        public = {}

    if pub_boosts:
        for team, multiplier in pub_boosts.items():
            if team in public:
                for rnd in public[team]:
                    public[team][rnd] = min(public[team][rnd] * multiplier, 0.99)
                print(f"  Public boost: {team} ×{multiplier:.1f}")
            else:
                print(f"  Warning: '{team}' not found in public picks")

    return public


# ─── Tournament Structure ─────────────────────────────────────────────────────


def build_regions(bracket: list) -> dict:
    """
    Organize 32 R1 matchups into 4 regions of 8 matchups each.
    Uses the 'region' field if present, otherwise assumes positional ordering.
    """
    # Try region field first
    by_region = defaultdict(list)
    for m in bracket:
        if "region" in m:
            by_region[m["region"]].append(m)

    if len(by_region) == 4 and all(len(v) == 8 for v in by_region.values()):
        return dict(by_region)

    # Fall back to positional ordering
    region_names = ["South", "East", "Midwest", "West"]
    regions = {}
    for i, name in enumerate(region_names):
        start = i * 8
        regions[name] = bracket[start:start + 8]
    return regions


def get_matchup_prob(team_a: str, team_b: str, seed_a: int, seed_b: int,
                     matchup_probs: dict, round_num: int) -> float:
    """P(team_a beats team_b) in a specific round."""
    a_probs = matchup_probs.get(team_a, {})
    b_probs = matchup_probs.get(team_b, {})

    a_r = a_probs.get(str(round_num), 0.5)
    b_r = b_probs.get(str(round_num), 0.5)

    total = a_r + b_r
    if total > 0:
        return a_r / total
    return 0.5


# ─── Champion-First Bracket Construction ─────────────────────────────────────


def compute_championship_probs(bracket: list, matchup_probs: dict,
                                n_sims: int = 50000) -> dict:
    """
    Monte Carlo estimate of P(championship) for each team.
    Returns: {team_name: p_championship}
    """
    rng = np.random.default_rng(123)
    champ_counts = defaultdict(int)

    for _ in range(n_sims):
        # R1
        current = []
        for m in bracket:
            prob_a = m.get("prob_a", 0.5)
            if rng.random() < prob_a:
                current.append({"team": m["team_a"], "seed": m["seed_a"]})
            else:
                current.append({"team": m["team_b"], "seed": m["seed_b"]})

        # R2 through R6
        for round_num in range(2, 7):
            next_round = []
            for i in range(0, len(current), 2):
                if i + 1 >= len(current):
                    next_round.append(current[i])
                    continue
                a, b = current[i], current[i + 1]
                prob_a = get_matchup_prob(a["team"], b["team"], a["seed"], b["seed"],
                                          matchup_probs, round_num)
                if rng.random() < prob_a:
                    next_round.append(a)
                else:
                    next_round.append(b)
            current = next_round

        if current:
            champ_counts[current[0]["team"]] += 1

    return {t: c / n_sims for t, c in champ_counts.items()}


def rank_champion_candidates(champ_probs: dict, public_picks: dict,
                              contrarian_weight: float) -> list:
    """
    Rank champion candidates by blended score:
      score = (1 - w) × P(champ) + w × leverage
      leverage = P(champ) × (P(champ) - public_champ%)

    Returns list of (team, score, p_champ, public_champ, leverage) sorted desc.
    """
    candidates = []
    for team, p_champ in champ_probs.items():
        if p_champ < 0.005:  # skip teams with <0.5% championship odds
            continue
        pub_champ = public_picks.get(team, {}).get("6", p_champ)  # default to model
        leverage = p_champ * (p_champ - pub_champ)
        score = (1 - contrarian_weight) * p_champ + contrarian_weight * (leverage + p_champ)
        candidates.append({
            "team": team, "score": score, "p_champ": p_champ,
            "public_champ": pub_champ, "leverage": leverage,
        })
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates


def simulate_region(matchups: list, matchup_probs: dict,
                     rng: np.random.Generator) -> list:
    """Simulate one region from R1 to regional champion. Returns list of winners per round."""
    # R1: 8 games → 8 winners
    r1_winners = []
    for m in matchups:
        prob_a = m.get("prob_a", 0.5)
        if rng.random() < prob_a:
            r1_winners.append({"team": m["team_a"], "seed": m["seed_a"]})
        else:
            r1_winners.append({"team": m["team_b"], "seed": m["seed_b"]})

    # R2: 4 games → 4 winners
    current = r1_winners
    for round_num in range(2, 5):  # R2, R3 (S16), R4 (E8)
        next_round = []
        for i in range(0, len(current), 2):
            a, b = current[i], current[i + 1]
            prob_a = get_matchup_prob(a["team"], b["team"], a["seed"], b["seed"],
                                      matchup_probs, round_num)
            if rng.random() < prob_a:
                next_round.append(a)
            else:
                next_round.append(b)
        current = next_round

    return current[0] if current else None  # regional champion


def build_bracket_for_champion(champion: str, bracket: list, matchup_probs: dict,
                                 public_picks: dict, regions: dict,
                                 profile: dict, rng: np.random.Generator) -> tuple:
    """
    Build a complete bracket optimized for a specific champion pick.

    Strategy (working backwards):
    1. Champion is fixed
    2. Find champion's region, pick them to win it
    3. For other 3 regions, pick regional champs (mix of chalk + contrarian)
    4. Build Final Four: champion vs one semi opponent, other two play each other
    5. Fill early rounds to support late-round picks
    6. Sprinkle upsets in early rounds for differentiation

    Returns: (picks_dict, upsets_list)
    """
    upset_aggression = profile["upset_aggression"]
    min_dog_prob = profile["min_dog_prob"]
    contrarian_weight = profile["contrarian_weight"]

    picks = {}
    upsets = []

    # Find champion's region
    champ_region = None
    for region_name, matchups in regions.items():
        for m in matchups:
            if m["team_a"] == champion or m["team_b"] == champion:
                champ_region = region_name
                break
        if champ_region:
            break

    if not champ_region:
        # Fallback: just build chalk
        return generate_chalk_bracket(bracket, matchup_probs), []

    # ── Step 1: Simulate to get likely regional champs ──────────────────
    # Run mini Monte Carlo per region to find best regional champion picks
    region_champ_probs = {}
    n_region_sims = 10000

    for region_name, matchups in regions.items():
        counts = defaultdict(int)
        for _ in range(n_region_sims):
            champ = simulate_region(matchups, matchup_probs, rng)
            if champ:
                counts[champ["team"]] += 1
        region_champ_probs[region_name] = {
            t: c / n_region_sims for t, c in counts.items()
        }

    # ── Step 2: Pick regional champions ─────────────────────────────────
    regional_champs = {}

    for region_name in regions:
        probs = region_champ_probs[region_name]

        if region_name == champ_region:
            # Champion's region: they must win it
            regional_champs[region_name] = champion
            continue

        # For other regions: blend model prob with contrarian value
        candidates = []
        for team, p_region in probs.items():
            if p_region < 0.02:  # skip <2% regional champs
                continue
            pub_region = public_picks.get(team, {}).get("4", p_region)
            leverage = p_region * (p_region - pub_region)
            score = (1 - contrarian_weight) * p_region + contrarian_weight * (leverage + p_region)
            candidates.append({"team": team, "score": score, "p_region": p_region,
                              "pub_region": pub_region})

        candidates.sort(key=lambda x: x["score"], reverse=True)

        if candidates:
            # Pick the top candidate for this region
            regional_champs[region_name] = candidates[0]["team"]
        else:
            # Fallback: highest model prob
            best = max(probs.items(), key=lambda x: x[1])
            regional_champs[region_name] = best[0]

    # ── Step 3: Build each region backwards from regional champ ─────────
    all_region_picks = {}

    for region_name, matchups in regions.items():
        target_champ = regional_champs[region_name]
        region_picks = build_region_bracket(
            matchups, matchup_probs, public_picks,
            target_champ, upset_aggression, min_dog_prob,
            contrarian_weight, rng
        )
        all_region_picks[region_name] = region_picks

    # ── Step 4: Assemble full bracket ───────────────────────────────────
    # R1: 32 games
    # Regions are ordered as they appear in the bracket
    region_order = list(regions.keys())

    for round_num in range(1, 5):  # R1 through E8
        round_picks = []
        for region_name in region_order:
            round_picks.extend(all_region_picks[region_name].get(round_num, []))
        picks[round_num] = round_picks

    # F4: region champs
    f4_teams = [regional_champs[r] for r in region_order]
    picks[5] = []

    # F4 matchups: region_order[0] vs region_order[1], region_order[2] vs region_order[3]
    # (standard bracket: first two regions play each other, last two play each other)
    f4_matchups = [
        (f4_teams[0], f4_teams[1]),
        (f4_teams[2], f4_teams[3]),
    ]

    f4_winners = []
    for a, b in f4_matchups:
        # If champion is in this matchup, pick them
        if a == champion:
            f4_winners.append(a)
            picks[5].append(a)
        elif b == champion:
            f4_winners.append(b)
            picks[5].append(b)
        else:
            # Pick the more likely winner
            seed_a = _get_seed(a, regions)
            seed_b = _get_seed(b, regions)
            prob_a = get_matchup_prob(a, b, seed_a, seed_b, matchup_probs, 5)
            # Apply contrarian logic
            pub_a = public_picks.get(a, {}).get("5", prob_a)
            leverage_a = prob_a * (prob_a - pub_a)
            score_a = (1 - contrarian_weight) * prob_a + contrarian_weight * (leverage_a + prob_a)

            pub_b = public_picks.get(b, {}).get("5", 1 - prob_a)
            leverage_b = (1 - prob_a) * ((1 - prob_a) - pub_b)
            score_b = (1 - contrarian_weight) * (1 - prob_a) + contrarian_weight * (leverage_b + (1 - prob_a))

            if score_a >= score_b:
                f4_winners.append(a)
                picks[5].append(a)
            else:
                f4_winners.append(b)
                picks[5].append(b)

    # Championship
    picks[6] = [champion]

    # Collect upsets
    for round_num in range(1, 5):
        for region_name in region_order:
            region_upsets = all_region_picks[region_name].get("upsets", [])
            for u in region_upsets:
                if u["round"] == round_num:
                    upsets.append(u)

    return picks, upsets


def build_region_bracket(matchups: list, matchup_probs: dict,
                          public_picks: dict, target_champ: str,
                          upset_aggression: float, min_dog_prob: float,
                          contrarian_weight: float,
                          rng: np.random.Generator) -> dict:
    """
    Build a single region's bracket, ensuring `target_champ` wins the region.

    Works backwards:
    1. target_champ must be in E8 winner
    2. Trace their path: which half of the region are they in?
    3. Pick them through each round, choosing opponents via model probs
    4. For the other half of the region (not on target_champ's path), pick normally
    5. Add upsets based on upset_aggression
    """
    picks = {1: [], 2: [], 3: [], 4: []}
    region_upsets = []

    # Map teams to their bracket position
    # matchups[0..3] = top half (1v16, 8v9, 5v12, 4v13)
    # matchups[4..7] = bottom half (6v11, 3v14, 7v10, 2v15)
    # The bracket structure pairs: (0,1) then (2,3) in R2, winners in S16, etc.

    # Find which matchup contains target_champ
    champ_matchup_idx = None
    for i, m in enumerate(matchups):
        if m["team_a"] == target_champ or m["team_b"] == target_champ:
            champ_matchup_idx = i
            break

    if champ_matchup_idx is None:
        # Target champ not in this region — just build chalk
        return _build_chalk_region(matchups, matchup_probs)

    # Determine which "quadrant" the champ is in
    # Top half: matchups 0-3, Bottom half: matchups 4-7
    # Top-top: 0-1, Top-bottom: 2-3, Bottom-top: 4-5, Bottom-bottom: 6-7
    champ_in_top_half = champ_matchup_idx < 4

    # Build R1 picks — force target_champ to win their game, pick others normally
    r1_winners = []
    for i, m in enumerate(matchups):
        a, b = m["team_a"], m["team_b"]
        sa, sb = m["seed_a"], m["seed_b"]
        prob_a = m.get("prob_a", 0.5)

        if a == target_champ:
            winner = {"team": a, "seed": sa}
        elif b == target_champ:
            winner = {"team": b, "seed": sb}
        else:
            # Normal pick with upset consideration
            if prob_a >= 0.5:
                fav, dog = (a, sa), (b, sb)
                dog_prob = 1 - prob_a
            else:
                fav, dog = (b, sb), (a, sa)
                dog_prob = prob_a

            # Should we pick an upset here?
            pub_fav = public_picks.get(fav[0], {}).get("1", 0.5)
            upset_value = dog_prob * pub_fav

            if (dog_prob >= min_dog_prob and
                upset_value > upset_aggression and
                rng.random() < 0.7):  # some randomness
                # Pick the upset
                winner = {"team": dog[0], "seed": dog[1]}
                region_upsets.append({
                    "underdog": dog[0], "favorite": fav[0],
                    "dog_seed": dog[1], "fav_seed": fav[1],
                    "dog_prob": dog_prob, "public_on_fav": pub_fav,
                    "upset_value": upset_value, "round": 1,
                })
            else:
                # Pick favorite
                if prob_a >= 0.5:
                    winner = {"team": a, "seed": sa}
                else:
                    winner = {"team": b, "seed": sb}

        r1_winners.append(winner)
        picks[1].append(winner["team"])

    # R2 through R4: advance target_champ, pick others with model + contrarian
    current = r1_winners
    for round_num in range(2, 5):
        next_round = []
        for i in range(0, len(current), 2):
            if i + 1 >= len(current):
                next_round.append(current[i])
                picks[round_num].append(current[i]["team"])
                continue

            a, b = current[i], current[i + 1]

            # If target_champ is one of these two, pick them
            if a["team"] == target_champ:
                next_round.append(a)
                picks[round_num].append(a["team"])
                continue
            elif b["team"] == target_champ:
                next_round.append(b)
                picks[round_num].append(b["team"])
                continue

            # Normal pick with upset consideration
            prob_a = get_matchup_prob(a["team"], b["team"], a["seed"], b["seed"],
                                      matchup_probs, round_num)

            if prob_a >= 0.5:
                fav, dog = a, b
                dog_prob = 1 - prob_a
            else:
                fav, dog = b, a
                dog_prob = prob_a

            pub_fav = public_picks.get(fav["team"], {}).get(str(round_num), 0.5)
            upset_value = dog_prob * pub_fav

            if (dog_prob >= min_dog_prob and
                upset_value > upset_aggression * (1.2 ** (round_num - 1)) and
                rng.random() < 0.5):
                # Pick upset
                next_round.append(dog)
                picks[round_num].append(dog["team"])
                region_upsets.append({
                    "underdog": dog["team"], "favorite": fav["team"],
                    "dog_seed": dog["seed"], "fav_seed": fav["seed"],
                    "dog_prob": dog_prob, "public_on_fav": pub_fav,
                    "upset_value": upset_value, "round": round_num,
                })
            else:
                # Pick favorite
                if prob_a >= 0.5:
                    next_round.append(a)
                    picks[round_num].append(a["team"])
                else:
                    next_round.append(b)
                    picks[round_num].append(b["team"])

        current = next_round

    picks["upsets"] = region_upsets
    return picks


def _build_chalk_region(matchups: list, matchup_probs: dict) -> dict:
    """Build a chalk bracket for a single region."""
    picks = {1: [], 2: [], 3: [], 4: []}
    r1_winners = []
    for m in matchups:
        prob_a = m.get("prob_a", 0.5)
        if prob_a >= 0.5:
            winner = {"team": m["team_a"], "seed": m["seed_a"]}
        else:
            winner = {"team": m["team_b"], "seed": m["seed_b"]}
        r1_winners.append(winner)
        picks[1].append(winner["team"])

    current = r1_winners
    for round_num in range(2, 5):
        next_round = []
        for i in range(0, len(current), 2):
            if i + 1 >= len(current):
                next_round.append(current[i])
                picks[round_num].append(current[i]["team"])
                continue
            a, b = current[i], current[i + 1]
            prob_a = get_matchup_prob(a["team"], b["team"], a["seed"], b["seed"],
                                      matchup_probs, round_num)
            if prob_a >= 0.5:
                next_round.append(a)
                picks[round_num].append(a["team"])
            else:
                next_round.append(b)
                picks[round_num].append(b["team"])
        current = next_round

    picks["upsets"] = []
    return picks


def _get_seed(team_name: str, regions: dict) -> int:
    """Look up a team's seed from the bracket."""
    for matchups in regions.values():
        for m in matchups:
            if m["team_a"] == team_name:
                return m["seed_a"]
            if m["team_b"] == team_name:
                return m["seed_b"]
    return 8  # fallback


# ─── Chalk Bracket ───────────────────────────────────────────────────────────


def generate_chalk_bracket(bracket: list, matchup_probs: dict) -> dict:
    """Generate the most-likely bracket (always pick the favorite)."""
    picks = {}
    r1_winners = []
    for m in bracket:
        prob_a = m.get("prob_a", 0.5)
        if prob_a >= 0.5:
            winner = {"team": m["team_a"], "seed": m["seed_a"]}
        else:
            winner = {"team": m["team_b"], "seed": m["seed_b"]}
        r1_winners.append(winner)
        picks.setdefault(1, []).append(winner["team"])

    current = r1_winners
    for round_num in range(2, 7):
        next_round = []
        for i in range(0, len(current), 2):
            if i + 1 >= len(current):
                next_round.append(current[i])
                continue
            a, b = current[i], current[i + 1]
            prob_a = get_matchup_prob(a["team"], b["team"], a["seed"], b["seed"],
                                       matchup_probs, round_num)
            if prob_a >= 0.5:
                next_round.append(a)
                picks.setdefault(round_num, []).append(a["team"])
            else:
                next_round.append(b)
                picks.setdefault(round_num, []).append(b["team"])
        current = next_round

    return picks


# ─── Monte Carlo Tournament Simulation ────────────────────────────────────────


def simulate_tournament(bracket: list, matchup_probs: dict,
                         rng: np.random.Generator) -> dict:
    """
    Simulate one complete tournament.
    Returns: {round: [(winner, loser, winner_seed, loser_seed), ...]}
    """
    results = {}

    r1_winners = []
    r1_games = []
    for m in bracket:
        a, b = m["team_a"], m["team_b"]
        sa, sb = m["seed_a"], m["seed_b"]
        prob_a = m.get("prob_a", 0.5)

        if rng.random() < prob_a:
            r1_winners.append({"team": a, "seed": sa})
            r1_games.append((a, b, sa, sb))
        else:
            r1_winners.append({"team": b, "seed": sb})
            r1_games.append((b, a, sb, sa))
    results[1] = r1_games

    current_field = r1_winners
    for round_num in range(2, 7):
        next_field = []
        round_games = []

        for i in range(0, len(current_field), 2):
            if i + 1 >= len(current_field):
                next_field.append(current_field[i])
                continue

            a = current_field[i]
            b = current_field[i + 1]

            prob_a = get_matchup_prob(
                a["team"], b["team"], a["seed"], b["seed"],
                matchup_probs, round_num
            )

            if rng.random() < prob_a:
                next_field.append(a)
                round_games.append((a["team"], b["team"], a["seed"], b["seed"]))
            else:
                next_field.append(b)
                round_games.append((b["team"], a["team"], b["seed"], a["seed"]))

        results[round_num] = round_games
        current_field = next_field

    if current_field:
        results["champion"] = current_field[0]["team"]

    return results


def generate_public_bracket(bracket: list, matchup_probs: dict,
                              public_picks: dict,
                              rng: np.random.Generator) -> dict:
    """Generate one random bracket representing a typical pool opponent."""
    picks = {}

    r1_winners = []
    for m in bracket:
        a, b = m["team_a"], m["team_b"]
        sa, sb = m["seed_a"], m["seed_b"]

        pub_a = public_picks.get(a, {}).get("1")
        if pub_a is not None:
            prob_pick_a = pub_a / max(pub_a + public_picks.get(b, {}).get("1", 0.01), 0.01)
        else:
            prob_pick_a = m.get("prob_a", 0.5)
            if prob_pick_a > 0.5:
                prob_pick_a = min(prob_pick_a * 1.1, 0.99)
            else:
                prob_pick_a = max(prob_pick_a * 0.9, 0.01)

        noise = rng.normal(0, 0.05)
        prob_pick_a = np.clip(prob_pick_a + noise, 0.01, 0.99)

        if rng.random() < prob_pick_a:
            r1_winners.append({"team": a, "seed": sa})
            picks.setdefault(1, []).append(a)
        else:
            r1_winners.append({"team": b, "seed": sb})
            picks.setdefault(1, []).append(b)

    current = r1_winners
    for round_num in range(2, 7):
        next_round = []
        for i in range(0, len(current), 2):
            if i + 1 >= len(current):
                next_round.append(current[i])
                continue
            a, b = current[i], current[i + 1]
            prob_a = get_matchup_prob(a["team"], b["team"], a["seed"], b["seed"],
                                       matchup_probs, round_num)
            if a["seed"] < b["seed"]:
                prob_a = min(prob_a * 1.1, 0.99)
            elif b["seed"] < a["seed"]:
                prob_a = max(prob_a * 0.9, 0.01)

            noise = rng.normal(0, 0.08)
            prob_a = np.clip(prob_a + noise, 0.01, 0.99)

            if rng.random() < prob_a:
                next_round.append(a)
                picks.setdefault(round_num, []).append(a["team"])
            else:
                next_round.append(b)
                picks.setdefault(round_num, []).append(b["team"])
        current = next_round

    return picks


# ─── Bracket Scoring ──────────────────────────────────────────────────────────


def score_bracket(my_picks: dict, outcome: dict,
                   scoring: dict = None) -> int:
    """Score a bracket against a tournament outcome."""
    if scoring is None:
        scoring = SCORING["espn"]

    total = 0
    for round_num, games in outcome.items():
        if round_num == "champion":
            continue
        pts = scoring.get(round_num, 0)
        my_round_picks = set(my_picks.get(round_num, []))
        for winner, loser, w_seed, l_seed in games:
            if winner in my_round_picks:
                total += pts
    return total


# ─── Champion-First Optimizer ────────────────────────────────────────────────


def optimize_bracket(bracket: list, matchup_probs: dict,
                       public_picks: dict,
                       pool_size: int = 200,
                       n_sims: int = 10000,
                       scoring_name: str = "espn",
                       risk_override: str = None) -> dict:
    """
    Champion-first bracket optimization via Monte Carlo.

    1. Compute championship probabilities for all teams
    2. Rank champion candidates by model prob × contrarian value
    3. For each champion candidate, build a full bracket working backwards
    4. Simulate tournaments and determine which bracket wins the pool most
    """
    scoring = SCORING.get(scoring_name, SCORING["espn"])
    rng = np.random.default_rng(42)
    regions = build_regions(bracket)

    risk_name, profile = get_risk_profile(pool_size, risk_override)
    n_champ_cands = profile["n_champion_candidates"]

    print(f"\n{'='*70}")
    print(f"  BRACKET OPTIMIZER (Champion-First Architecture)")
    print(f"  Pool size: {pool_size} | Risk: {risk_name} | Scoring: {scoring_name}")
    print(f"  {profile['description']}")
    print(f"  Champion candidates: {n_champ_cands} | "
          f"Contrarian weight: {profile['contrarian_weight']:.0%}")
    print(f"  Simulations: {n_sims}")
    print(f"{'='*70}")

    # Step 1: Championship probabilities
    print(f"\n  Computing championship probabilities (50K sims)...")
    champ_probs = compute_championship_probs(bracket, matchup_probs, n_sims=50000)
    top_champs = sorted(champ_probs.items(), key=lambda x: x[1], reverse=True)

    print(f"\n  Top 10 championship probabilities:")
    for team, prob in top_champs[:10]:
        pub = public_picks.get(team, {}).get("6", prob)
        print(f"    {team:<20s}: {prob:>6.1%} model, {pub:>6.1%} public")

    # Step 2: Rank champion candidates
    ranked = rank_champion_candidates(champ_probs, public_picks, profile["contrarian_weight"])

    print(f"\n  Top {n_champ_cands} champion candidates (model × contrarian):")
    for c in ranked[:n_champ_cands]:
        print(f"    {c['team']:<20s}: score={c['score']:.4f}, "
              f"P(champ)={c['p_champ']:.1%}, "
              f"pub={c['public_champ']:.1%}, "
              f"leverage={c['leverage']:+.4f}")

    # Step 3: Build bracket for each champion candidate
    candidates = {}
    upsets_map = {}

    # Always include chalk
    chalk = generate_chalk_bracket(bracket, matchup_probs)
    candidates["chalk"] = chalk
    upsets_map["chalk"] = []

    for c in ranked[:n_champ_cands]:
        champ_team = c["team"]
        name = f"champ_{champ_team.replace(' ', '_')}"
        picks, bracket_upsets = build_bracket_for_champion(
            champ_team, bracket, matchup_probs, public_picks,
            regions, profile, rng
        )
        candidates[name] = picks
        upsets_map[name] = bracket_upsets

    # Step 4: Monte Carlo evaluation
    wins = {name: 0 for name in candidates}
    total_scores = {name: 0 for name in candidates}

    print(f"\n  Simulating {n_sims} tournaments with {len(candidates)} candidates...")

    for sim in range(n_sims):
        outcome = simulate_tournament(bracket, matchup_probs, rng)

        cand_scores = {}
        for name, picks in candidates.items():
            cand_scores[name] = score_bracket(picks, outcome, scoring)
            total_scores[name] += cand_scores[name]

        # Simulate pool opponents
        n_opponents = pool_size - 1
        n_sample = min(n_opponents, 50)
        opponent_max = 0
        for _ in range(n_sample):
            opp = generate_public_bracket(bracket, matchup_probs, public_picks, rng)
            opp_score = score_bracket(opp, outcome, scoring)
            opponent_max = max(opponent_max, opp_score)

        # Scale to full pool size
        scale_factor = np.log(max(n_opponents, 2)) / np.log(max(n_sample, 2))
        adjusted_opp_max = opponent_max * min(scale_factor, 1.3)

        for name, score in cand_scores.items():
            if score > adjusted_opp_max:
                wins[name] += 1

        if (sim + 1) % 2000 == 0:
            print(f"    {sim + 1}/{n_sims} sims complete...")

    # Results
    print(f"\n  {'Strategy':<30s} | {'Champion':<18s} | {'Avg Score':>10s} | {'Pool Win %':>10s}")
    print(f"  {'-'*75}")

    best_strategy = None
    best_win_pct = 0

    for name in candidates:
        avg_score = total_scores[name] / n_sims
        win_pct = wins[name] / n_sims
        champ = candidates[name].get(6, ["?"])[0] if 6 in candidates[name] else "?"
        print(f"  {name:<30s} | {champ:<18s} | {avg_score:>10.1f} | {win_pct:>9.1%}")

        if win_pct > best_win_pct:
            best_win_pct = win_pct
            best_strategy = name

    print(f"\n  Best strategy: {best_strategy} ({best_win_pct:.1%} pool win rate)")

    best_picks = candidates[best_strategy]
    upsets = upsets_map.get(best_strategy, [])

    if upsets:
        print(f"\n  Planned upsets ({len(upsets)}):")
        by_round = defaultdict(list)
        for u in upsets:
            by_round[u.get("round", 1)].append(u)
        for rnd in sorted(by_round.keys()):
            round_name = ROUND_NAMES.get(rnd, f"R{rnd}")
            print(f"    {round_name}:")
            for u in by_round[rnd]:
                print(f"      {u['underdog']} ({u['dog_seed']}) over "
                      f"{u['favorite']} ({u['fav_seed']}) — "
                      f"P={u['dog_prob']:.1%}, {u['public_on_fav']:.0%} pub on fav")

    return best_picks, best_strategy, upsets


# ─── Display & Export ──────────────────────────────────────────────────────────


def display_bracket(picks: dict, strategy: str, upsets: list = None):
    """Pretty-print the bracket."""
    print(f"\n{'='*70}")
    print(f"  YOUR BRACKET ({strategy})")
    print(f"{'='*70}")

    for round_num in sorted(k for k in picks.keys() if isinstance(k, int)):
        round_name = ROUND_NAMES.get(round_num, f"R{round_num}")
        teams = picks[round_num]
        print(f"\n  {round_name} ({len(teams)} teams):")
        for team in teams:
            marker = ""
            if upsets:
                for u in upsets:
                    if u["underdog"] == team and u.get("round") == round_num:
                        marker = f" ← UPSET ({u['dog_seed']}-seed over {u['fav_seed']}-seed)"
            print(f"    {team}{marker}")

    if 6 in picks and picks[6]:
        print(f"\n  CHAMPION: {picks[6][0]}")


def export_bracket(picks: dict, strategy: str, upsets: list = None):
    """Save bracket to JSON and text summary."""
    ensure_dirs()

    export = {
        "strategy": strategy,
        "picks": {str(k): v for k, v in picks.items() if isinstance(k, int)},
        "champion": picks.get(6, ["?"])[0] if 6 in picks else "?",
        "final_four": picks.get(5, []),
        "elite_eight": picks.get(4, []),
        "upsets": [
            {"underdog": u["underdog"], "favorite": u["favorite"],
             "dog_seed": u["dog_seed"], "fav_seed": u["fav_seed"],
             "dog_prob": round(u["dog_prob"], 3), "round": u.get("round", 1)}
            for u in (upsets or [])
        ],
    }
    json_path = BRACKET_DIR / "optimal_bracket.json"
    with open(json_path, "w") as f:
        json.dump(export, f, indent=2)

    # Text summary
    txt_path = BRACKET_DIR / "bracket_summary.txt"
    lines = [f"=== {strategy.upper()} BRACKET ===\n"]

    if 6 in picks:
        lines.append(f"CHAMPION: {picks[6][0]}\n")

    if 5 in picks:
        lines.append(f"FINAL FOUR: {', '.join(picks[5])}\n")

    if 4 in picks:
        lines.append(f"ELITE EIGHT: {', '.join(picks[4])}\n")

    for round_num in sorted(k for k in picks.keys() if isinstance(k, int)):
        round_name = ROUND_NAMES.get(round_num, f"R{round_num}")
        lines.append(f"\n{round_name}:")
        for team in picks[round_num]:
            marker = ""
            if upsets:
                for u in upsets:
                    if u["underdog"] == team and u.get("round") == round_num:
                        marker = f" (UPSET: {u['dog_seed']} over {u['fav_seed']})"
            lines.append(f"  {team}{marker}")

    with open(txt_path, "w") as f:
        f.write("\n".join(lines))

    print(f"\n  Saved → {json_path}")
    print(f"  Saved → {txt_path}")


# ─── CLI ──────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Bracket Pool Optimizer — champion-first architecture",
        epilog="""
Risk profiles (auto-selected by pool size, or override with --risk):
  conservative  ≤50 players   Near-chalk, top 2 champion candidates
  moderate      50-200        Balanced, top 4 champion candidates
  aggressive    200-500       Contrarian champion, top 6 candidates
  max           500+          Maximum differentiation, top 8 candidates

Examples:
  python tools/bracket_optimizer.py --pool-size 25
  python tools/bracket_optimizer.py --pool-size 200 --sims 10000
  python tools/bracket_optimizer.py --pool-size 200 --risk aggressive
  python tools/bracket_optimizer.py --strategy chalk
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--pool-size", type=int, default=200,
                        help="Number of people in the bracket pool (default: 200)")
    parser.add_argument("--sims", type=int, default=10000,
                        help="Number of Monte Carlo simulations (default: 10000)")
    parser.add_argument("--scoring", type=str, default="espn",
                        choices=list(SCORING.keys()),
                        help="Scoring system (default: espn)")
    parser.add_argument("--strategy", type=str, default=None,
                        choices=["chalk", "optimize"],
                        help="Strategy (default: optimize via Monte Carlo)")
    parser.add_argument("--risk", type=str, default=None,
                        choices=list(RISK_PROFILES.keys()),
                        help="Risk level override (default: auto from pool size)")
    parser.add_argument("--pub-boost", type=str, nargs="+", default=[],
                        metavar="TEAM:MULT",
                        help="Boost public %% for specific teams (e.g. "
                             "'Iowa St.:2.0' 'Iowa:1.5')")

    args = parser.parse_args()
    ensure_dirs()

    # Parse pub-boost args
    pub_boosts = {}
    for entry in args.pub_boost:
        if ":" in entry:
            team, mult = entry.rsplit(":", 1)
            try:
                pub_boosts[team] = float(mult)
            except ValueError:
                print(f"  Warning: invalid boost '{entry}'")
        else:
            print(f"  Warning: invalid boost '{entry}', expected TEAM:MULTIPLIER")

    bracket, matchup_probs = load_bracket_and_probs()
    public_picks = load_public_picks(pub_boosts=pub_boosts if pub_boosts else None)

    if args.strategy == "chalk":
        picks = generate_chalk_bracket(bracket, matchup_probs)
        display_bracket(picks, "chalk")
        export_bracket(picks, "chalk")
    else:
        picks, strategy, upsets = optimize_bracket(
            bracket, matchup_probs, public_picks,
            pool_size=args.pool_size,
            n_sims=args.sims,
            scoring_name=args.scoring,
            risk_override=args.risk,
        )
        display_bracket(picks, strategy, upsets)
        export_bracket(picks, strategy, upsets)


if __name__ == "__main__":
    main()
