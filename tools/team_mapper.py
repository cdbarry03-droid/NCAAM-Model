"""
Team Name Mapper
=================
Solves the cross-source team name problem. Each data source uses different naming
conventions for the same team (e.g., "UConn" vs "Connecticut" vs "CONN").

This tool maintains a canonical mapping file (team_name_map.json) and provides
functions to normalize team names across all sources.

Usage:
    # As a library (used by other tools):
    from tools.team_mapper import normalize_team, map_dataframe

    name = normalize_team("UConn", source="torvik")
    df = map_dataframe(df, team_col="team", source="kenpom")

    # As CLI to manage mappings:
    python tools/team_mapper.py --lookup "UConn"
    python tools/team_mapper.py --add "canonical_name" --alias "Some Weird Name" --source torvik
    python tools/team_mapper.py --unmatched .tmp/torvik/ratings_2026.csv --col team
    python tools/team_mapper.py --stats
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
MAP_FILE = SCRIPT_DIR / "team_name_map.json"


def load_map() -> dict:
    """Load the team name mapping file. Creates a starter map if none exists."""
    if MAP_FILE.exists():
        with open(MAP_FILE) as f:
            return json.load(f)
    else:
        # Create starter map with commonly mismatched teams
        starter = _build_starter_map()
        save_map(starter)
        return starter


def save_map(mapping: dict):
    """Save the team name mapping file."""
    with open(MAP_FILE, "w") as f:
        json.dump(mapping, f, indent=2, sort_keys=True)


def _build_starter_map() -> dict:
    """
    Build initial mapping for D-I teams with known name discrepancies.

    Structure:
    {
        "canonical_name": {
            "id": <int>,          # stable numeric ID
            "aliases": {
                "torvik": "name_in_torvik",
                "kenpom": "name_in_kenpom",
                "sportsref": "abbreviation_in_sportsref",
                "evanmiya": "name_in_evanmiya",
                "common": ["list", "of", "other", "names"]
            }
        }
    }
    """
    teams = {
        "Connecticut": {
            "id": 1,
            "aliases": {
                "torvik": "Connecticut",
                "kenpom": "Connecticut",
                "sportsref": "CONNECTICUT",
                "common": ["UConn", "CONN", "Uconn"]
            }
        },
        "North Carolina": {
            "id": 2,
            "aliases": {
                "torvik": "North Carolina",
                "kenpom": "North Carolina",
                "sportsref": "NORTH-CAROLINA",
                "common": ["UNC", "N. Carolina", "N Carolina"]
            }
        },
        "Southern California": {
            "id": 3,
            "aliases": {
                "torvik": "Southern California",
                "kenpom": "Southern California",
                "sportsref": "SOUTHERN-CALIFORNIA",
                "common": ["USC", "So. California", "S. California"]
            }
        },
        "Louisiana St.": {
            "id": 4,
            "aliases": {
                "torvik": "LSU",
                "kenpom": "Louisiana St.",
                "sportsref": "LOUISIANA-STATE",
                "common": ["LSU", "Louisiana State", "La. St."]
            }
        },
        "Mississippi": {
            "id": 5,
            "aliases": {
                "torvik": "Mississippi",
                "kenpom": "Mississippi",
                "sportsref": "MISSISSIPPI",
                "common": ["Ole Miss"]
            }
        },
        "Mississippi St.": {
            "id": 6,
            "aliases": {
                "torvik": "Mississippi St.",
                "kenpom": "Mississippi St.",
                "sportsref": "MISSISSIPPI-STATE",
                "common": ["Miss. St.", "Mississippi State", "MSU"]
            }
        },
        "Miami FL": {
            "id": 7,
            "aliases": {
                "torvik": "Miami FL",
                "kenpom": "Miami FL",
                "sportsref": "MIAMI-FL",
                "common": ["Miami (FL)", "Miami", "Miami Hurricanes"]
            }
        },
        "Miami OH": {
            "id": 8,
            "aliases": {
                "torvik": "Miami OH",
                "kenpom": "Miami OH",
                "sportsref": "MIAMI-OH",
                "common": ["Miami (OH)", "Miami Ohio", "Miami RedHawks"]
            }
        },
        "St. John's": {
            "id": 9,
            "aliases": {
                "torvik": "St. John's",
                "kenpom": "St. John's",
                "sportsref": "ST-JOHNS-NY",
                "common": ["Saint John's", "St Johns", "SJU"]
            }
        },
        "Texas Christian": {
            "id": 10,
            "aliases": {
                "torvik": "TCU",
                "kenpom": "Texas Christian",
                "sportsref": "TEXAS-CHRISTIAN",
                "common": ["TCU"]
            }
        },
        "Virginia Commonwealth": {
            "id": 11,
            "aliases": {
                "torvik": "VCU",
                "kenpom": "Virginia Commonwealth",
                "sportsref": "VIRGINIA-COMMONWEALTH",
                "common": ["VCU"]
            }
        },
        "Brigham Young": {
            "id": 12,
            "aliases": {
                "torvik": "BYU",
                "kenpom": "Brigham Young",
                "sportsref": "BRIGHAM-YOUNG",
                "common": ["BYU"]
            }
        },
        "Southern Methodist": {
            "id": 13,
            "aliases": {
                "torvik": "SMU",
                "kenpom": "Southern Methodist",
                "sportsref": "SOUTHERN-METHODIST",
                "common": ["SMU"]
            }
        },
        "Central Florida": {
            "id": 14,
            "aliases": {
                "torvik": "UCF",
                "kenpom": "Central Florida",
                "sportsref": "CENTRAL-FLORIDA",
                "common": ["UCF"]
            }
        },
        "Pittsburgh": {
            "id": 15,
            "aliases": {
                "torvik": "Pittsburgh",
                "kenpom": "Pittsburgh",
                "sportsref": "PITTSBURGH",
                "common": ["Pitt"]
            }
        },
        "Penn St.": {
            "id": 16,
            "aliases": {
                "torvik": "Penn St.",
                "kenpom": "Penn St.",
                "sportsref": "PENN-STATE",
                "common": ["Penn State", "PSU"]
            }
        },
        "Ohio St.": {
            "id": 17,
            "aliases": {
                "torvik": "Ohio St.",
                "kenpom": "Ohio St.",
                "sportsref": "OHIO-STATE",
                "common": ["Ohio State", "OSU"]
            }
        },
        "Michigan St.": {
            "id": 18,
            "aliases": {
                "torvik": "Michigan St.",
                "kenpom": "Michigan St.",
                "sportsref": "MICHIGAN-STATE",
                "common": ["Michigan State", "Mich. St.", "MSU"]
            }
        },
        "San Diego St.": {
            "id": 19,
            "aliases": {
                "torvik": "San Diego St.",
                "kenpom": "San Diego St.",
                "sportsref": "SAN-DIEGO-STATE",
                "common": ["San Diego State", "SDSU"]
            }
        },
        "North Carolina St.": {
            "id": 20,
            "aliases": {
                "torvik": "N.C. State",
                "kenpom": "North Carolina St.",
                "sportsref": "NORTH-CAROLINA-STATE",
                "common": ["NC State", "N.C. State", "NCSU"]
            }
        },
    }

    # Add a batch of major programs that usually have consistent names
    simple_teams = [
        "Duke", "Kansas", "Kentucky", "Gonzaga", "Houston", "Purdue", "Arizona",
        "Alabama", "Tennessee", "Baylor", "Villanova", "Marquette", "Creighton",
        "Indiana", "Iowa", "Illinois", "Wisconsin", "Auburn", "Florida",
        "Texas", "UCLA", "Oregon", "Colorado", "Oklahoma", "Virginia",
        "Xavier", "Dayton", "Memphis", "Arkansas", "Louisville", "Georgetown",
        "Syracuse", "Stanford", "Michigan", "Northwestern", "Minnesota",
        "Nebraska", "Maryland", "Rutgers", "Iowa St.", "Kansas St.",
        "Oklahoma St.", "West Virginia", "Texas Tech", "Cincinnati",
    ]

    next_id = max(t["id"] for t in teams.values()) + 1
    for name in simple_teams:
        if name not in teams:
            sportsref_name = name.upper().replace(" ", "-").replace(".", "").replace("'", "")
            teams[name] = {
                "id": next_id,
                "aliases": {
                    "torvik": name,
                    "kenpom": name,
                    "sportsref": sportsref_name,
                    "common": []
                }
            }
            next_id += 1

    return teams


# ─── Lookup & Normalization ────────────────────────────────────────────────────


def _build_reverse_index(mapping: dict) -> dict:
    """Build a reverse lookup: any alias → canonical name."""
    index = {}
    for canonical, info in mapping.items():
        # Canonical name itself
        index[canonical.lower()] = canonical
        index[str(info["id"])] = canonical

        aliases = info.get("aliases", {})
        for source, alias in aliases.items():
            if source == "common":
                for a in alias:
                    index[a.lower()] = canonical
            else:
                if isinstance(alias, str):
                    index[alias.lower()] = canonical

    return index


def normalize_team(name: str, source: str = None, mapping: dict = None) -> str:
    """
    Normalize a team name to its canonical form.

    Args:
        name: The team name as it appears in the source
        source: Optional source hint ("torvik", "kenpom", "sportsref")
        mapping: Optional pre-loaded mapping dict

    Returns:
        Canonical team name, or the original name if no match found
    """
    if mapping is None:
        mapping = load_map()

    reverse = _build_reverse_index(mapping)

    # Try exact match first
    key = name.lower().strip()
    if key in reverse:
        return reverse[key]

    # Try with common transformations
    transformations = [
        key.replace(".", ""),
        key.replace("st.", "state"),
        key.replace("state", "st."),
        key.replace("-", " "),
        key.replace("  ", " "),
    ]

    for t in transformations:
        if t in reverse:
            return reverse[t]

    return name  # Return original if no match


def get_team_id(name: str, mapping: dict = None) -> int | None:
    """Get the numeric team ID for a team name."""
    if mapping is None:
        mapping = load_map()
    canonical = normalize_team(name, mapping=mapping)
    if canonical in mapping:
        return mapping[canonical]["id"]
    return None


def map_dataframe(df: pd.DataFrame, team_col: str, source: str = None,
                  new_col: str = "team_canonical", mapping: dict = None) -> pd.DataFrame:
    """
    Add a canonical team name column to a DataFrame.

    Args:
        df: Input DataFrame
        team_col: Column containing team names to normalize
        source: Data source hint
        new_col: Name for the new canonical column
        mapping: Optional pre-loaded mapping

    Returns:
        DataFrame with new canonical column added
    """
    if mapping is None:
        mapping = load_map()

    df = df.copy()
    df[new_col] = df[team_col].apply(lambda x: normalize_team(str(x), source=source, mapping=mapping))

    # Report unmatched teams
    unmatched = df[df[team_col].astype(str).str.lower() == df[new_col].str.lower()]
    original_names = set(df[team_col].unique())
    canonical_names = set(df[new_col].unique())
    unmapped = original_names - {m for m in mapping.keys()}

    return df


def find_unmatched(df: pd.DataFrame, team_col: str, source: str = None) -> list:
    """Find team names in a DataFrame that don't match any canonical entry."""
    mapping = load_map()
    reverse = _build_reverse_index(mapping)

    unmatched = []
    for name in df[team_col].unique():
        key = str(name).lower().strip()
        if key not in reverse:
            unmatched.append(name)

    return sorted(unmatched)


def add_alias(canonical_name: str, alias: str, source: str = "common"):
    """Add a new alias for a team."""
    mapping = load_map()
    if canonical_name not in mapping:
        print(f"ERROR: '{canonical_name}' not found in mapping. Add the team first.")
        return False

    if source == "common":
        if alias not in mapping[canonical_name]["aliases"].get("common", []):
            mapping[canonical_name]["aliases"].setdefault("common", []).append(alias)
    else:
        mapping[canonical_name]["aliases"][source] = alias

    save_map(mapping)
    print(f"Added alias '{alias}' ({source}) → '{canonical_name}'")
    return True


# ─── CLI ───────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="Team name mapping utility")
    parser.add_argument("--lookup", type=str, help="Look up a team name")
    parser.add_argument("--add", type=str, help="Canonical name to add alias for")
    parser.add_argument("--alias", type=str, help="Alias to add")
    parser.add_argument("--source", type=str, default="common", help="Source for alias")
    parser.add_argument("--unmatched", type=str, help="CSV file to check for unmatched teams")
    parser.add_argument("--col", type=str, default="team", help="Column name for team names")
    parser.add_argument("--stats", action="store_true", help="Show mapping statistics")
    parser.add_argument("--init", action="store_true", help="Re-initialize the mapping file")

    args = parser.parse_args()

    if args.init:
        mapping = _build_starter_map()
        save_map(mapping)
        print(f"Initialized mapping with {len(mapping)} teams → {MAP_FILE}")

    elif args.lookup:
        mapping = load_map()
        result = normalize_team(args.lookup, mapping=mapping)
        team_id = get_team_id(args.lookup, mapping=mapping)
        print(f"'{args.lookup}' → '{result}' (ID: {team_id})")
        if result in mapping:
            print(f"  Aliases: {json.dumps(mapping[result]['aliases'], indent=4)}")

    elif args.add and args.alias:
        add_alias(args.add, args.alias, args.source)

    elif args.unmatched:
        df = pd.read_csv(args.unmatched)
        unmatched = find_unmatched(df, args.col)
        if unmatched:
            print(f"Found {len(unmatched)} unmatched teams:")
            for name in unmatched:
                print(f"  - {name}")
        else:
            print("All teams matched!")

    elif args.stats:
        mapping = load_map()
        total_aliases = sum(
            len(info["aliases"].get("common", [])) +
            len([k for k in info["aliases"] if k != "common"])
            for info in mapping.values()
        )
        print(f"Teams: {len(mapping)}")
        print(f"Total aliases: {total_aliases}")
        print(f"Map file: {MAP_FILE}")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
