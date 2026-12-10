#!/usr/bin/env python3
"""Simulate Hungary's 2018, 2022 and 2026 parliamentary elections.

Input contract (one folder per election year):
  candidate_metadata_augmented.csv  county_id, oevk_id, candidate_id,
                                    candidate_name, party_code
  candidate_votes.csv               county_id, oevk_id, candidate_id, votes
  list_metadata.csv                 list_code, list_name, short_name
  list_votes.csv                    county_id, oevk_id, list_code, votes
  minority_result.csv               minority_code, minority_name, votes
  postal_votes.csv                  list_code, votes

Flags follow the project requirements:
  --compensation {winner+loser,loser,none}
  --threshold {yes,no}
  --list-allocation {dhondt,webster,proportional}
  --postal-votes {include,exclude}
  --minority-mandate {include,exclude}
  --constituency-rule {plurality,two-round}

The two-round option is a counterfactual expected-vote model. First-round voters
for the two finalists stay with their chosen candidate. Voters for eliminated
candidates are transferred according to a single-peaked model using the year-
specific left-to-right party axis stored in config/elections/<year>.json. If the
two finalists are on opposite sides of a voter's peak, the voter is split 50/50;
if both finalists are on the same side, the closer one receives the vote. Voters
whose first-preference organisation is not located on the supplied party axis,
or where a finalist cannot be located, are split 50/50 and explicitly reported.
All first-round voters are assumed to participate in the second round.

The default run is the statutory default for each year. Threshold percentages are
configured by year/list because the legal joint-list thresholds are not always 5%:
5% for standalone lists, 10% for two-party joint lists, and 15% for joint lists
formed by more than two parties.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

import pandas as pd

KEY = ["county_id", "oevk_id", "candidate_id"]
FLAG_DEFAULTS = {
    "compensation": "winner+loser",
    "threshold": "yes",
    "list_allocation": "dhondt",
    "postal_votes": "include",
    "minority_mandate": "include",
    "constituency_rule": "plurality",
}

# Party axes are ordered left-to-right. Codes refer to each year's
# list_metadata.csv / candidate_metadata_augmented.csv.
# The 2018 ordering was supplied by the user and matched to the NVI list names.
DEFAULT_PARTY_AXIS_CODES = {
    "2018": ["41", "49", "52", "23", "27", "30", "28", "20", "09", "45", "11", "18",
             "05", "13", "14", "15", "16", "22", "29", "31", "37", "38", "53"],
    "2022": ["03", "01", "02", "06", "05", "04"],
    "2026": ["03", "05", "02", "04", "01"],
}


def read_csv(path: Path, label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def require_columns(frame: pd.DataFrame, columns: set[str], label: str) -> None:
    missing = columns - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {sorted(missing)}")


def code(value: Any, width: int = 2) -> str:
    value = str(value).strip()
    if value in {"", "-1", "-1.0"}:
        return "-1" if value.startswith("-1") else ""
    try:
        return str(int(float(value))).zfill(width)
    except (TypeError, ValueError):
        return value.zfill(width)


def integer(value: Any, label: str) -> int:
    try:
        number = float(str(value).replace(",", "").strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} contains a non-numeric value: {value!r}") from exc
    if not math.isfinite(number) or number < 0 or not number.is_integer():
        raise ValueError(f"{label} must contain non-negative whole numbers; got {value!r}")
    return int(number)


def load_year_inputs(year_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    meta = read_csv(year_dir / "candidate_metadata_augmented.csv", "candidate_metadata_augmented.csv")
    base_meta = read_csv(year_dir / "candidate_metadata.csv", "candidate_metadata.csv")
    cand_votes = read_csv(year_dir / "candidate_votes.csv", "candidate_votes.csv")
    list_meta = read_csv(year_dir / "list_metadata.csv", "list_metadata.csv")
    list_votes = read_csv(year_dir / "list_votes.csv", "list_votes.csv")
    minority = read_csv(year_dir / "minority_result.csv", "minority_result.csv")
    postal = read_csv(year_dir / "postal_votes.csv", "postal_votes.csv")

    require_columns(meta, set(KEY + ["candidate_name", "party_code"]), "candidate_metadata_augmented")
    require_columns(base_meta, set(KEY + ["candidate_name"]), "candidate_metadata")
    require_columns(cand_votes, set(KEY + ["votes"]), "candidate_votes")
    require_columns(list_meta, {"list_code", "list_name", "short_name"}, "list_metadata")
    require_columns(list_votes, {"county_id", "oevk_id", "list_code", "votes"}, "list_votes")
    require_columns(minority, {"minority_code", "minority_name", "votes"}, "minority_result")
    require_columns(postal, {"list_code", "votes"}, "postal_votes")

    for frame in (meta, base_meta, cand_votes):
        for col in KEY:
            frame[col] = frame[col].map(code)
        if "candidate_name" in frame.columns:
            frame["candidate_name"] = frame["candidate_name"].astype(str).str.strip()
    for frame in (list_meta, list_votes, postal):
        frame["list_code"] = frame["list_code"].map(code)
    minority["minority_code"] = minority["minority_code"].astype(str).str.strip().str.lower()
    meta["party_code"] = meta["party_code"].map(code)

    if meta.duplicated(KEY).any():
        raise ValueError("candidate_metadata_augmented.csv has duplicate candidate keys")
    if cand_votes.duplicated(KEY).any():
        raise ValueError("candidate_votes.csv has duplicate candidate keys; expected one row per candidate")
    if list_meta["list_code"].duplicated().any():
        raise ValueError("list_metadata.csv has duplicate list codes")
    if list_votes.duplicated(["county_id", "oevk_id", "list_code"]).any():
        raise ValueError("list_votes.csv has duplicate constituency/list keys")
    if minority["minority_code"].duplicated().any():
        raise ValueError("minority_result.csv has duplicate minority codes")
    if postal["list_code"].duplicated().any():
        raise ValueError("postal_votes.csv has duplicate list codes")

    meta_keys = set(map(tuple, meta[KEY].itertuples(index=False, name=None)))
    base_keys = set(map(tuple, base_meta[KEY].itertuples(index=False, name=None)))
    vote_keys = set(map(tuple, cand_votes[KEY].itertuples(index=False, name=None)))
    if meta_keys != base_keys:
        raise ValueError(
            "Augmented candidate metadata does not preserve the original candidate keys. "
            f"Missing from augmented={len(base_keys-meta_keys)}, extra in augmented={len(meta_keys-base_keys)}"
        )
    if meta_keys != vote_keys:
        raise ValueError(
            "Candidate metadata and vote keys differ. "
            f"Missing vote rows={len(meta_keys-vote_keys)}, missing metadata rows={len(vote_keys-meta_keys)}"
        )
    base_names = base_meta[KEY + ["candidate_name"]].rename(columns={"candidate_name": "base_candidate_name"})
    compare_names = meta[KEY + ["candidate_name"]].merge(base_names, on=KEY, validate="one_to_one")
    metadata_name_mismatches = compare_names[compare_names["candidate_name"] != compare_names["base_candidate_name"]]
    if not metadata_name_mismatches.empty:
        raise ValueError(f"Augmented metadata changes candidate names on {len(metadata_name_mismatches)} rows")

    list_codes = set(list_meta["list_code"])
    unknown_vote_codes = set(list_votes["list_code"]) - list_codes
    unknown_postal_codes = set(postal["list_code"]) - list_codes
    unknown_candidate_codes = set(meta["party_code"]) - list_codes - {"-1"}
    if unknown_vote_codes or unknown_postal_codes or unknown_candidate_codes:
        raise ValueError(
            "Unknown list/candidate codes: "
            f"list_votes={sorted(unknown_vote_codes)}, postal={sorted(unknown_postal_codes)}, "
            f"candidate_party_codes={sorted(unknown_candidate_codes)}"
        )

    for frame, col, label in [
        (cand_votes, "votes", "candidate_votes"),
        (list_votes, "votes", "list_votes"),
        (minority, "votes", "minority_result"),
        (postal, "votes", "postal_votes"),
    ]:
        frame[col] = frame[col].map(lambda v: integer(v, f"{label}.{col}"))

    # Merge metadata onto vote totals; every candidate key must match exactly.
    candidates = cand_votes.merge(
        meta[KEY + ["candidate_name", "party_code"]],
        on=KEY,
        how="left",
        validate="one_to_one",
        suffixes=("_votes", "_meta"),
    )
    if "candidate_name_votes" in candidates:
        mismatch = candidates[candidates["candidate_name_votes"].str.strip() != candidates["candidate_name_meta"].str.strip()]
        if not mismatch.empty:
            raise ValueError(f"Candidate name mismatches for {len(mismatch)} candidate keys")
        candidates["candidate_name"] = candidates["candidate_name_meta"]
        candidates.drop(columns=["candidate_name_votes", "candidate_name_meta"], inplace=True)

    constituency_keys = set(map(tuple, candidates[["county_id", "oevk_id"]].drop_duplicates().itertuples(index=False, name=None)))
    list_vote_constituencies = set(map(tuple, list_votes[["county_id", "oevk_id"]].drop_duplicates().itertuples(index=False, name=None)))
    if constituency_keys != list_vote_constituencies:
        raise ValueError("Candidate and list-vote datasets cover different constituency keys")
    expected_list_vote_rows = len(constituency_keys) * len(list_meta)
    if len(list_votes) != expected_list_vote_rows:
        raise ValueError(
            f"Expected {expected_list_vote_rows} constituency/list vote rows, found {len(list_votes)}"
        )
    party_candidate_counts = meta[meta["party_code"] != "-1"].groupby(["county_id", "oevk_id", "party_code"]).size()
    party_duplicate_nominations = int((party_candidate_counts > 1).sum())
    if party_duplicate_nominations:
        raise ValueError(f"Found {party_duplicate_nominations} constituencies with multiple candidates for the same list code")

    quality = {
        "candidate_metadata_rows": int(len(meta)),
        "candidate_vote_rows": int(len(cand_votes)),
        "candidate_keys_match_original_metadata": True,
        "candidate_keys_match_vote_file_exactly": True,
        "augmented_candidate_names_match_original": True,
        "constituencies": int(len(constituency_keys)),
        "list_count": int(len(list_meta)),
        "list_vote_rows": int(len(list_votes)),
        "list_votes_cover_every_constituency_and_list": True,
        "minority_list_count": int(len(minority)),
        "duplicate_party_nominations_within_constituency": party_duplicate_nominations,
        "candidate_codes_not_in_list_metadata": [],
    }
    return candidates, list_meta, list_votes, minority, postal, meta, quality


def calculate_constituencies(
    candidates: pd.DataFrame,
    compensation_mode: str,
    constituency_rule: str,
    party_axis_codes: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int], dict[str, Any]]:
    """Calculate constituency winners and first-round compensation.

    Compensation remains based on first-round votes in both constituency-rule
    modes. That keeps the compensation flag orthogonal to the constituency rule:
    loser votes and the first-round plurality leader's surplus are measured using
    the observed first-preference ballot totals. In two-round mode, constituency
    mandates are awarded using modelled second-round expected votes.
    """
    if constituency_rule not in {"plurality", "two-round"}:
        raise ValueError(f"Unknown constituency rule: {constituency_rule}")

    details = candidates.copy()
    details["is_constituency_winner"] = False
    details["is_first_round_plurality_winner"] = False
    details["is_non_list_candidate"] = details["party_code"].eq("-1")
    details["loser_wasted_votes"] = 0
    details["winner_surplus_votes"] = 0
    details["statutory_wasted_votes"] = 0
    details["compensation_votes_assigned"] = 0
    details["runoff_advances"] = False
    details["runoff_expected_votes"] = 0.0
    details["runoff_transfer_method"] = "not_applicable"

    axis_position = {str(code): i for i, code in enumerate(party_axis_codes or [])}
    rows: list[dict[str, Any]] = []
    total_unmapped_peak_votes = 0
    total_unmapped_finalist_fallback_votes = 0
    total_runoff_votes = 0.0
    runoff_fallback_constituencies: list[dict[str, str]] = []
    runoff_exact_ties: list[dict[str, str]] = []

    for (county_id, oevk_id), group in details.groupby(["county_id", "oevk_id"], sort=True):
        ordered = group.sort_values(["votes", "candidate_id"], ascending=[False, True], kind="stable")
        top_votes = int(ordered.iloc[0]["votes"])
        tied_top = ordered[ordered["votes"] == top_votes]
        if len(tied_top) > 1:
            raise ValueError(
                f"Top-vote tie in first round in constituency county_id={county_id}, oevk_id={oevk_id}; "
                "the dataset needs a legally determined final result before simulation."
            )
        if constituency_rule == "two-round" and len(ordered) < 2:
            raise ValueError(
                f"Two-round rule requires at least two candidates in constituency "
                f"county_id={county_id}, oevk_id={oevk_id}."
            )

        first_round_winner = ordered.iloc[0]
        first_round_runner = ordered.iloc[1] if len(ordered) > 1 else None
        first_runner_votes = int(first_round_runner["votes"]) if first_round_runner is not None else 0
        surplus = max(0, top_votes - first_runner_votes - 1)

        # First-round compensation calculation (preserved for both constituency rules).
        for idx, row in ordered.iloc[1:].iterrows():
            loser_votes = int(row["votes"])
            details.at[idx, "loser_wasted_votes"] = loser_votes
            details.at[idx, "statutory_wasted_votes"] = loser_votes
            if compensation_mode in {"winner+loser", "loser"} and row["party_code"] != "-1":
                details.at[idx, "compensation_votes_assigned"] = loser_votes
        details.at[first_round_winner.name, "is_first_round_plurality_winner"] = True
        details.at[first_round_winner.name, "winner_surplus_votes"] = surplus
        details.at[first_round_winner.name, "statutory_wasted_votes"] = surplus
        if compensation_mode == "winner+loser" and first_round_winner["party_code"] != "-1":
            details.at[first_round_winner.name, "compensation_votes_assigned"] = surplus

        first_round_total = int(ordered["votes"].sum())
        fallback_peak_votes = 0
        finalist_fallback_votes = 0
        runoff_expected: dict[Any, float] = {}
        runoff_transfer_methods: dict[Any, str] = {}

        if constituency_rule == "plurality":
            winner = first_round_winner
            runner = first_round_runner
            winner_votes = float(top_votes)
            runner_votes = float(first_runner_votes)
            runoff_modelled = False
            finalist_1 = None
            finalist_2 = None
            tie_resolved_by_first_round = False
        else:
            finalist_1 = ordered.iloc[0]
            finalist_2 = ordered.iloc[1]
            finalist_1_idx = finalist_1.name
            finalist_2_idx = finalist_2.name
            finalist_1_code = str(finalist_1["party_code"])
            finalist_2_code = str(finalist_2["party_code"])
            finalist_1_pos = axis_position.get(finalist_1_code)
            finalist_2_pos = axis_position.get(finalist_2_code)

            # Votes for finalists stay with their first-round candidate.
            runoff_expected[finalist_1_idx] = float(finalist_1["votes"])
            runoff_expected[finalist_2_idx] = float(finalist_2["votes"])
            runoff_transfer_methods[finalist_1_idx] = "finalist_first_preference_retained"
            runoff_transfer_methods[finalist_2_idx] = "finalist_first_preference_retained"

            finalists_locatable = finalist_1_pos is not None and finalist_2_pos is not None
            if not finalists_locatable:
                finalist_fallback_votes = int(ordered.iloc[2:]["votes"].sum())
                runoff_fallback_constituencies.append({
                    "county_id": str(county_id),
                    "oevk_id": str(oevk_id),
                    "reason": "one_or_both_runoff_finalists_not_on_party_axis; eliminated-candidate voters split 50/50",
                })

            for idx, voter_candidate in ordered.iloc[2:].iterrows():
                voter_votes = int(voter_candidate["votes"])
                voter_peak_code = str(voter_candidate["party_code"])
                peak_position = axis_position.get(voter_peak_code)

                # If either finalist or the eliminated candidate is outside the
                # supplied axis, use a transparent neutral 50/50 transfer.
                if not finalists_locatable or peak_position is None:
                    share_1 = 0.5
                    share_2 = 0.5
                    method = "neutral_50_50_unmapped_party_or_finalist"
                    if peak_position is None:
                        fallback_peak_votes += voter_votes
                else:
                    # If the voter's peak coincides with a finalist's party,
                    # that finalist receives the whole transfer.
                    if peak_position == finalist_1_pos:
                        share_1, share_2 = 1.0, 0.0
                        method = "peak_matches_finalist_1"
                    elif peak_position == finalist_2_pos:
                        share_1, share_2 = 0.0, 1.0
                        method = "peak_matches_finalist_2"
                    else:
                        distance_1 = abs(finalist_1_pos - peak_position)
                        distance_2 = abs(finalist_2_pos - peak_position)
                        if finalist_1_pos < peak_position < finalist_2_pos or finalist_2_pos < peak_position < finalist_1_pos:
                            # Finalists straddle the peak: equal probability of
                            # preferring the left or right side.
                            share_1, share_2 = 0.5, 0.5
                            method = "finalists_on_opposite_sides_50_50"
                        elif distance_1 < distance_2:
                            share_1, share_2 = 1.0, 0.0
                            method = "both_finalists_same_side_closer_to_finalist_1"
                        elif distance_2 < distance_1:
                            share_1, share_2 = 0.0, 1.0
                            method = "both_finalists_same_side_closer_to_finalist_2"
                        else:
                            share_1, share_2 = 0.5, 0.5
                            method = "equal_distance_50_50"

                runoff_expected[finalist_1_idx] = runoff_expected.get(finalist_1_idx, 0.0) + voter_votes * share_1
                runoff_expected[finalist_2_idx] = runoff_expected.get(finalist_2_idx, 0.0) + voter_votes * share_2
                runoff_transfer_methods[idx] = method

            total_unmapped_peak_votes += fallback_peak_votes
            total_unmapped_finalist_fallback_votes += finalist_fallback_votes
            constituency_runoff_total = sum(runoff_expected.values())
            if not math.isclose(constituency_runoff_total, float(first_round_total), rel_tol=0.0, abs_tol=1e-7):
                raise RuntimeError(
                    f"Runoff vote conservation failed in constituency county_id={county_id}, oevk_id={oevk_id}: "
                    f"first-round votes={first_round_total}, modelled second-round votes={constituency_runoff_total}"
                )
            total_runoff_votes += constituency_runoff_total

            # Winner is the candidate with the higher expected second-round vote.
            f1_votes = runoff_expected[finalist_1_idx]
            f2_votes = runoff_expected[finalist_2_idx]
            if math.isclose(f1_votes, f2_votes, rel_tol=0.0, abs_tol=1e-9):
                # Explicit tie convention: if expected second-round votes tie,
                # the first-round plurality leader wins.
                winner = first_round_winner
                runner = first_round_runner
                tie_resolved_by_first_round = True
                runoff_exact_ties.append({"county_id": str(county_id), "oevk_id": str(oevk_id)})
            elif f1_votes > f2_votes:
                winner = finalist_1
                runner = finalist_2
                tie_resolved_by_first_round = False
            else:
                winner = finalist_2
                runner = finalist_1
                tie_resolved_by_first_round = False
            winner_votes = float(runoff_expected[winner.name])
            runner_votes = float(runoff_expected[runner.name])
            runoff_modelled = True

            for idx in ordered.index:
                details.at[idx, "runoff_advances"] = idx in {finalist_1_idx, finalist_2_idx}
                details.at[idx, "runoff_expected_votes"] = float(runoff_expected.get(idx, 0.0))
                details.at[idx, "runoff_transfer_method"] = runoff_transfer_methods.get(idx, "eliminated_candidate_vote_transferred")

        details.at[winner.name, "is_constituency_winner"] = True
        rows.append({
            "county_id": county_id,
            "oevk_id": oevk_id,
            "candidate_count": int(len(ordered)),
            "constituency_rule": constituency_rule,
            "first_round_winner_candidate_id": str(first_round_winner["candidate_id"]),
            "first_round_winner_candidate_name": str(first_round_winner["candidate_name"]),
            "first_round_winner_party_code": str(first_round_winner["party_code"]),
            "first_round_winner_votes": top_votes,
            "first_round_runner_up_candidate_name": "" if first_round_runner is None else str(first_round_runner["candidate_name"]),
            "first_round_runner_up_votes": first_runner_votes,
            "winner_candidate_id": str(winner["candidate_id"]),
            "winner_candidate_name": str(winner["candidate_name"]),
            "winner_party_code": str(winner["party_code"]),
            "winner_party_short_name": "" if winner["party_code"] == "-1" else str(winner["party_code"]),
            "winner_votes": winner_votes,
            "runner_up_candidate_name": "" if runner is None else str(runner["candidate_name"]),
            "runner_up_votes": runner_votes,
            "winning_margin": winner_votes - runner_votes,
            "winner_surplus_votes": surplus,
            "winner_is_non_list_candidate": bool(winner["party_code"] == "-1"),
            "runoff_modelled": runoff_modelled,
            "runoff_finalist_1_name": "" if finalist_1 is None else str(finalist_1["candidate_name"]),
            "runoff_finalist_1_party_code": "" if finalist_1 is None else str(finalist_1["party_code"]),
            "runoff_finalist_1_expected_votes": "" if finalist_1 is None else float(runoff_expected[finalist_1.name]),
            "runoff_finalist_2_name": "" if finalist_2 is None else str(finalist_2["candidate_name"]),
            "runoff_finalist_2_party_code": "" if finalist_2 is None else str(finalist_2["party_code"]),
            "runoff_finalist_2_expected_votes": "" if finalist_2 is None else float(runoff_expected[finalist_2.name]),
            "runoff_total_expected_votes": first_round_total if constituency_rule == "two-round" else "",
            "runoff_unmapped_peak_votes_split_50_50": fallback_peak_votes,
            "runoff_unmapped_finalist_fallback_votes_split_50_50": finalist_fallback_votes,
            "runoff_tie_resolved_by_first_round_leader": tie_resolved_by_first_round,
        })

    constituency = pd.DataFrame(rows)
    compensation = details.groupby("party_code")["compensation_votes_assigned"].sum().to_dict()
    compensation = {str(k): int(v) for k, v in compensation.items()}
    runoff_info = {
        "constituency_rule": constituency_rule,
        "party_axis_codes_left_to_right": party_axis_codes or [],
        "total_expected_runoff_votes": round(total_runoff_votes, 6),
        "eliminated_candidate_votes_with_unmapped_peak_split_50_50": total_unmapped_peak_votes,
        "eliminated_candidate_votes_due_to_unmapped_finalist_split_50_50": total_unmapped_finalist_fallback_votes,
        "constituencies_with_unmapped_finalist_fallback": runoff_fallback_constituencies,
        "exact_expected_vote_ties_resolved_by_first_round_leader": runoff_exact_ties,
        "assumption": (
            "All first-round voters participate in round two. Finalist voters retain their vote. "
            "For eliminated-candidate voters, when finalists straddle the voter's party peak, "
            "the vote is split 50/50; when both finalists are on the same side, the closer finalist "
            "gets the vote. Unmapped party peaks or finalists use a neutral 50/50 split."
        ) if constituency_rule == "two-round" else "Not applicable: single-round plurality."
    }
    return constituency, details, compensation, runoff_info


def minimum_votes_for_threshold(denominator: int, percentage: int) -> int:
    return (denominator * percentage + 99) // 100


def allocate_list_seats(entities: list[dict[str, Any]], seats: int, method: str) -> tuple[pd.DataFrame, dict[str, int], dict[str, Any]]:
    if seats < 0:
        raise ValueError("Cannot allocate a negative number of national-list mandates")
    columns = [
        "seat_number", "entity_type", "entity_code", "entity_name", "votes",
        "divisor", "quotient", "quotient_exact", "allocation_stage",
        "proportional_quota", "proportional_quota_exact", "remainder_fraction", "remainder_exact",
    ]
    if seats == 0:
        return pd.DataFrame(columns=columns), {}, {"method": method, "cutoff_tie": False, "tie_breaker": "not needed"}
    if not entities:
        raise ValueError("No eligible list entities for national-list allocation")

    if method == "proportional":
        total_votes = sum(int(e["votes"]) for e in entities)
        if total_votes <= 0:
            raise ValueError("Proportional allocation requires a positive total of eligible votes")

        quota_rows: list[dict[str, Any]] = []
        floor_total = 0
        for entity in entities:
            ideal = Fraction(seats * int(entity["votes"]), total_votes)
            base_seats = ideal.numerator // ideal.denominator
            remainder = ideal - base_seats
            floor_total += base_seats
            quota_rows.append({
                **entity,
                "ideal": ideal,
                "base_seats": base_seats,
                "remainder": remainder,
            })

        remaining = seats - floor_total
        ranked = sorted(quota_rows, key=lambda e: (-e["remainder"], e["serial"], e["entity_code"]))
        if remaining > len(ranked):
            raise RuntimeError(
                f"Largest-remainder allocation invariant failed: {remaining} remaining seats "
                f"for {len(ranked)} eligible entities."
            )

        counts = {str(e["entity_code"]): int(e["base_seats"]) for e in quota_rows}
        allocation_rows: list[dict[str, Any]] = []
        seat_no = 1
        # The integer quota-floor seats are recorded first.
        for entity in sorted(quota_rows, key=lambda e: (e["serial"], e["entity_code"])):
            for _ in range(int(entity["base_seats"])):
                allocation_rows.append({
                    "seat_number": seat_no,
                    "entity_type": entity["entity_type"],
                    "entity_code": entity["entity_code"],
                    "entity_name": entity["entity_name"],
                    "votes": int(entity["votes"]),
                    "divisor": "",
                    "quotient": "",
                    "quotient_exact": "",
                    "allocation_stage": "proportional_quota_floor",
                    "proportional_quota": float(entity["ideal"]),
                    "proportional_quota_exact": f"{entity['ideal'].numerator}/{entity['ideal'].denominator}",
                    "remainder_fraction": float(entity["remainder"]),
                    "remainder_exact": f"{entity['remainder'].numerator}/{entity['remainder'].denominator}",
                })
                seat_no += 1

        for entity in ranked[:remaining]:
            code_value = str(entity["entity_code"])
            counts[code_value] += 1
            allocation_rows.append({
                "seat_number": seat_no,
                "entity_type": entity["entity_type"],
                "entity_code": code_value,
                "entity_name": entity["entity_name"],
                "votes": int(entity["votes"]),
                "divisor": "",
                "quotient": "",
                "quotient_exact": "",
                "allocation_stage": "largest_remainder_extra_seat",
                "proportional_quota": float(entity["ideal"]),
                "proportional_quota_exact": f"{entity['ideal'].numerator}/{entity['ideal'].denominator}",
                "remainder_fraction": float(entity["remainder"]),
                "remainder_exact": f"{entity['remainder'].numerator}/{entity['remainder'].denominator}",
            })
            seat_no += 1

        cutoff_remainder = ranked[remaining - 1]["remainder"] if remaining else None
        cutoff_ties = [e for e in ranked if remaining and e["remainder"] == cutoff_remainder]
        tie_info = {
            "method": "proportional_largest_remainder",
            "total_eligible_votes": total_votes,
            "seats_allocated": seats,
            "sum_of_quota_floor_seats": floor_total,
            "largest_remainder_seats": remaining,
            "cutoff_tie": len(cutoff_ties) > 1,
            "cutoff_remainder": None if cutoff_remainder is None else f"{cutoff_remainder.numerator}/{cutoff_remainder.denominator}",
            "cutoff_entities": [e["entity_code"] for e in cutoff_ties],
            "tie_breaker": "official_list_serial_number_or_list_code_fallback_then_entity_code",
        }
        return pd.DataFrame(allocation_rows, columns=columns), counts, tie_info

    if method not in {"dhondt", "webster"}:
        raise ValueError(f"Unknown list allocation method: {method}")

    quotient_rows = []
    for entity in entities:
        divisors = range(1, seats + 1) if method == "dhondt" else range(1, 2 * seats, 2)
        for divisor in divisors:
            quotient_rows.append({**entity, "divisor": divisor, "quotient_fraction": Fraction(int(entity["votes"]), int(divisor))})

    quotient_rows.sort(key=lambda q: (-q["quotient_fraction"], q["serial"], q["entity_code"]))
    winners = quotient_rows[:seats]
    cutoff = winners[-1]["quotient_fraction"]
    cutoff_ties = [q for q in quotient_rows if q["quotient_fraction"] == cutoff]
    result_counts = Counter(q["entity_code"] for q in winners)
    allocation = []
    for seat_no, q in enumerate(winners, start=1):
        allocation.append({
            "seat_number": seat_no,
            "entity_type": q["entity_type"],
            "entity_code": q["entity_code"],
            "entity_name": q["entity_name"],
            "votes": int(q["votes"]),
            "divisor": int(q["divisor"]),
            "quotient": float(q["quotient_fraction"]),
            "quotient_exact": f"{q['quotient_fraction'].numerator}/{q['quotient_fraction'].denominator}",
            "allocation_stage": method,
            "proportional_quota": "",
            "proportional_quota_exact": "",
            "remainder_fraction": "",
            "remainder_exact": "",
        })
    tie_info = {
        "method": method,
        "cutoff_tie": len(cutoff_ties) > 1,
        "tie_breaker": "official_list_serial_number" if all(e.get("serial_source") == "list_serial_number" for e in entities) else "list_code_fallback_if_needed",
        "cutoff_quotient": f"{cutoff.numerator}/{cutoff.denominator}",
        "cutoff_entities": [q["entity_code"] for q in cutoff_ties],
    }
    return pd.DataFrame(allocation, columns=columns), dict(result_counts), tie_info


def run_election(year: str, data_root: Path, config_root: Path, output_root: Path, flags: dict[str, str]) -> dict[str, Any]:
    year_dir = data_root / year
    config_path = config_root / f"{year}.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing year rules config: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    (candidates, list_meta, list_votes, minority, postal, meta, quality) = load_year_inputs(year_dir)

    # Party axis is configured left-to-right, using list codes as candidate peak positions.
    party_axis_codes = config.get("party_axis_codes_left_to_right") or DEFAULT_PARTY_AXIS_CODES.get(year)
    if flags["constituency_rule"] == "two-round":
        if not party_axis_codes:
            raise ValueError(
                f"No party axis is configured for {year}. Add party_axis_codes_left_to_right "
                "to config/elections/<year>.json or extend DEFAULT_PARTY_AXIS_CODES in simulate.py."
            )
        party_axis_codes = [code(x) for x in party_axis_codes]
        if len(party_axis_codes) != len(set(party_axis_codes)):
            raise ValueError(f"Party axis for {year} contains duplicate list codes: {party_axis_codes}")
        missing_axis_codes = set(list_meta["list_code"]) - set(party_axis_codes)
        unknown_axis_codes = set(party_axis_codes) - set(list_meta["list_code"])
        if missing_axis_codes or unknown_axis_codes:
            raise ValueError(
                f"Party axis for {year} must contain every list code exactly once. "
                f"Missing={sorted(missing_axis_codes)}, unknown={sorted(unknown_axis_codes)}"
            )
    else:
        party_axis_codes = party_axis_codes or []

    # Candidate results and statutory/counterfactual compensation.
    constituencies, candidate_detail, compensation_by_code, runoff_info = calculate_constituencies(
        candidates, flags["compensation"], flags["constituency_rule"], party_axis_codes
    )
    if len(constituencies) != int(config["smd_seats"]):
        raise ValueError(f"Expected {config['smd_seats']} constituencies; found {len(constituencies)}")

    # Domestic party-list votes are the county/OEVK CSV totals. Postal votes are
    # applied as a separate nationwide total, only when the corresponding flag is on.
    domestic_by_code = list_votes.groupby("list_code")["votes"].sum().to_dict()
    postal_by_code = postal.set_index("list_code")["votes"].to_dict()
    minority_total = int(minority["votes"].sum())
    include_postal = flags["postal_votes"] == "include"

    list_rows = []
    for _, row in list_meta.iterrows():
        list_code = str(row["list_code"])
        domestic = int(domestic_by_code.get(list_code, 0))
        postal_votes = int(postal_by_code.get(list_code, 0))
        postal_used = postal_votes if include_postal else 0
        votes_for_threshold = domestic + postal_used
        pct = int(config.get("list_threshold_pct", {}).get(list_code, config.get("threshold_default_pct", 5)))
        if flags["threshold"] == "no":
            threshold_required = 0
            threshold_eligible = True
        else:
            threshold_required = minimum_votes_for_threshold(0, pct)  # filled after denominator is known
            threshold_eligible = False
        list_rows.append({
            "list_code": list_code,
            "list_name": str(row["list_name"]),
            "short_name": str(row["short_name"]),
            "domestic_votes": domestic,
            "postal_votes": postal_votes,
            "postal_votes_used": postal_used,
            "votes_for_threshold": votes_for_threshold,
            "threshold_pct": pct,
            "threshold_votes_required": threshold_required,
            "threshold_eligible": threshold_eligible,
            "compensation_votes": int(compensation_by_code.get(list_code, 0)),
            "votes_for_allocation": 0,
            "smd_mandates": 0,
            "list_mandates": 0,
            "total_mandates": 0,
        })
    lists = pd.DataFrame(list_rows)

    threshold_denominator = int(lists["votes_for_threshold"].sum()) + minority_total
    for idx, row in lists.iterrows():
        if flags["threshold"] == "yes":
            required = minimum_votes_for_threshold(threshold_denominator, int(row["threshold_pct"]))
            eligible = int(row["votes_for_threshold"]) >= required
            lists.at[idx, "threshold_votes_required"] = required
            lists.at[idx, "threshold_eligible"] = bool(eligible)

    lists["votes_for_allocation"] = lists.apply(
        lambda r: int(r["votes_for_threshold"] + r["compensation_votes"]) if bool(r["threshold_eligible"]) else 0,
        axis=1,
    )

    # Minority preferential quota is based on qualifying party-list votes after
    # compensation plus all valid minority-list votes, divided by 93 and then 4.
    if flags["minority_mandate"] == "include":
        party_votes_for_quota = int(lists.loc[lists["threshold_eligible"], "votes_for_allocation"].sum())
        preferential_quota = (party_votes_for_quota + minority_total) // (int(config["national_list_seats"]) * 4)
        minority["preferential_quota"] = preferential_quota
        minority["preferential_mandate"] = minority["votes"] >= preferential_quota
        minority["minority_5pct_threshold"] = minimum_votes_for_threshold(threshold_denominator, 5)
        minority["eligible_for_dhondt"] = minority.apply(
            lambda r: bool(r["preferential_mandate"]) and (
                flags["threshold"] == "no" or int(r["votes"]) >= int(r["minority_5pct_threshold"])
            ), axis=1,
        )
        minority["votes_for_dhondt"] = minority.apply(
            lambda r: max(0, int(r["votes"]) - preferential_quota) if bool(r["preferential_mandate"]) else 0,
            axis=1,
        )
        preferential_by_code = {
            str(r["minority_code"]): int(bool(r["preferential_mandate"]))
            for _, r in minority.iterrows()
        }
        preferential_count = sum(preferential_by_code.values())
    else:
        preferential_quota = None
        minority["preferential_quota"] = ""
        minority["preferential_mandate"] = False
        minority["minority_5pct_threshold"] = minimum_votes_for_threshold(threshold_denominator, 5)
        minority["eligible_for_dhondt"] = False
        minority["votes_for_dhondt"] = 0
        preferential_by_code = {str(r["minority_code"]): 0 for _, r in minority.iterrows()}
        preferential_count = 0

    seats_to_allocate = int(config["national_list_seats"]) - int(preferential_count)
    entities: list[dict[str, Any]] = []
    # Use an optional NVI list serial field if the preprocessed metadata includes it.
    for _, row in lists.iterrows():
        if bool(row["threshold_eligible"]):
            serial_value = row["list_code"]
            serial_source = "list_code"
            if "list_serial_number" in list_meta.columns and str(list_meta.loc[list_meta["list_code"] == row["list_code"], "list_serial_number"].iloc[0]).strip():
                serial_value = str(list_meta.loc[list_meta["list_code"] == row["list_code"], "list_serial_number"].iloc[0]).strip()
                serial_source = "list_serial_number"
            entities.append({
                "entity_type": "party_list",
                "entity_code": str(row["list_code"]),
                "entity_name": str(row["short_name"]),
                "votes": int(row["votes_for_allocation"]),
                "serial": str(serial_value).zfill(6),
                "serial_source": serial_source,
            })
    for _, row in minority.iterrows():
        if bool(row["eligible_for_dhondt"]):
            entities.append({
                "entity_type": "minority_list",
                "entity_code": str(row["minority_code"]),
                "entity_name": str(row["minority_name"]),
                "votes": int(row["votes_for_dhondt"]),
                "serial": "999999" + str(row["minority_code"]),
                "serial_source": "minority_serial_not_supplied",
            })

    dhondt, list_seat_counts, tie_info = allocate_list_seats(entities, seats_to_allocate, flags["list_allocation"])
    lists["list_mandates"] = lists["list_code"].map(lambda c: int(list_seat_counts.get(c, 0)))

    smd_by_code = constituencies.groupby("winner_party_code").size().to_dict()
    other_smd = int(smd_by_code.get("-1", 0))
    lists["smd_mandates"] = lists["list_code"].map(lambda c: int(smd_by_code.get(c, 0)))
    lists["total_mandates"] = lists["smd_mandates"] + lists["list_mandates"]

    # Append non-list and national-minority rows to the consolidated mandates table.
    party_results = lists.copy()
    party_results.insert(0, "entity_type", "party_list")
    if other_smd:
        party_results = pd.concat([party_results, pd.DataFrame([{
            "entity_type": "other_or_independent",
            "list_code": "-1",
            "list_name": "Candidates not affiliated with a national party list",
            "short_name": "Other / independent",
            "domestic_votes": 0,
            "postal_votes": 0,
            "postal_votes_used": 0,
            "votes_for_threshold": 0,
            "threshold_pct": 0,
            "threshold_votes_required": 0,
            "threshold_eligible": False,
            "compensation_votes": int(compensation_by_code.get("-1", 0)),
            "votes_for_allocation": 0,
            "smd_mandates": other_smd,
            "list_mandates": 0,
            "total_mandates": other_smd,
        }])], ignore_index=True)

    minority_counts = Counter()
    for code_key, count in list_seat_counts.items():
        if code_key not in set(lists["list_code"]):
            minority_counts[code_key] = count
    for _, r in minority.iterrows():
        code_key = str(r["minority_code"])
        pref = int(bool(r["preferential_mandate"]))
        dhondt_count = int(minority_counts.get(code_key, 0))
        if pref or dhondt_count:
            party_results = pd.concat([party_results, pd.DataFrame([{
                "entity_type": "minority_list",
                "list_code": f"MIN-{code_key}",
                "list_name": str(r["minority_name"]),
                "short_name": str(r["minority_name"]),
                "domestic_votes": 0,
                "postal_votes": 0,
                "postal_votes_used": 0,
                "votes_for_threshold": int(r["votes"]),
                "threshold_pct": 5,
                "threshold_votes_required": int(r["minority_5pct_threshold"]),
                "threshold_eligible": bool(r["eligible_for_dhondt"]),
                "compensation_votes": 0,
                "votes_for_allocation": int(r["votes_for_dhondt"]),
                "smd_mandates": 0,
                "list_mandates": pref + dhondt_count,
                "total_mandates": pref + dhondt_count,
            }])], ignore_index=True)

    # Independent candidates are not distinguishable from candidates of other
    # non-list organisations using party_code=-1 alone. Keep the precise winner
    # names, but label the group conservatively.
    non_list_winners = constituencies[constituencies["winner_party_code"] == "-1"].copy()
    constituency_labels = dict(zip(lists["list_code"], lists["short_name"]))
    constituencies["winner_party_short_name"] = constituencies["winner_party_code"].map(
        lambda c: "Independent / other non-list candidate" if c == "-1" else constituency_labels.get(c, c)
    )
    candidate_detail["party_short_name"] = candidate_detail["party_code"].map(
        lambda c: "Independent / other non-list candidate" if c == "-1" else constituency_labels.get(c, c)
    )

    # Baseline checks are meaningful only under all statutory defaults, including
    # single-round plurality in constituencies.
    is_default = flags == FLAG_DEFAULTS
    benchmark = config["official_benchmark"]
    direct_vote_checks = {}
    for list_code, official_votes in benchmark["national_list_votes_including_postal"].items():
        found = lists.loc[lists["list_code"] == list_code, "votes_for_threshold"]
        computed = int(found.iloc[0]) if len(found) else 0
        direct_vote_checks[list_code] = {"computed": computed, "official_nvi": int(official_votes), "matches": computed == int(official_votes)}

    smd_checks = {}
    for list_code, official_seats in benchmark["smd_mandates"].items():
        computed = int(smd_by_code.get(list_code, 0))
        smd_checks[list_code] = {"computed": computed, "official_nvi": int(official_seats), "matches": computed == int(official_seats)}
    list_checks = {}
    for list_code, official_seats in benchmark["party_list_mandates"].items():
        computed = int(lists.loc[lists["list_code"] == list_code, "list_mandates"].iloc[0])
        list_checks[list_code] = {"computed": computed, "official_nvi": int(official_seats), "matches": computed == int(official_seats)}
    minority_checks = {}
    for minority_code, official_seats in benchmark["minority_mandates"].items():
        computed = int(minority_counts.get(minority_code, 0)) + int(preferential_by_code.get(minority_code, 0))
        minority_checks[minority_code] = {"computed": computed, "official_nvi": int(official_seats), "matches": computed == int(official_seats)}

    total_seats = int(party_results["total_mandates"].sum())
    invariants = {
        "constituencies_match_config": len(constituencies) == int(config["smd_seats"]),
        "total_smd_mandates": int(constituencies.shape[0]),
        "total_national_list_mandates": int(lists["list_mandates"].sum()) + sum(
            int(x) for x in minority_counts.values()
        ) + preferential_count,
        "total_mandates": total_seats,
        "total_mandates_match_config": total_seats == int(config["total_mandates"] if "total_mandates" in config else 199),
    }
    quota_matches = (preferential_quota == benchmark.get("preferential_minority_quota")) if preferential_quota is not None else False
    default_checks_pass = (
        all(x["matches"] for x in direct_vote_checks.values())
        and all(x["matches"] for x in smd_checks.values())
        and all(x["matches"] for x in list_checks.values())
        and all(x["matches"] for x in minority_checks.values())
        and quota_matches
        and invariants["constituencies_match_config"]
        and invariants["total_mandates_match_config"]
    )
    validation = {
        "year": int(year),
        "election_date": config["election_date"],
        "flags": flags,
        "official_baseline_validation_applicable": bool(is_default),
        "official_baseline_validation": "PASS" if (is_default and default_checks_pass) else ("NOT_APPLICABLE_COUNTERFACTUAL" if not is_default else "FAIL"),
        "overall_default_baseline_match": bool(is_default and default_checks_pass),
        "input_quality": quality,
        "calculation": {
            "threshold_denominator": threshold_denominator,
            "minority_valid_votes": minority_total,
            "preferential_minority_quota": preferential_quota,
            "preferential_minority_mandates": preferential_count,
            "national_list_seats_available_for_divisor_allocation": seats_to_allocate,
            "compensation_votes_by_party_code": compensation_by_code,
            "list_allocation_tie_info": tie_info,
            "constituency_runoff_model": runoff_info,
        },
        "official_checks": {
            "national_list_votes_including_postal": direct_vote_checks,
            "smd_mandates": smd_checks,
            "party_list_mandates": list_checks,
            "minority_mandates": minority_checks,
            "preferential_minority_quota": {
                "computed": preferential_quota,
                "official_nvi": benchmark.get("preferential_minority_quota"),
                "matches": quota_matches,
            },
        },
        "invariants": invariants,
        "official_sources": config.get("official_sources", []),
        "notes": [
            "party_code=-1 means no national party list in list_metadata; it may include independent candidates and candidates nominated by other organisations, so the model does not label all such candidates as independents.",
            "The default threshold setting applies year/list-specific legal thresholds configured in config/elections/<year>.json (5%, 10%, or 15%), not a flat 5% for every list.",
            "Where official list_serial_number is absent, list_code is used as a deterministic list-allocation tie-break fallback.",
            "Proportional allocation uses a Hare quota over the eligible list entities and the actual number of national-list seats remaining after any preferential minority mandate. It first assigns floor(seats * entity_votes / total_eligible_votes), then distributes remaining seats by largest fractional remainder.",
            "In two-round constituency mode, the top two first-round candidates advance. All first-round voters are assumed to turn out again. Eliminated-candidate voters transfer using the configured single-peaked party axis; unplaced peaks/finalists are split 50/50 and explicitly reported.",
            "Compensation remains calculated from first-round votes when the two-round constituency rule is selected: all first-round losing-candidate votes plus (when enabled) the first-round plurality leader's surplus. This keeps compensation and constituency-rule flags orthogonal and is a counterfactual convention, not a claim about a historical Hungarian two-round compensation law.",
        ],
    }

    # Save outputs to a scenario-specific folder so runs never overwrite one another.
    scenario = "__".join([
        f"comp-{flags['compensation']}",
        f"threshold-{flags['threshold']}",
        f"allocation-{flags['list_allocation']}",
        f"postal-{flags['postal_votes']}",
        f"minority-{flags['minority_mandate']}",
        f"constituency-{flags['constituency_rule']}",
    ])
    out_dir = output_root / year / scenario
    out_dir.mkdir(parents=True, exist_ok=True)

    write_csv(constituencies, out_dir / "constituency_results.csv")
    write_csv(candidate_detail, out_dir / "candidate_compensation_detail.csv")
    write_csv(non_list_winners, out_dir / "non_list_constituency_winners.csv")
    write_csv(lists, out_dir / "national_list_calculation.csv")
    write_csv(minority, out_dir / "minority_list_calculation.csv")
    write_csv(dhondt, out_dir / "list_allocation.csv")
    write_csv(party_results, out_dir / "mandates_by_party.csv")
    (out_dir / "validation_report.json").write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nHungary {year} election simulation")
    print("=" * (31 + len(year)))
    print(f"Constituencies processed: {len(constituencies)}")
    print(f"Candidate votes: {int(candidate_detail['votes'].sum()):,}")
    print(f"Domestic party-list votes: {int(lists['domestic_votes'].sum()):,}")
    print(f"Postal party-list votes (available): {int(lists['postal_votes'].sum()):,}")
    print(f"Postal party-list votes (used): {int(lists['postal_votes_used'].sum()):,}")
    print(f"Minority-list valid votes: {minority_total:,}")
    print(f"Threshold denominator: {threshold_denominator:,}")
    print(f"Minority preferential quota: {'not applied' if preferential_quota is None else f'{preferential_quota:,}'}")
    print(f"Constituency rule: {flags['constituency_rule']}")
    print(f"List allocation: {flags['list_allocation']}")
    if flags["constituency_rule"] == "two-round":
        print(f"Unmapped first-preference votes split 50/50: {runoff_info['eliminated_candidate_votes_with_unmapped_peak_split_50_50']:,}")
        print(f"Unmapped-finalist fallback votes split 50/50: {runoff_info['eliminated_candidate_votes_due_to_unmapped_finalist_split_50_50']:,}")
    print("\nMandates")
    print(party_results[["entity_type", "short_name", "smd_mandates", "list_mandates", "total_mandates"]].to_string(index=False))
    print(f"\nOfficial baseline validation: {validation['official_baseline_validation']}")
    print(f"Output: {out_dir}")
    if is_default and not default_checks_pass:
        print(json.dumps(validation["official_checks"], ensure_ascii=False, indent=2), file=sys.stderr)
    return validation


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def main() -> int:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Simulate Hungary's 2018, 2022 and 2026 parliamentary elections.")
    parser.add_argument("--year", default="all", help="Election year (matching config/elections/<year>.json), or 'all' (default).")
    default_data_candidates = [
        project_root / "election_data" / "processed",
        project_root / "election_data" / "processed",
    ]
    default_data_root = next((candidate for candidate in default_data_candidates if candidate.exists()), default_data_candidates[0])
    parser.add_argument("--data-root", type=Path, default=default_data_root)
    parser.add_argument("--config-root", type=Path, default=project_root / "config" / "elections")
    parser.add_argument("--output-root", type=Path, default=project_root / "results")
    parser.add_argument("--compensation", choices=["winner+loser", "loser", "none"], default="winner+loser")
    parser.add_argument("--threshold", choices=["yes", "no"], default="yes")
    parser.add_argument("--list-allocation", choices=["dhondt", "webster", "proportional"], default="dhondt")
    parser.add_argument("--postal-votes", choices=["include", "exclude"], default="include")
    parser.add_argument("--minority-mandate", choices=["include", "exclude"], default="include")
    parser.add_argument(
        "--constituency-rule",
        choices=["plurality", "two-round"],
        default="plurality",
        help="plurality (default) or counterfactual two-round plurality with single-peaked transfers.",
    )
    args = parser.parse_args()

    flags = {
        "compensation": args.compensation,
        "threshold": args.threshold,
        "list_allocation": args.list_allocation,
        "postal_votes": args.postal_votes,
        "minority_mandate": args.minority_mandate,
        "constituency_rule": args.constituency_rule,
    }
    if args.year == "all":
        years = sorted(p.stem for p in args.config_root.glob("*.json"))
        if not years:
            parser.error(f"No election configuration JSON files found in {args.config_root}")
    else:
        years = [args.year]
        if not (args.config_root / f"{args.year}.json").exists():
            parser.error(f"No election rules configuration exists for year {args.year!r}")
    failures = []
    for year in years:
        try:
            result = run_election(year, args.data_root.resolve(), args.config_root.resolve(), args.output_root.resolve(), flags)
            if result["official_baseline_validation"] == "FAIL":
                failures.append(year)
        except Exception as exc:
            print(f"ERROR processing {year}: {exc}", file=sys.stderr)
            failures.append(year)
    return 2 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
