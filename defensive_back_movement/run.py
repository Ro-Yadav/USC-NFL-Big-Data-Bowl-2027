"""Reproduce the defensive back movement presentation from the organizer archive."""

import argparse
from pathlib import Path

import pandas as pd

from . import (
    combine_phase_discovery,
    focused_validation,
    position_followup,
    presentation_data,
    role_reanalysis,
    sequence_discovery,
    stage1_validation,
    stage2_validation,
    transition_cost,
    transition_validation,
)
from .game_partitions import rookie_forward_speed_games
from .ingest import extract, resolve_clocks
from .measure import combine_events, nfl_events
from .movement_profile import read_inputs
from .paths import CACHE, MEASUREMENTS_DIR


def measure_openings():
    transition_cost.OUT.mkdir(parents=True, exist_ok=True)
    openings, straight = transition_cost.measure_opening_windows()
    openings.to_parquet(transition_cost.OUT / "opening_targets.parquet", index=False)
    straight.to_parquet(transition_cost.OUT / "forward_windows.parquet", index=False)

    transition_validation.OUT.mkdir(parents=True, exist_ok=True)
    windows = transition_validation.enrich()
    windows.to_parquet(transition_validation.OUT / "windows.parquet", index=False)
    screens = [
        ("same approach speed", ["situation"], False, False),
        ("same coverage and approach speed", ["situation", "team_coverage_type"], False, False),
        ("strict opening and approach speed", ["situation"], True, False),
        ("past speed only", ["situation"], False, True),
    ]
    pairs = [
        transition_validation.matched_pairs(windows, name, exact, strict=strict, past_only=past)
        for name, exact, strict, past in screens
    ]
    pd.concat(pairs, ignore_index=True).to_csv(transition_validation.OUT / "pairs.csv", index=False)


def analyze_results():
    combine, pooled_events = read_inputs()
    combine["role"] = position_followup.role_name(combine.nfl_position)
    labeled = pooled_events.merge(combine[["nfl_id", "role"]], on="nfl_id", validate="m:1")
    role_reanalysis.demand_rates(labeled, combine)
    events = sequence_discovery.add_posture(labeled[labeled.role.isin(role_reanalysis.ROLES)])
    sequence_discovery.OUT.mkdir(parents=True, exist_ok=True)
    posture_tables = sequence_discovery.summarize_postures(events)
    for name, table in zip(
        ("posture_by_assignment", "movement_sequence_metrics", "posture_role_differences"),
        posture_tables,
        strict=True,
    ):
        table.to_csv(sequence_discovery.OUT / f"{name}.csv", index=False)
    print("Position and coverage summaries complete", flush=True)

    measure_openings()
    stage1_validation.run(combine, events)
    print("Matched movement comparisons complete", flush=True)

    # The original pooled Box fit included defensive backs without a CB or safety designation.
    speed_games = rookie_forward_speed_games()
    correlations, differences, adjusted = position_followup.candidate_correlations(
        combine, pooled_events, speed_games
    )
    predictions, comparison = position_followup.candidate_predictions(combine, adjusted)
    position_followup.OUT.mkdir(parents=True, exist_ok=True)
    for name, table in (
        ("box_exit_by_game_group", correlations),
        ("role_correlation_differences", differences),
        ("box_exit_predictions", predictions),
        ("box_exit_model_comparison", comparison),
    ):
        table.to_csv(position_followup.OUT / f"{name}.csv", index=False)

    presentation_data.OUT.mkdir(parents=True, exist_ok=True)
    presentation_data.export_trajectory()
    presentation_data.export_scatter(combine, adjusted)
    print("Box-drill checks and chart data complete", flush=True)

    combine_phase_discovery.combine_phases(combine)
    combine_phase_discovery.profiles(events, speed_games)
    features = pd.read_csv(sequence_discovery.OUT / "combine_phase_player_features.csv").set_index(
        "nfl_id"
    )
    profiles = pd.read_csv(sequence_discovery.OUT / "nfl_phase_target_profiles.csv")
    associations, comparisons = focused_validation.associations(combine, profiles, features)
    associations.to_csv(sequence_discovery.OUT / "focused_associations.csv", index=False)
    comparisons.to_csv(
        sequence_discovery.OUT / "focused_common_cohort_comparisons.csv", index=False
    )
    stage2_validation.run(combine, events, profiles)
    print("Period-specific associations and Combine phase checks complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="NFL Big Data Bowl 2027 ZIP")
    args = parser.parse_args()
    archive = args.archive.expanduser().resolve()
    if not archive.is_file():
        parser.error(f"archive file does not exist: {archive}")

    extract(archive, CACHE)
    resolve_clocks(CACHE)
    MEASUREMENTS_DIR.mkdir(parents=True, exist_ok=True)
    combine_events(archive, MEASUREMENTS_DIR)
    nfl_events(MEASUREMENTS_DIR)
    analyze_results()


if __name__ == "__main__":
    main()
