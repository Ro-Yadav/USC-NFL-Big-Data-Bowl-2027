"""Reconcile tracking event reports at the snap level."""

import numpy as np
import pandas as pd

SNAP = {"ball_snap", "snap_direct"}
THROW = {"pass_forward", "pass_shovel"}
HARD_END = {
    "tackle",
    "out_of_bounds",
    "pass_outcome_incomplete",
    "touchdown",
    "pass_outcome_touchdown",
    "touchback",
    "safety",
}
SACK_CONTINUATION = {
    "qb_strip_sack",
    "fumble",
    "fumble_offense_recovered",
    "fumble_defense_recovered",
    "lateral",
    *THROW,
}
RUN = {"run", "run_attempt", "handoff", "qb_sneak"}
PASS_OUTCOMES = {"C", "I", "IN", "S"}
PASS_EVENTS = {
    "pass_outcome_caught",
    "pass_outcome_incomplete",
    "pass_outcome_interception",
    "pass_outcome_touchdown",
    "qb_sack",
    "qb_strip_sack",
}
KEY = ["game_id", "play_id"]
BANDS = ["<3 s", "3–<5 s", "5–<7 s", "7+ s"]
SNAP_PATTERN = r"\b(?:punts?|kicks? off|field goal (?:is|attempt)|extra point (?:is|attempt))\b"
RUN_PATTERN = r"\b(?:left|right) (?:end|guard|tackle)\b|\bup the middle\b|\bscrambles?\b"
PASS_PATTERN = r"\b(?:pass (?:short|deep|incomplete|complete|intended|to)|sacked)\b"
KICK_EVENTS = {"field_goal_attempt", "punt", "kickoff", "kickoff_land"}


def seconds(end, start):
    return (end - start).total_seconds() if pd.notna(end) and pd.notna(start) else np.nan


def named_clock(reports, origin=None):
    distinct = reports.time.dropna().unique()
    if reports.empty:
        return pd.NaT, "missing marker", 0
    if reports.time.isna().any():
        return pd.NaT, "invalid marker time", len(distinct)
    if len(distinct) != 1:
        return pd.NaT, "conflicting marker times", len(distinct)
    stamp = pd.Timestamp(distinct[0])
    if origin is not None:
        if pd.isna(origin):
            return pd.NaT, "no usable snap", 1
        if stamp <= origin:
            return pd.NaT, "marker at or before snap", 1
    return stamp, "usable", 1


def clock_resolution(reports, pass_result, last_track, *, throw_applicable=True):
    tags = set(reports.event)
    snap_reports = reports.loc[reports.event.isin(SNAP)]
    throw_reports = reports.loc[reports.event.isin(THROW)]
    end_reports = reports.loc[reports.event.isin(HARD_END)]
    sack = reports.loc[reports.event.eq("qb_sack")]
    sack_without_continuation = pass_result == "S" and not tags.intersection(SACK_CONTINUATION)
    if end_reports.empty and sack_without_continuation:
        end_reports = sack
    snap, snap_status, snap_times = named_clock(snap_reports)
    throw, throw_status, throw_times = named_clock(throw_reports, snap)
    if not throw_applicable:
        throw, throw_status = pd.NaT, "no throw expected"
    end, end_status, end_times = named_clock(end_reports, snap)
    # A timing contradiction invalidates the clocks involved and leaves the recording clock intact.
    if pd.notna(end) and pd.notna(throw) and throw > end:
        throw, end = pd.NaT, pd.NaT
        throw_status = end_status = "throw after terminal marker"
    first_candidate = end_reports.time.min()
    # Bound post-snap movement before the earliest plausible terminal time when the end is disputed.
    # A contradictory pre-snap candidate is ignored for this bound.
    if pd.notna(snap) and pd.notna(first_candidate) and first_candidate <= snap:
        first_candidate = end_reports.loc[end_reports.time.gt(snap), "time"].min()
    return {
        "snap_time": snap,
        "snap_status": snap_status,
        "snap_distinct_times": snap_times,
        "end_time": end,
        "end_status": end_status,
        "end_distinct_times": end_times,
        "throw_time": throw,
        "throw_status": throw_status,
        "throw_distinct_times": throw_times,
        "first_end_candidate": first_candidate,
        "snap_to_end_s": seconds(end, snap),
        "snap_to_throw_s": seconds(throw, snap),
        "snap_to_last_frame_s": seconds(last_track, snap),
        "last_tracked_frame": last_track,
        "snap_reports": len(snap_reports),
        "snap_reporting_tracks": snap_reports.nfl_id.nunique(),
        "end_reports": len(end_reports),
        "end_reporting_tracks": end_reports.nfl_id.nunique(),
        "throw_reports": len(throw_reports),
        "throw_reporting_tracks": throw_reports.nfl_id.nunique(),
        "end_markers": "|".join(sorted(set(end_reports.event))),
        "observed_markers": "|".join(sorted(tags)),
    }


def play_kind(tags, result, has_rush, special_description, run_description, pass_description=False):
    """Prefer play-level result codes over ambiguous actions like a handoff."""
    if special_description or tags.intersection(KICK_EVENTS):
        return "special teams", "kick evidence"
    if result == "R":
        return "run", "scramble"
    if result in PASS_OUTCOMES:
        return "pass", {"C": "completion", "I": "incompletion", "IN": "interception", "S": "sack"}[
            result
        ]
    if "qb_spike" in tags:
        return "pass", "spike"
    if "qb_kneel" in tags:
        return "run", "kneel"
    if tags.intersection(PASS_EVENTS) or pass_description:
        return "pass", "tracking or description pass evidence"
    if has_rush or run_description:
        return "run", "other recorded rush"
    if tags.intersection(THROW):
        return "pass", "tracking or description pass evidence"
    if tags.intersection(RUN):
        return "run", "other recorded rush"
    return "other or unknown", "unclassified"


def play_clocks(context, events, recordings, defenders):
    grouped = {key: rows for key, rows in events.groupby(KEY, sort=False)}
    missing = events.iloc[:0]
    available = recordings.groupby(KEY, as_index=False).agg(
        last=("last", "max"), recorded_tracks=("frames", "size")
    )
    observed_keys = defenders[KEY].drop_duplicates()
    plays = context.merge(observed_keys, on=KEY, validate="1:1").merge(
        available, on=KEY, validate="1:1"
    )
    plays["kick_description"] = plays.play_description.str.contains(
        SNAP_PATTERN, case=False, regex=True, na=False
    )
    plays["run_description"] = plays.play_description.str.contains(
        RUN_PATTERN, case=False, regex=True, na=False
    )
    plays["pass_description"] = plays.play_description.str.contains(
        PASS_PATTERN, case=False, regex=True, na=False
    )
    rows = []
    for play in plays.itertuples(index=False):
        key = (play.game_id, play.play_id)
        reports = grouped.get(key, missing)
        result = play.pass_result if pd.notna(play.pass_result) else None
        kind, subtype = play_kind(
            set(reports.event),
            result,
            play.has_rush_stat,
            play.kick_description,
            play.run_description,
            play.pass_description,
        )
        info = clock_resolution(
            reports,
            result,
            play.last,
            throw_applicable=kind == "pass" and subtype not in {"sack", "spike"},
        )
        rows.append({**info, "play_type": kind, "play_subtype": subtype})
    plays = pd.concat([plays.drop(columns="last"), pd.DataFrame(rows)], axis=1)
    plays["duration_band"] = pd.cut(
        plays.snap_to_end_s, [0, 3, 5, 7, np.inf], labels=BANDS, right=False
    )
    multi = events.dropna(subset=["time"]).drop_duplicates([*KEY, "nfl_id", "event", "time"])
    per_tag = multi.groupby([*KEY, "event"]).agg(
        distinct_times=("time", "nunique"), tracks=("nfl_id", "nunique")
    )
    # Check whether ambiguity exists between tracks or inside an individual track.
    per_track = multi.groupby([*KEY, "event", "nfl_id"], dropna=False).time.nunique()
    per_tag["maximum_times_on_one_track"] = per_track.groupby(level=[0, 1, 2]).max()
    conflicts = per_tag.loc[per_tag.distinct_times.gt(1)].reset_index()
    return plays, conflicts
