"""Measure candidate defensive-back turns and their pre-throw and exit windows."""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .ingest import read_archive
from .paths import CACHE, KEY, SEASONS

DT = 0.1

NAT = np.iinfo(np.int64).min

DB_POSITIONS = ["CB", "FS", "SS", "DB"]


def stamps(series):
    return series.to_numpy(dtype="datetime64[ns]").astype("int64")


def signed_angle(a, b):
    return np.degrees(
        np.arctan2(a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0], np.sum(a * b, axis=-1))
    )


def unit_o(degrees):
    # NFL tracking angles: 90 degrees is +x, zero is +y.
    radians = np.radians(degrees)
    return np.column_stack([np.sin(radians), np.cos(radians)])


def contiguous(times, xy):
    unique = ~pd.Index(times).duplicated(keep=False)
    ids = np.flatnonzero(unique & np.isfinite(xy).all(axis=1) & (times != NAT))
    return np.split(ids, np.flatnonzero(np.diff(times[ids]) != 100_000_000) + 1)


def native_velocity(xy):
    # Symmetric 0.4-second displacement yields a common native-time estimate.
    v = np.full_like(xy, np.nan, dtype=float)
    v[2:-2] = (xy[4:] - xy[:-4]) / 0.4
    return v


def crossing_times(vectors, incoming, outgoing, center):
    """Find ordered 10/90% crossings near the candidate at native resolution."""
    change = signed_angle(incoming, outgoing)
    if abs(change) < 1:
        return None
    indices = np.arange(center - 4, center + 5)
    progress = signed_angle(incoming, vectors[indices]) / change
    if not np.isfinite(progress).all():
        return None
    start = np.flatnonzero(progress >= 0.1)
    if not len(start):
        return None
    end = np.flatnonzero((progress >= 0.9) & (np.arange(len(indices)) > start[0]))
    if not len(end) or start[0] == 0:
        return None
    return int(indices[start[0]]), int(indices[end[0]])


def exit_metrics(xy, v, speed, end, axis):
    projected = v @ axis
    out = {"exit_speed": projected[end]}
    for frames in (3, 5, 10):
        target = end + frames
        label = f"{frames / 10:.1f}"
        valid = target < len(xy) - 2
        status = "complete" if valid else "window incomplete"
        if valid:
            angles = abs(signed_angle(axis, v[end : target + 1]))
            bad = (angles > 25) | (speed[end : target + 1] < 0.5)
            if (bad[:-1] & bad[1:]).any():
                status = "exit heading changes or movement stalls"
        out[f"exit_status_{label}"] = status
        out[f"exit_distance_{label}"] = (
            float((xy[target] - xy[end]) @ axis) if status == "complete" else np.nan
        )
        out[f"exit_gain_{label}"] = (
            projected[target] - projected[end] if status == "complete" else np.nan
        )
    out["late_gain"] = out["exit_gain_1.0"] - out["exit_gain_0.5"]
    sustained = (projected >= 5) & (abs(signed_angle(axis, v)) <= 25)
    hits = np.flatnonzero(sustained[:-2] & sustained[1:-1] & sustained[2:])
    hits = hits[(hits >= end) & (hits <= end + 15)]
    out["time_to_5"] = (hits[0] - end) * DT if len(hits) else np.nan
    out["threshold_status"] = (
        "reached"
        if len(hits)
        else ("not reached in observed window" if end + 17 < len(xy) - 2 else "window incomplete")
    )
    return out


def events_on_segment(xy, times, orientation=None, field_sign=None, threshold=45):
    """Both heading-change and orientation-change candidates use the same local window."""
    if len(xy) < 15:
        return []
    v = native_velocity(xy)
    speed = np.linalg.norm(v, axis=1)
    j = np.arange(6, len(xy) - 6)
    before = v[j[:, None] + np.array([-4, -3, -2])].mean(axis=1)
    after = v[j[:, None] + np.array([2, 3, 4])].mean(axis=1)
    entry = np.linalg.norm(before, axis=1)
    outgoing = np.linalg.norm(after, axis=1)
    angle = abs(signed_angle(before, after))
    path = (entry >= 1) & (outgoing >= 1) & (angle >= threshold)
    rotation = np.full(len(j), np.nan)
    body_before = np.full_like(before, np.nan)
    body_after = np.full_like(after, np.nan)
    body = None
    if orientation is not None:
        body = unit_o(orientation)
        body_before = body[j[:, None] + np.array([-4, -3, -2])].mean(axis=1)
        body_after = body[j[:, None] + np.array([2, 3, 4])].mean(axis=1)
        rotation = abs(signed_angle(body_before, body_after))
    facing_valid = (np.linalg.norm(body_before, axis=1) >= 0.85) & (
        np.linalg.norm(body_after, axis=1) >= 0.85
    )
    rotates = facing_valid & (rotation >= threshold) & (outgoing >= 1)
    # A separate acceleration onset branch for a stable, low-speed partially open position.
    field_facing = (
        abs(signed_angle(np.array([-field_sign, 0]), body_before))
        if field_sign
        else np.full(len(j), np.nan)
    )
    burst = (
        facing_valid
        & (field_facing >= 35)
        & (field_facing <= 145)
        & (entry < 1.5)
        & (outgoing >= 2)
        & (outgoing - entry >= 1)
    )
    strength = np.maximum(np.where(path, angle, 0), np.where(rotates, rotation, 0))
    strength = np.maximum(strength, np.where(burst, threshold + outgoing - entry, 0))
    peaks, _ = find_peaks(np.r_[0, strength, 0], height=threshold, distance=9)
    rows = []
    for k in peaks - 1:
        if not 0 <= k < len(j):
            continue
        center = j[k]
        mode = (
            "path and body"
            if path[k] and rotates[k]
            else "path only"
            if path[k]
            else "body only"
            if rotates[k]
            else "low-speed burst"
        )
        if mode == "low-speed burst":
            start, end = center - 2, center + 2
        else:
            use_body = rotates[k] and (not path[k] or rotation[k] > angle[k])
            source, a, b = (
                (body, body_before[k], body_after[k]) if use_body else (v, before[k], after[k])
            )
            crossings = crossing_times(source, a, b, center)
            if crossings is None:
                rows.append(
                    {
                        "center_ns": int(times[center]),
                        "mode": mode,
                        "status": "no ordered alignment crossings",
                    }
                )
                continue
            start, end = crossings
        axis = after[k] / outgoing[k]
        if not np.isfinite(speed[start : end + 1]).all():
            continue
        gap = (
            abs(signed_angle(body_before[k], before[k]))
            if facing_valid[k] and entry[k] >= 1
            else np.nan
        )
        facing = field_facing[k] if facing_valid[k] else np.nan
        posture = (
            "partially open"
            if 35 <= facing <= 145
            else "square backpedal"
            if facing < 35 and gap > 120
            else "other facing"
            if np.isfinite(facing)
            else "unknown facing"
        )
        depth = axis[0] * field_sign if field_sign else np.nan
        exit_type = (
            "downfield"
            if depth >= 0.5
            else "downhill"
            if depth <= -0.5
            else "lateral"
            if np.isfinite(depth)
            else "unknown"
        )
        family = (
            f"{posture} to {exit_type}"
            if posture in ["partially open", "square backpedal"]
            else "other"
        )
        braking = max(0.0, -np.diff(speed[center - 4 : end + 1]).min() / DT)
        row = {
            "center_ns": int(times[center]),
            "start_ns": int(times[start]),
            "end_ns": int(times[end]),
            "mode": mode,
            "status": "included",
            "posture": posture,
            "exit_direction": exit_type,
            "family": family,
            "entry_speed": entry[k],
            "turn_angle": angle[k] if entry[k] >= 1 else np.nan,
            "body_rotation": rotation[k] if facing_valid[k] else np.nan,
            "facing_field": facing,
            "facing_travel": gap,
            "exit_facing_travel": abs(signed_angle(body_after[k], after[k]))
            if facing_valid[k]
            else np.nan,
            "exit_facing_field": abs(signed_angle(np.array([-field_sign, 0]), body_after[k]))
            if field_sign and facing_valid[k]
            else np.nan,
            "entry_facing_span": float(
                np.ptp(signed_angle(body_before[k], body[center - 4 : center - 1]))
            )
            if facing_valid[k]
            else np.nan,
            "exit_facing_span": float(
                np.ptp(signed_angle(body_after[k], body[center + 2 : center + 5]))
            )
            if facing_valid[k]
            else np.nan,
            "exit_depth_component": depth,
            "turn_duration": (end - start) * DT,
            "peak_braking": braking,
            "speed_loss": (entry[k] - speed[start : end + 1].min()) / entry[k]
            if entry[k] >= 1
            else np.nan,
            "speed_retained": speed[start : end + 1].mean() / entry[k] if entry[k] >= 1 else np.nan,
            "signed_path_turn": signed_angle(before[k], after[k]) if entry[k] >= 1 else np.nan,
        }
        row.update(exit_metrics(xy, v, speed, end, axis))
        # A fixed clock from transition initiation measures ground gained during
        # the rotation as well as the exit. It includes time spent transitioning.
        for frames in (6, 8, 10):
            target = start + frames
            label = f"{frames / 10:.1f}"
            valid = end <= target < len(xy) - 2
            if valid:
                aligned = (abs(signed_angle(axis, v[end : target + 1])) <= 25) & (
                    speed[end : target + 1] >= 0.5
                )
                valid = not ((~aligned[:-1]) & (~aligned[1:])).any()
            row[f"drive_distance_{label}"] = (
                float((xy[target] - xy[start]) @ axis) if valid else np.nan
            )
            row[f"drive_velocity_{label}"] = float(v[target] @ axis) if valid else np.nan
        rows.append(row)
    return rows


def measure_track(times, xy, orientation=None, field_sign=None, threshold=45):
    out = []
    for ids in contiguous(times, xy):
        out.extend(
            events_on_segment(
                xy[ids],
                times[ids],
                None if orientation is None else orientation[ids],
                field_sign,
                threshold,
            )
        )
    return out


def nfl_events(output, threshold=45):
    clocks = pd.read_parquet(CACHE / "snaps.parquet")
    metadata = pd.read_parquet(CACHE / "defenders.parquet")
    # Passes with a known pre-throw clock; other play types remain in the eligibility audit.
    clock_cols = [
        "game_id",
        "play_id",
        "snap_time",
        "throw_time",
        "first_end_candidate",
        "play_direction",
        "play_type",
        "week",
    ]
    rows, audit = [], []
    for season in SEASONS:
        raw = pd.read_parquet(CACHE / f"tracks_{season}.parquet")
        tagged = (
            raw.merge(clocks.loc[clocks.season.eq(season), clock_cols], on=KEY[:2], validate="m:1")
            .sort_values(KEY + ["time"])
            .reset_index(drop=True)
        )
        times = stamps(tagged.time)
        snap = stamps(tagged.snap_time)
        throw = stamps(tagged.throw_time)
        terminal = stamps(tagged.first_end_candidate)
        xy = tagged[["x", "y"]].to_numpy()
        o = tagged.o.to_numpy()
        direction = tagged.play_direction.to_numpy()
        kinds = tagged.play_type.to_numpy()
        for key, ids in tagged.groupby(KEY, sort=False).indices.items():
            first = ids[0]
            identity = dict(zip(KEY, key))
            attempted = {"season": season, **identity}
            if kinds[first] != "pass" or snap[first] == NAT or throw[first] == NAT:
                audit.append(
                    {**attempted, "status": "pass clock unavailable or other play", "events": 0}
                )
                continue
            bound = min(throw[first], terminal[first]) if terminal[first] != NAT else throw[first]
            use = ids[(times[ids] >= snap[first]) & (times[ids] <= bound)]
            field_sign = (
                1 if direction[first] == "right" else -1 if direction[first] == "left" else None
            )
            measured = measure_track(times[use], xy[use], o[use], field_sign, threshold)
            good = sum(row["status"] == "included" for row in measured)
            audit.append(
                {
                    **attempted,
                    "status": "eligible pre-throw track",
                    "events": good,
                    "candidates": len(measured),
                }
            )
            for event in measured:
                rows.append({**attempted, **event})
        print(f"{season}: {len(rows):,} cumulative provisional candidates", flush=True)
    result = (
        pd.DataFrame(rows)
        .merge(
            metadata[KEY + ["nfl_position", "coverage_assignment", "lined_up_position"]],
            on=KEY,
            how="left",
            validate="m:1",
        )
        .merge(clocks[["game_id", "play_id", "week", "play_direction"]], on=KEY[:2], validate="m:1")
    )
    pd.DataFrame(audit).to_parquet(output / "nfl_track_audit.parquet", index=False)
    result.to_parquet(output / "nfl_events.parquet", index=False)
    return result


def combine_events(archive_path, output, threshold=45):
    players = read_archive(archive_path, "players")
    timed = read_archive(archive_path, "combine_results")
    db = players.loc[
        players.nfl_position.isin(DB_POSITIONS), ["nfl_id", "nfl_position", "display_name"]
    ]
    raw = read_archive(
        archive_path,
        "combine_tracking",
        usecols=[
            "nfl_id",
            "draft_year",
            "event_id",
            "attempt",
            "drill_name",
            "entity_type",
            "time",
            "x",
            "y",
        ],
    )
    raw = raw[raw.entity_type.eq("PLAYER")].merge(db, on="nfl_id", validate="m:1")
    raw["time"] = pd.to_datetime(raw.time, format="ISO8601")
    raw = raw.sort_values("time")
    keys = ["nfl_id", "draft_year", "event_id", "attempt", "drill_name"]
    rows, audit = [], []
    for key, g in raw.groupby(keys, sort=False):
        identity = dict(zip(keys, key))
        t = stamps(g.time)
        xy = g[["x", "y"]].to_numpy()
        measured = measure_track(t, xy, threshold=threshold)
        audit.append(
            {
                **identity,
                "events": sum(r["status"] == "included" for r in measured),
                "candidates": len(measured),
            }
        )
        rows.extend({**identity, **event} for event in measured)
    events = pd.DataFrame(rows)
    attempts = pd.DataFrame(audit)
    events.to_parquet(output / "combine_events.parquet", index=False)
    attempts.to_csv(output / "combine_attempt_audit.csv", index=False)
    timed.merge(db, on="nfl_id", validate="m:1").to_csv(output / "combine_timed.csv", index=False)
    print(
        f"Combine: {len(attempts):,} attempts, {len(events):,} provisional candidates", flush=True
    )
    return events
