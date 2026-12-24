"""Reconstruct timing horizons and match within-game comparison plays."""

import numpy as np
import pandas as pd

from .measure import native_velocity, stamps
from .paths import CACHE, KEY, MEASUREMENTS_DIR, RESULTS_DIR
from .transition_cost import OUT as SOURCE

OUT = RESULTS_DIR / "transition_validation"

IDENTITY = KEY + ["start_ns"]

HORIZONS = (2, 4, 6, 8)


def enrich():
    opening = pd.read_parquet(SOURCE / "opening_targets.parquet")
    straight = pd.read_parquet(SOURCE / "forward_windows.parquet")
    events = pd.read_parquet(MEASUREMENTS_DIR / "nfl_events.parquet")
    events = events[events.status.eq("included") & events.start_ns.notna()].copy()
    events.start_ns = events.start_ns.astype("int64")
    columns = IDENTITY + [
        "center_ns",
        "end_ns",
        "facing_travel",
        "exit_facing_travel",
        "turn_angle",
    ]
    opening = opening.merge(events[columns], on=IDENTITY, validate="1:1")
    opening["strict_opening"] = (opening.exit_facing_travel <= 45) & (
        opening.facing_travel - opening.exit_facing_travel >= 20
    )
    w = pd.concat(
        [opening.assign(kind="opening"), straight.assign(kind="straight")], ignore_index=True
    )
    meta = pd.read_parquet(CACHE / "defenders.parquet")
    w = w.merge(
        meta[KEY + ["season", "situation", "team_coverage_type", "lined_up_position"]],
        on=KEY,
        validate="m:1",
    )
    draft = pd.read_csv(MEASUREMENTS_DIR / "combine_timed.csv", usecols=["nfl_id", "draft_year"])
    w = w.merge(draft, on="nfl_id", validate="m:1")
    metrics = []
    for season, subset in w.groupby("season"):
        raw = (
            pd.read_parquet(CACHE / f"tracks_{season}.parquet")
            .merge(subset[KEY].drop_duplicates(), on=KEY, validate="m:1")
            .sort_values(KEY + ["time"])
        )
        groups = {key: g for key, g in raw.groupby(KEY, sort=False)}
        for key, candidates in subset.groupby(KEY, sort=False):
            track = groups[key]
            times = stamps(track.time)
            xy = track[["x", "y"]].to_numpy()
            for i, row in candidates.iterrows():
                offset = np.flatnonzero(times == row.start_ns)
                assert len(offset) == 1
                start = offset[0]
                if row.kind == "opening":
                    center = np.flatnonzero(times == int(row.center_ns))[0]
                    # Same axis as events_on_segment: central velocities at center + 2,3,4.
                    ids = np.arange(center, center + 7)
                    axis = native_velocity(xy[ids])[2:5].mean(axis=0)
                else:
                    ids = np.arange(start - 2, start + 11)
                    axis = native_velocity(xy[ids])[2:11].mean(axis=0)
                assert np.all(np.diff(times[ids]) == 100_000_000)
                axis /= np.linalg.norm(axis)
                path = xy[start : start + 9]
                assert np.all(np.diff(times[start : start + 9]) == 100_000_000)
                delta = np.diff(path, axis=0)
                step_length = np.linalg.norm(delta, axis=1)
                result = {"index": i}
                for h in HORIZONS:
                    projected = float((path[h] - path[0]) @ axis)
                    length = float(step_length[:h].sum())
                    result.update(
                        {
                            f"projected_{h}": projected,
                            f"path_{h}": length,
                            f"direction_loss_{h}": length - projected,
                        }
                    )
                assert abs(result["projected_8"] - row.distance) < 1e-5
                if start >= 3 and row.snap_elapsed >= 0.3 - 1e-6:
                    prior = xy[start - 3 : start + 1]
                    if (
                        np.all(np.diff(times[start - 3 : start + 1]) == 100_000_000)
                        and np.isfinite(prior).all()
                    ):
                        pre_length = np.linalg.norm(np.diff(prior, axis=0), axis=1).sum()
                        result["past_speed"] = pre_length / 0.3
                        result["past_projected"] = float((prior[-1] - prior[0]) @ axis)
                metrics.append(result)
        print(f"{season}: reconstructed {len(metrics)} windows", flush=True)
    features = pd.DataFrame(metrics).set_index("index")
    assert len(features) == len(w)
    return w.join(features)


def matched_pairs(windows, label, exact, *, strict=False, past_only=False):
    a = windows[windows.kind.eq("opening")]
    b = windows[windows.kind.eq("straight")]
    if strict:
        a = a[a.strict_opening.eq(True)]
    a = a[a.situation.isin(["deep", "man", "underneath"])]
    b = b[b.situation.isin(["deep", "man", "underneath"])]
    cols = ["initial_speed", "snap_elapsed", "depth"]
    calipers = [0.30, 0.50, 0.20]
    if past_only:
        cols = ["snap_elapsed", "depth"]
        calipers = [0.50, 0.20]
    cols += ["past_speed"]
    calipers += [0.35]
    a = a.dropna(subset=cols)
    b = b.dropna(subset=cols)
    controls = dict(tuple(b.groupby(["nfl_id", "game_id"])))
    pairs = []
    for key, ag in a.groupby(["nfl_id", "game_id"]):
        bg = controls.get(key)
        if bg is None:
            continue
        values = bg[cols].to_numpy(dtype=float)
        candidates = []
        for i, row in ag.iterrows():
            differences = abs(values - row[cols].to_numpy(dtype=float))
            legal = (differences <= calipers).all(axis=1) & bg.play_id.ne(row.play_id).to_numpy()
            for col in exact:
                legal &= bg[col].eq(row[col]).fillna(False).to_numpy(dtype=bool)
            indices = np.flatnonzero(legal)
            scores = ((differences[indices] / calipers) ** 2).sum(axis=1)
            for k, score in zip(indices, scores, strict=True):
                candidates.append((float(score), i, bg.index[k]))
        used = set()
        for _, i, j in sorted(candidates):
            plays = {windows.at[i, "play_id"], windows.at[j, "play_id"]}
            if not used.intersection(plays):
                pairs.append({"screen": label, "opening_index": i, "straight_index": j})
                used.update(plays)
    return pd.DataFrame(pairs)
