"""Measure shallow-opening and straight-drive comparison windows."""

import numpy as np
import pandas as pd

from .measure import NAT, contiguous, native_velocity, signed_angle, stamps, unit_o
from .paths import CACHE, KEY, MEASUREMENTS_DIR, RESULTS_DIR, SEASONS

OUT = RESULTS_DIR / "transition_cost/all_post_combine"


def forward_windows(times, xy, o, snap, sign):
    rows = []
    v = native_velocity(xy)
    if len(xy) < 13:
        return rows, v
    starts = np.arange(2, len(xy) - 10)
    idx = starts[:, None] + np.arange(9)
    w = v[idx]
    speed = np.linalg.norm(w, axis=2)
    axis = w.mean(axis=1)
    axis = axis / np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-8)
    facing = unit_o(o)[idx]
    gap = abs(signed_angle(facing, w))
    angles = abs(signed_angle(axis[:, None, :], w))
    depth = axis[:, 0] * sign
    valid = (
        (speed >= 1).all(axis=1)
        & (gap <= 35).all(axis=1)
        & (angles <= 20).all(axis=1)
        & (depth >= 0.5)
    )
    for k in np.flatnonzero(valid):
        i = starts[k]
        j = i + 8
        rows.append(
            {
                "start_ns": int(times[i]),
                "snap_elapsed": (times[i] - snap) / 1e9,
                "initial_speed": speed[k, 0],
                "depth": depth[k],
                "distance": float((xy[j] - xy[i]) @ axis[k]),
                "final_velocity": float(v[j] @ axis[k]),
            }
        )
    return rows, v


def measure_opening_windows():
    source = MEASUREMENTS_DIR
    n = pd.read_parquet(source / "nfl_events.parquet")
    t = pd.read_csv(source / "combine_timed.csv")
    n = n[
        n.status.eq("included")
        & n["mode"].ne("low-speed burst")
        & n.family.eq("partially open to downfield")
        & n.turn_angle.lt(45)
        & n["drive_distance_0.8"].notna()
    ].merge(t[["nfl_id", "draft_year"]], on="nfl_id", validate="m:1")
    n = n[n.season.ge(n.draft_year)]
    target_lookup = {key: g for key, g in n.groupby(KEY)}
    pg = n[["game_id", "nfl_id"]].drop_duplicates()
    clocks = pd.read_parquet(CACHE / "snaps.parquet")
    controls = []
    targets = []
    for season in SEASONS:
        raw = pd.read_parquet(CACHE / f"tracks_{season}.parquet").merge(
            pg, on=["game_id", "nfl_id"], validate="m:1"
        )
        cols = [
            "game_id",
            "play_id",
            "snap_time",
            "throw_time",
            "first_end_candidate",
            "play_type",
            "play_direction",
        ]
        tagged = (
            raw.merge(clocks.loc[clocks.season.eq(season), cols], on=KEY[:2], validate="m:1")
            .sort_values(KEY + ["time"])
            .reset_index(drop=True)
        )
        times = stamps(tagged.time)
        snap = stamps(tagged.snap_time)
        throw = stamps(tagged.throw_time)
        end = stamps(tagged.first_end_candidate)
        xy = tagged[["x", "y"]].to_numpy()
        orients = tagged.o.to_numpy()
        kinds = tagged.play_type.to_numpy()
        direction = tagged.play_direction.to_numpy()
        for key, ids in tagged.groupby(KEY, sort=False).indices.items():
            first = ids[0]
            sign = 1 if direction[first] == "right" else -1 if direction[first] == "left" else None
            if sign is None or kinds[first] != "pass" or snap[first] == NAT or throw[first] == NAT:
                continue
            bound = min(throw[first], end[first]) if end[first] != NAT else throw[first]
            ids = ids[(times[ids] >= snap[first]) & (times[ids] <= bound)]
            identity = dict(zip(KEY, key))
            events = target_lookup.get(key)
            for local in contiguous(times[ids], xy[ids]):
                j = ids[local]
                tt = times[j]
                p = xy[j]
                windows, v = forward_windows(tt, p, orients[j], snap[first], sign)
                controls.extend({**identity, **w} for w in windows)
                if events is None:
                    continue
                for _, e in events.iterrows():
                    at = np.flatnonzero(tt == e.start_ns)
                    if not len(at) or not np.isfinite(v[at[0]]).all():
                        continue
                    targets.append(
                        {
                            **identity,
                            "start_ns": int(e.start_ns),
                            "snap_elapsed": (e.start_ns - snap[first]) / 1e9,
                            "initial_speed": float(np.linalg.norm(v[at[0]])),
                            "depth": e.exit_depth_component,
                            "distance": e["drive_distance_0.8"],
                            "body_rotation": e.body_rotation,
                        }
                    )
        print(
            f"{season}: {len(targets)} opening targets and {len(controls)} control windows cumulative",
            flush=True,
        )
    return pd.DataFrame(targets), pd.DataFrame(controls)
