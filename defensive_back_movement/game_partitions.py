"""Identify rookie games eligible for the chronological movement checks."""

import numpy as np
import pandas as pd

from .measure import NAT, contiguous, native_velocity, signed_angle, stamps, unit_o
from .paths import CACHE, KEY, MEASUREMENTS_DIR, SEASONS


def forward_max(times, xy, o):
    """Largest mean speed across six consecutive samples in stable forward travel."""
    best = np.nan
    for ids in contiguous(times, xy):
        if len(ids) < 10:
            continue
        v = native_velocity(xy[ids])
        speed = np.linalg.norm(v, axis=1)
        facing = unit_o(o[ids])
        aligned = abs(signed_angle(facing, v)) <= 35
        for i in range(2, len(ids) - 7):
            j = i + 6
            w = v[i:j]
            s = speed[i:j]
            if not (aligned[i:j].all() and (s >= 1).all()):
                continue
            axis = w.mean(axis=0)
            angle = abs(signed_angle(axis, w))
            if np.max(angle) > 20:
                continue
            value = s.mean()
            if pd.isna(best) or value > best:
                best = value
    return best


def rookie_forward_speed_games():
    clocks = pd.read_parquet(CACHE / "snaps.parquet")
    combine = pd.read_csv(MEASUREMENTS_DIR / "combine_timed.csv")
    draft = combine.set_index("nfl_id").draft_year.to_dict()
    rows = []
    for season in SEASONS:
        raw = pd.read_parquet(CACHE / f"tracks_{season}.parquet")
        raw = raw[raw.nfl_id.map(draft).eq(season)]
        names = [
            "game_id",
            "play_id",
            "snap_time",
            "first_end_candidate",
        ]
        tagged = (
            raw.merge(clocks.loc[clocks.season.eq(season), names], on=KEY[:2], validate="m:1")
            .sort_values(KEY + ["time"])
            .reset_index(drop=True)
        )
        times = stamps(tagged.time)
        snap = stamps(tagged.snap_time)
        end = stamps(tagged.first_end_candidate)
        xy = tagged[["x", "y"]].to_numpy()
        o = tagged.o.to_numpy()
        for key, ids in tagged.groupby(KEY, sort=False).indices.items():
            first = ids[0]
            if snap[first] == NAT:
                continue
            identity = dict(zip(KEY, key))
            full = ids[
                (times[ids] >= snap[first]) & ((end[first] == NAT) | (times[ids] <= end[first]))
            ]
            speed = forward_max(times[full], xy[full], o[full])
            rows.append(
                {
                    **identity,
                    "forward_speed": speed,
                }
            )
        print(f"{season} forward-speed snaps measured", flush=True)
    snaps = pd.DataFrame(rows).dropna(subset=["forward_speed"])
    games = snaps.groupby(["nfl_id", "game_id"]).size()
    # Preserve the forward-speed game universe used by the original split.
    return games[games.ge(5)].reset_index(name="supported_snaps")
