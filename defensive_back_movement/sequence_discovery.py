"""Summarize starting posture before sharp redirects by recorded assignment."""

import numpy as np
import pandas as pd

from .paths import RESULTS_DIR

OUT = RESULTS_DIR / "focused_discovery"

POSTURES = [
    "partially open",
    "square backpedal",
    "square toward offense, other travel",
    "facing downfield",
    "unknown",
]


def add_posture(events):
    e = events.copy()
    e["starting_posture"] = np.select(
        [
            e.facing_field.between(35, 145),
            e.facing_field.lt(35) & e.facing_travel.gt(120),
            e.facing_field.lt(35) & e.facing_travel.le(120),
            e.facing_field.gt(145),
        ],
        POSTURES[:4],
        default="unknown",
    )
    return e


def summarize_postures(raw):
    rows, distribution, comparisons = [], [], []
    samples = {}
    rng = np.random.default_rng(20261223)
    for period, e in [
        ("rookie", raw[raw.season.eq(raw.draft_year)]),
        ("later", raw[raw.season.gt(raw.draft_year)]),
        ("all post-Combine", raw),
    ]:
        sharp = e[e.turn_angle.ge(45)]
        for (role, situation), g in sharp.groupby(["role", "situation"]):
            players = g.groupby("nfl_id").size()
            for posture in POSTURES:
                s = g[g.starting_posture.eq(posture)]
                # Both pooled event share and equal-player mean among players with >= 3 sharp candidates.
                eligible = players[players.ge(3)]
                by_player = (
                    s.groupby("nfl_id").size().reindex(eligible.index, fill_value=0) / eligible
                )
                lo, hi = np.nan, np.nan
                if len(by_player) >= 8:
                    v = by_player.to_numpy()
                    boot = v[rng.integers(len(v), size=(5000, len(v)))].mean(axis=1)
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    samples[(period, situation, posture, role)] = (v.mean(), boot, len(v))
                distribution.append(
                    {
                        "period": period,
                        "role": role,
                        "situation": situation,
                        "posture": posture,
                        "events": len(s),
                        "all_sharp_events": len(g),
                        "pooled_share": len(s) / len(g),
                        "supported_players": len(eligible),
                        "mean_player_share": by_player.mean(),
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
                for direction in ["all", "downhill/lateral", "downfield"]:
                    d = s if direction == "all" else s[s.exit_direction.isin(direction.split("/"))]
                    if d.empty:
                        continue
                    for metric in [
                        "entry_speed",
                        "turn_angle",
                        "peak_braking",
                        "speed_loss",
                        "exit_speed",
                        "exit_gain_0.5",
                        "exit_distance_0.5",
                        "drive_distance_0.8",
                        "turn_duration",
                    ]:
                        m = d.dropna(subset=[metric])
                        game = m.groupby(["nfl_id", "game_id"])[metric].median()
                        player = game.groupby("nfl_id").median()
                        rows.append(
                            {
                                "period": period,
                                "role": role,
                                "situation": situation,
                                "posture": posture,
                                "direction": direction,
                                "metric": metric,
                                "events": len(m),
                                "players": len(player),
                                "median_equal_player": player.median(),
                            }
                        )
    for key, cb in samples.items():
        period, situation, posture, role = key
        safety = samples.get((period, situation, posture, "safety"))
        if role != "CB" or safety is None:
            continue
        lo, hi = np.percentile(safety[1] - cb[1], [2.5, 97.5])
        comparisons.append(
            {
                "period": period,
                "situation": situation,
                "posture": posture,
                "CB_players": cb[2],
                "safety_players": safety[2],
                "safety_minus_CB": safety[0] - cb[0],
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(distribution), pd.DataFrame(rows), pd.DataFrame(comparisons)
