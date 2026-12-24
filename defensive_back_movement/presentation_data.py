"""Export the observed trajectory and player-level scatter points shown in the deck."""

import numpy as np
import pandas as pd

from .measure import stamps
from .movement_profile import aggregate_games
from .paths import CACHE, KEY, MEASUREMENTS_DIR, RESULTS_DIR
from .position_followup import role_name
from .predict_exit import BOX_EXIT_FEATURE

OUT = RESULTS_DIR / "presentation"
EXAMPLE = {"game_id": 2025120704, "play_id": 3021, "nfl_id": 58405}


def export_trajectory():
    events = pd.read_parquet(MEASUREMENTS_DIR / "nfl_events.parquet")
    event_mask = events[list(EXAMPLE)].eq(EXAMPLE).all(axis=1)
    event = events.loc[event_mask & events.status.eq("included")].squeeze(axis=0)
    track = pd.read_parquet(
        CACHE / f"tracks_{event.season}.parquet",
        columns=KEY + ["time", "x", "y"],
        filters=[(column, "=", value) for column, value in EXAMPLE.items()],
    ).sort_values("time")
    times = stamps(track.time)
    start, end = int(event.start_ns), int(event.end_ns)
    origin = track.loc[times == start, ["x", "y"]].iloc[0]
    window = (times >= start - 400_000_000) & (times <= end + 500_000_000)
    phase = np.select([times < start, times <= end], ["entry", "turn"], default="exit")
    trace = (track.loc[window, ["x", "y"]] - origin).assign(
        time_since_start_s=(times[window] - start) / 1e9,
        phase=phase[window],
        turn_angle_deg=event.turn_angle,
    )
    trace.to_csv(OUT / "nfl_turn_example.csv", index=False)


def export_scatter(combine, adjusted_events):
    players = combine.set_index("nfl_id")
    points = (
        players[[BOX_EXIT_FEATURE]]
        .join(aggregate_games(adjusted_events, "adjusted").rename("nfl_adjusted_exit_gain_0.5"))
        .dropna()
    )
    points["role"] = role_name(players.nfl_position)
    points.loc[points.role.isin(["CB", "safety"])].to_csv(OUT / "box_exit_scatter.csv")
