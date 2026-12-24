"""Join post-Combine movement events, game partitions, and player profiles."""

import numpy as np
import pandas as pd

from .ingest import split_games
from .paths import CACHE, KEY, MEASUREMENTS_DIR
from .predict_exit import CATEGORIES, combine_features


def read_inputs():
    source = MEASUREMENTS_DIR
    combine = combine_features(source)
    raw = pd.read_parquet(source / "nfl_events.parquet")
    raw = raw[raw.status.eq("included") & raw["mode"].ne("low-speed burst")].merge(
        combine[["nfl_id", "draft_year"]], on="nfl_id", validate="m:1"
    )
    meta = pd.read_parquet(CACHE / "defenders.parquet", columns=KEY + ["situation"])
    raw = raw.merge(meta, on=KEY, validate="m:1")
    raw = raw[raw.season.ge(raw.draft_year)]
    return combine, raw


def add_partitions(events, speed_games):
    universe = pd.concat(
        [events[["nfl_id", "game_id"]], speed_games[["nfl_id", "game_id"]]]
    ).drop_duplicates()
    universe = universe.sort_values(["nfl_id", "game_id"])
    order = universe.groupby("nfl_id").cumcount()
    total = universe.groupby("nfl_id").game_id.transform("size")
    universe["chronological"] = np.where(order < total // 2, "A", "B")
    shared = split_games(pd.read_parquet(CACHE / "context.parquet", columns=["season", "game_id"]))
    universe = universe.merge(shared[["game_id", "partition"]], on="game_id", validate="m:1")
    universe["shared"] = universe.partition.map({"training": "A", "held-out": "B"})
    return universe.drop(columns="partition")


def aggregate_games(g, value):
    game = g.groupby(["nfl_id", "game_id"])[value].agg(value="median", events="size")
    player = game.groupby("nfl_id").agg(
        value=("value", "median"), events=("events", "sum"), games=("value", "size")
    )
    return player.query("events>=3 and games>=2").value


ANGLE_CATS = CATEGORIES + ["family", "situation"]


def sharp_half_open(events):
    return events[events.family.str.startswith("partially open") & events.turn_angle.ge(45)]
