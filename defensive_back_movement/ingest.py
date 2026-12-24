"""Extract defensive tracking and reconcile play clocks from the organizer archive."""

import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .clocks import play_clocks
from .paths import ARCHIVE_PREFIX, KEY, SEASONS

TRACKING_DB_POSITIONS = {"CB", "SS", "FS", "DB", "S"}


def classify_situation(labels: pd.Series) -> pd.Series:
    """Translate observed final-assignment labels to review strata."""
    observed = labels.astype("string")
    situations = pd.Series("other assignment", index=observed.index, dtype="string")
    situations[observed.isna()] = "missing assignment"
    situations[observed.eq("NO_ASSIGNMENT").fillna(False)] = "no assignment"
    situations[observed.str.startswith(("DEEP_", "QUARTERS_"), na=False)] = "deep"
    situations[observed.str.startswith(("CURL_FLAT_", "FLAT_", "HOOK_CURL_"), na=False)] = (
        "underneath"
    )
    situations[observed.eq("MAN").fillna(False)] = "man"
    return situations


def read_archive(archive_path, name, **kwargs):
    with ZipFile(archive_path) as archive, archive.open(f"{ARCHIVE_PREFIX}{name}.csv") as stream:
        return pd.read_csv(stream, **kwargs)


def regular_defense(archive_path):
    games = read_archive(archive_path, "games")
    players = read_archive(archive_path, "players")
    players = players.loc[players.nfl_position.isin(TRACKING_DB_POSITIONS)]
    columns = KEY + [
        "team_abbr",
        "possession_team",
        "lined_up_position",
        "coverage_assignment",
        "coverage_assignment_at_snap",
        "team_coverage_type",
    ]
    source = read_archive(archive_path, "player_play", usecols=columns, low_memory=False)
    rows = source.loc[source.nfl_id.isin(players.nfl_id)].merge(
        games[["game_id", "season", "season_type"]], on="game_id", how="left", validate="m:1"
    )
    if rows.duplicated(KEY).any():
        raise ValueError("The source has duplicate defensive-back play keys.")
    if rows[["season", "season_type", "team_abbr", "possession_team"]].isna().any().any():
        raise ValueError("The source is missing game keys or possession metadata.")
    regular = rows.loc[rows.team_abbr.ne(rows.possession_team) & rows.season_type.eq("REG")].copy()
    regular["situation"] = classify_situation(regular.coverage_assignment)
    return regular, players, games


SNAP_KEY = KEY[:2]

PLAY_FIELDS = [
    "possession_team",
    "play_description",
    "play_direction",
    "quarter",
    "down",
    "yards_to_go",
    "offense_formation",
    "pass_result",
    "play_nullified_by_penalty",
]


def unanimous(series):
    values = series.dropna().unique()
    return values[0] if len(values) == 1 else None


def extract(archive_path, output):
    track_columns = [*KEY, "time", "event", "x", "y", "o"]
    output.mkdir(parents=True, exist_ok=True)
    regular, players, games = regular_defense(archive_path)
    regular = regular.loc[regular.season.isin(SEASONS)]
    db_context = [
        "season",
        *KEY,
        "team_abbr",
        "lined_up_position",
        "coverage_assignment",
        "coverage_assignment_at_snap",
        "team_coverage_type",
        "situation",
    ]
    regular = regular[db_context].merge(
        players[["nfl_id", "nfl_position"]], on="nfl_id", validate="m:1"
    )
    regular.to_parquet(output / "defenders.parquet", index=False)
    with ZipFile(archive_path) as archive:
        manifest = {}
        for name in [
            "games",
            "players",
            "player_play",
            "combine_tracking",
            "combine_results",
            *(f"game_tracking_{season}" for season in SEASONS),
        ]:
            info = archive.getinfo(f"{ARCHIVE_PREFIX}{name}.csv")
            manifest[name] = {"bytes": info.file_size, "crc32": f"{info.CRC:08x}"}
        with archive.open(f"{ARCHIVE_PREFIX}player_play.csv") as stream:
            context = pd.read_csv(
                stream, usecols=[*SNAP_KEY, *PLAY_FIELDS, "rush_yards"], low_memory=False
            )
        context = context.merge(regular[SNAP_KEY].drop_duplicates(), on=SNAP_KEY, validate="m:1")
        end_context = (
            context.groupby(SNAP_KEY)
            .agg(
                **{field: (field, unanimous) for field in PLAY_FIELDS},
                has_rush_stat=("rush_yards", "count"),
                pass_label_conflict=("pass_result", lambda col: col.nunique() > 1),
            )
            .reset_index()
        )
        end_context["has_rush_stat"] = end_context.has_rush_stat.gt(0)
        end_context = end_context.merge(
            games[["game_id", "season", "week"]], on="game_id", validate="m:1"
        )
        end_context.to_parquet(output / "context.parquet", index=False)

        for season in SEASONS:
            season_db = regular.loc[regular.season.eq(season), KEY]
            season_plays = season_db[SNAP_KEY].drop_duplicates()
            tracks, event_reports, track_ends = [], [], []
            print(f"Reading {season} tracking from the archive", flush=True)
            with archive.open(f"{ARCHIVE_PREFIX}game_tracking_{season}.csv") as stream:
                for raw in pd.read_csv(stream, usecols=track_columns, chunksize=400_000):
                    chunk = raw.merge(season_plays, on=SNAP_KEY, validate="m:1")
                    if chunk.empty:
                        continue
                    chunk["time"] = pd.to_datetime(chunk.time, format="ISO8601", errors="coerce")
                    track = chunk.merge(season_db, on=KEY, validate="m:1")
                    if len(track):
                        tracks.append(track.drop(columns="event"))
                    events = chunk.loc[chunk.event.notna(), [*KEY, "time", "event"]]
                    event_reports.append(events)
                    last = chunk.groupby(KEY, dropna=False, as_index=False).time.agg(
                        first="min", last="max", frames="size"
                    )
                    track_ends.append(last)
            all_tracks = pd.concat(tracks, ignore_index=True)
            all_events = pd.concat(event_reports, ignore_index=True)
            all_ends = (
                pd.concat(track_ends, ignore_index=True)
                .groupby(KEY, dropna=False, as_index=False)
                .agg(first=("first", "min"), last=("last", "max"), frames=("frames", "sum"))
            )
            all_tracks.to_parquet(output / f"tracks_{season}.parquet", index=False)
            all_events.to_parquet(output / f"events_{season}.parquet", index=False)
            all_ends.to_parquet(output / f"recordings_{season}.parquet", index=False)
            print(
                f"{season}: {len(all_tracks):,} DB frames, "
                f"{len(all_events):,} event reports, {len(all_ends):,} tracks audited",
                flush=True,
            )
    (output / "members.json").write_text(json.dumps(manifest, indent=2) + "\n")


def resolve_clocks(cache):
    context = pd.read_parquet(cache / "context.parquet")
    resolved = []
    for season in SEASONS:
        tracks, events, recordings = (
            pd.read_parquet(cache / f"{name}_{season}.parquet", columns=columns)
            for name, columns in (("tracks", KEY), ("events", None), ("recordings", None))
        )
        plays, _ = play_clocks(
            context.loc[context.season.eq(season)], events, recordings, tracks.drop_duplicates()
        )
        resolved.append(plays)
    pd.concat(resolved, ignore_index=True).to_parquet(cache / "snaps.parquet", index=False)


def split_games(context):
    """Recreate the seeded, season-stratified 25% shared game holdout."""
    rng = np.random.default_rng(20261216)
    split = (
        context[["season", "game_id"]]
        .drop_duplicates()
        .sort_values(["season", "game_id"], ignore_index=True)
    )
    split["partition"] = "training"
    for _, games in split.groupby("season"):
        selection = rng.choice(games.index, size=round(len(games) * 0.25), replace=False)
        split.loc[selection, "partition"] = "held-out"
    assert split.game_id.is_unique
    return split
