"""Compare defensive-back movement rates by position and recorded coverage."""

import numpy as np
import pandas as pd

from .movement_profile import sharp_half_open
from .paths import CACHE, KEY, MEASUREMENTS_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "role_reanalysis"

ROLES = ["CB", "safety"]

BROAD = "Broad half-open downfield"

SHALLOW = "Shallow half-open downfield"

STRICT = "Opening toward travel"

MAINTAIN = "Half-open through exit"

REDIRECT = "Sharp half-open redirect"

SHARP_DL = "Sharp half-open downhill/lateral"

ANY_SHARP = "All sharp redirects"

ANY_SHARP_DL = "All sharp downhill/lateral"


def movement_sets(events):
    broad = events[events.family.eq("partially open to downfield")]
    facing_gain = broad.facing_travel - broad.exit_facing_travel
    opens_to_travel = broad[broad.exit_facing_travel.le(45) & facing_gain.ge(20)]
    stays_half_open = broad[
        broad.exit_facing_field.between(35, 145)
        & broad.entry_facing_span.le(20)
        & broad.exit_facing_span.le(25)
    ]
    turn = events.turn_angle.ge(45)
    dl = events.exit_direction.isin(["downhill", "lateral"])
    return {
        BROAD: broad,
        SHALLOW: broad.query("turn_angle < 45"),
        STRICT: opens_to_travel,
        MAINTAIN: stays_half_open,
        REDIRECT: sharp_half_open(events),
        SHARP_DL: sharp_half_open(events).loc[
            lambda rows: rows.exit_direction.isin(["downhill", "lateral"])
        ],
        ANY_SHARP: events[turn],
        ANY_SHARP_DL: events[turn & dl],
    }


def contextual_sets(frame):
    return {
        "all assignments": frame,
        "man": frame[frame.situation.eq("man")],
        "deep": frame[frame.situation.eq("deep")],
        "underneath": frame[frame.situation.eq("underneath")],
        "corner alignment, man/deep": frame[
            frame.lined_up_position.isin(["CB", "SLOT_CB"]) & frame.situation.isin(["man", "deep"])
        ],
        "high safety, deep": frame[
            frame.lined_up_position.eq("HIGH_SAFETY") & frame.situation.eq("deep")
        ],
    }


def demand_rates(raw, combine):
    OUT.mkdir(parents=True, exist_ok=True)
    audit = pd.read_parquet(MEASUREMENTS_DIR / "nfl_track_audit.parquet")
    audit = audit[audit.status.eq("eligible pre-throw track")].drop(columns="status")
    meta = pd.read_parquet(
        CACHE / "defenders.parquet", columns=KEY + ["situation", "lined_up_position"]
    )
    audit = audit.merge(meta, on=KEY, validate="1:1").merge(
        combine[["nfl_id", "draft_year", "role"]], on="nfl_id", validate="m:1"
    )
    audit = audit[audit.season.ge(audit.draft_year)]
    results, player_rows, comparisons, paired_plays = [], [], [], []
    rng = np.random.default_rng(2326)
    for period in ("rookie", "all post-Combine"):
        a = audit[audit.season.eq(audit.draft_year)] if period == "rookie" else audit
        e = raw[raw.season.eq(raw.draft_year)] if period == "rookie" else raw
        for context, snaps in contextual_sets(a).items():
            events = contextual_sets(e)[context]
            for movement, subset in movement_sets(events).items():
                unique = subset[KEY].drop_duplicates().assign(observed=1)
                snap = snaps.merge(unique, on=KEY, how="left", validate="1:1")
                snap.observed = snap.observed.fillna(0)
                if context in ("all assignments", "man", "deep"):
                    by_play = (
                        snap.groupby(["game_id", "play_id", "role"])["observed"]
                        .mean()
                        .unstack("role")
                    )
                    if all(role in by_play.columns for role in ROLES):
                        by_play = by_play.dropna(subset=ROLES)
                        by_play["difference"] = 100 * (by_play.safety - by_play.CB)
                        games = by_play.groupby("game_id").difference.mean().to_numpy()
                        if len(games) >= 8:
                            sample = rng.integers(len(games), size=(3000, len(games)))
                            lo, hi = np.percentile(games[sample].mean(axis=1), [2.5, 97.5])
                            paired_plays.append(
                                {
                                    "period": period,
                                    "context": context,
                                    "movement": movement,
                                    "plays": len(by_play),
                                    "games": len(games),
                                    "CB_per_100": 100 * by_play.CB.mean(),
                                    "safety_per_100": 100 * by_play.safety.mean(),
                                    "equal_game_safety_minus_CB": games.mean(),
                                    "ci_low": lo,
                                    "ci_high": hi,
                                }
                            )
                prof = (
                    snap.groupby(["role", "nfl_id"])["observed"]
                    .agg(snaps="size", matching_snaps="sum")
                    .reset_index()
                )
                prof["rate"] = 100 * prof.matching_snaps / prof.snaps
                player_rows.append(prof.assign(period=period, context=context, movement=movement))
                results_by_role = {}
                for role, group in prof.groupby("role"):
                    if role not in ROLES:
                        continue
                    eligible = group[group.snaps.ge(20)]
                    v = eligible.rate.to_numpy()
                    boot = (
                        np.median(v[rng.integers(len(v), size=(3000, len(v)))], axis=1)
                        if len(v)
                        else np.array([np.nan])
                    )
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    results.append(
                        {
                            "period": period,
                            "context": context,
                            "movement": movement,
                            "role": role,
                            "snaps": int(group.snaps.sum()),
                            "matching_snaps": int(group.matching_snaps.sum()),
                            "events": len(subset[subset.role.eq(role)]),
                            "players_with_exposure": len(group),
                            "players_with_20_snaps": len(v),
                            "pooled_per_100": 100 * group.matching_snaps.sum() / group.snaps.sum(),
                            "median_player_per_100": np.median(v) if len(v) else np.nan,
                            "ci_low": lo,
                            "ci_high": hi,
                        }
                    )
                    results_by_role[role] = (v, boot)
                if all(role in results_by_role for role in ROLES):
                    cb, safety = (results_by_role[role] for role in ROLES)
                    if min(len(cb[0]), len(safety[0])) >= 8:
                        delta = safety[1] - cb[1]
                        lo, hi = np.percentile(delta, [2.5, 97.5])
                        comparisons.append(
                            {
                                "period": period,
                                "context": context,
                                "movement": movement,
                                "CB_players": len(cb[0]),
                                "safety_players": len(safety[0]),
                                "safety_minus_CB": np.median(safety[0]) - np.median(cb[0]),
                                "ci_low": lo,
                                "ci_high": hi,
                            }
                        )
    pd.concat(player_rows).to_csv(OUT / "player_demand_rates.csv", index=False)
    pd.DataFrame(results).to_csv(OUT / "demand_rates.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "demand_role_differences.csv", index=False)
    pd.DataFrame(paired_plays).to_csv(OUT / "same_play_demand_comparisons.csv", index=False)
