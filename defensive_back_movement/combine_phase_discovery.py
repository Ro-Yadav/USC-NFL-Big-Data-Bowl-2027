"""Build role-specific NFL outcomes and the tracked Combine drill features."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .movement_profile import ANGLE_CATS, add_partitions, aggregate_games
from .paths import MEASUREMENTS_DIR
from .predict_exit import CONTEXT, CORE, context_fit
from .sequence_discovery import OUT

KEYS = ["drill_name", "nfl_id", "event_id", "attempt"]

METRICS = ["peak_braking", "speed_loss", "exit_distance_0.5", "exit_gain_0.5"]


def combine_phases(combine):
    events = pd.read_parquet(MEASUREMENTS_DIR / "combine_events.parquet")
    e = events[events.status.eq("included")].sort_values(KEYS + ["center_ns"]).copy()
    e["phase"] = e.groupby(KEYS).cumcount() + 1
    e["phase_count"] = e.groupby(KEYS).phase.transform("size")
    feature = combine.set_index("nfl_id")[CORE].copy()
    # Whole attempt profiles for every drill with measured path turns, per-athlete median.
    for drill, d in e.groupby("drill_name"):
        if d.nfl_id.nunique() < 10:
            continue
        a = d.groupby(KEYS)[METRICS].median()
        profile = a.groupby("nfl_id").median()
        feature = feature.join(profile.add_prefix(drill + " | overall | "))
    box = e[e.drill_name.eq("BOX_DRILL") & e.phase_count.eq(3) & e.phase.eq(3)]
    final_exit = box.groupby("nfl_id")["exit_distance_0.5"].median()
    feature = feature.join(final_exit.rename("BOX_DRILL | phase 3 | exit_distance_0.5"))
    feature.to_csv(OUT / "combine_phase_player_features.csv")
    return feature


def nfl_cases(raw):
    cb = raw[raw.role.eq("CB")]
    safety = raw[raw.role.eq("safety")]
    open_cb = cb[cb.family.eq("partially open to downfield") & cb.turn_angle.lt(45)]
    cb_context = open_cb[
        open_cb.situation.isin(["man", "deep"]) & open_cb.lined_up_position.isin(["CB", "SLOT_CB"])
    ]
    sharp = safety[safety.turn_angle.ge(45)]
    safety_partial = sharp[sharp.starting_posture.eq("partially open")]
    safety_deep = sharp[sharp.starting_posture.eq("square backpedal") & sharp.situation.eq("deep")]
    safety_other = sharp[
        sharp.starting_posture.eq("square toward offense, other travel")
        & sharp.situation.isin(["man", "underneath"])
    ]
    safety_dl = sharp[sharp.exit_direction.isin(["downhill", "lateral"])]
    for label, frame, metrics in [
        ("CB shallow opening", open_cb, ["exit_distance_0.5", "drive_distance_0.8"]),
        ("CB shallow opening man/deep", cb_context, ["exit_distance_0.5", "drive_distance_0.8"]),
        ("Safety sharp half-open", safety_partial, ["peak_braking", "exit_gain_0.5"]),
        ("Safety sharp square backpedal deep", safety_deep, ["peak_braking", "exit_gain_0.5"]),
        (
            "Safety sharp square other man/underneath",
            safety_other,
            ["peak_braking", "exit_gain_0.5"],
        ),
        ("Safety sharp downhill/lateral", safety_dl, ["peak_braking", "exit_gain_0.5"]),
        ("Safety all sharp", sharp, ["peak_braking", "exit_gain_0.5"]),
    ]:
        for metric in metrics:
            yield f"{label} | {metric}", frame, metric


def profiles(raw, speed_games):
    rows, support = [], []
    for period, data in [
        ("rookie", raw[raw.season.eq(raw.draft_year)]),
        ("later", raw[raw.season.gt(raw.draft_year)]),
    ]:
        part = add_partitions(data, speed_games)
        for label, frame, metric in nfl_cases(data):
            d = frame.dropna(subset=[metric, *CONTEXT]).reset_index(drop=True)
            if d.nfl_id.nunique() < 8:
                continue
            d = d.merge(part, on=["nfl_id", "game_id"], validate="m:1")
            adjusted = np.full(len(d), np.nan)
            for tr, te in GroupKFold(5).split(d, groups=d.nfl_id):
                adjusted[te] = d.iloc[te][metric] - context_fit(
                    d.iloc[tr], d.iloc[te], metric, ANGLE_CATS
                )
            d["adjusted"] = adjusted
            for group, g in [("all", d)] + [
                (f"{split} {side}", d[d[split].eq(side)])
                for split in ["chronological", "shared"]
                for side in ["A", "B"]
            ]:
                v = aggregate_games(g, "adjusted")
                rows.append(
                    v.rename("value")
                    .reset_index()
                    .assign(period=period, game_group=group, outcome=label)
                )
                support.append(
                    {
                        "period": period,
                        "game_group": group,
                        "outcome": label,
                        "events": len(g),
                        "players": len(v),
                    }
                )
    p = pd.concat(rows, ignore_index=True)
    p.to_csv(OUT / "nfl_phase_target_profiles.csv", index=False)
    pd.DataFrame(support).to_csv(OUT / "nfl_phase_target_support.csv", index=False)
    return p
