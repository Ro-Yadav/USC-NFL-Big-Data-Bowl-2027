"""Check matched differences for cornerback opening and safety braking."""

import numpy as np
import pandas as pd

from .paths import CACHE, KEY, RESULTS_DIR
from .transition_validation import OUT as SOURCE

OUT = RESULTS_DIR / "staged_validation"

SITUATIONS = ["man", "deep", "underneath"]


def bootstrap(values, statistic, seed=23):
    v = np.asarray(values, dtype=float)
    if len(v) < 8:
        return np.nan, np.nan, None
    rng = np.random.default_rng(seed)
    b = statistic(v[rng.integers(len(v), size=(5000, len(v)))], axis=1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return lo, hi, b


def opening_new_pairs(w, screen, exact=False, strict=False):
    # Within player-season same recorded assignment, distinct defender-snaps.
    a = w[w.kind.eq("opening") & w.situation.isin(SITUATIONS)]
    if strict:
        a = a[a.strict_opening.eq(True)]
    b = w[w.kind.eq("straight") & w.situation.isin(SITUATIONS)]
    cols = ["initial_speed", "past_speed", "snap_elapsed", "depth"]
    cal = np.array([0.30, 0.35, 0.50, 0.20])
    keys = ["nfl_id", "season", "situation"] + (
        ["team_coverage_type", "lined_up_position"] if exact else []
    )
    a, b = a.dropna(subset=cols + keys), b.dropna(subset=cols + keys)
    controls = dict(tuple(b.groupby(keys)))
    rows, used = [], set()
    for key, g in a.groupby(keys):
        c = controls.get(key)
        if c is None:
            continue
        vals = c[cols].to_numpy(dtype=float)
        options = []
        for i, r in g.iterrows():
            diff = abs(vals - r[cols].to_numpy(dtype=float))
            distinct = (c.game_id.ne(r.game_id) | c.play_id.ne(r.play_id)).to_numpy()
            valid = (diff <= cal).all(axis=1) & distinct
            idx = np.flatnonzero(valid)
            scores = ((diff[idx] / cal) ** 2).sum(axis=1)
            options += [(score, i, c.index[k]) for score, k in zip(scores, idx, strict=True)]
        for _, i, j in sorted(options):
            u, v = w.loc[i], w.loc[j]
            plays = {(u.nfl_id, u.game_id, u.play_id), (v.nfl_id, v.game_id, v.play_id)}
            if plays & used:
                continue
            used.update(plays)
            rows.append({"screen": screen, "opening_index": i, "straight_index": j})
    return pd.DataFrame(rows)


def opening_pairs(combine):
    w = pd.read_parquet(SOURCE / "windows.parquet")
    prior = pd.read_csv(SOURCE / "pairs.csv")
    p = prior[
        prior.screen.isin(
            [
                "same approach speed",
                "same coverage and approach speed",
                "strict opening and approach speed",
                "past speed only",
            ]
        )
    ][["screen", "opening_index", "straight_index"]].copy()
    p.screen = "same game | " + p.screen
    allp = [p]
    for screen, exact, strict in [
        ("same season | same approach speed", False, False),
        ("same season | same coverage and alignment", True, False),
        ("same season | strict opening", False, True),
    ]:
        allp.append(opening_new_pairs(w, screen, exact, strict))
    p = pd.concat(allp, ignore_index=True)
    fields = [
        "nfl_id",
        "game_id",
        "play_id",
        "season",
        "draft_year",
        "situation",
        "turn_angle",
        "strict_opening",
        "initial_speed",
        "past_speed",
        "snap_elapsed",
        "depth",
    ] + [f"{m}_{h}" for h in [2, 4, 6, 8] for m in ["projected", "path", "direction_loss"]]
    for kind in ["opening", "straight"]:
        p = p.join(w[fields].add_prefix(kind + "_"), on=kind + "_index")
    for col in ["nfl_id", "season", "draft_year", "situation"]:
        assert p["opening_" + col].eq(p["straight_" + col]).all()
        p[col] = p["opening_" + col]
    p = p.merge(combine[["nfl_id", "role"]], on="nfl_id", validate="m:1")
    for metric in ["past_speed", "initial_speed"] + [
        f"{m}_{h}" for h in [2, 4, 6, 8] for m in ["projected", "path", "direction_loss"]
    ]:
        p["delta_" + metric] = p["opening_" + metric] - p["straight_" + metric]
    p["speed_band"] = pd.cut(
        (p.opening_past_speed + p.straight_past_speed) / 2,
        [0, 3, 5, np.inf],
        labels=["<3", "3–<5", "≥5"],
        right=False,
    )
    p["angle_band"] = pd.cut(
        p.opening_turn_angle, [0, 15, 30, 45], labels=["<15", "15–<30", "30–<45"], right=False
    )
    for _, g in p.groupby("screen"):
        u = g[["nfl_id", "opening_game_id", "opening_play_id"]].to_numpy()
        v = g[["nfl_id", "straight_game_id", "straight_play_id"]].to_numpy()
        assert len(np.unique(np.vstack([u, v]), axis=0)) == 2 * len(g)
    return p


def periods(p):
    return [
        ("rookie", p[p.season.eq(p.draft_year)]),
        ("later", p[p.season.gt(p.draft_year)]),
        ("all", p),
    ]


def slices(g):
    yield "all", "all", g
    for col in ["situation", "speed_band", "angle_band"]:
        for name, s in g.groupby(col, observed=True):
            yield col, str(name), s


def summarize_opening(p):
    rows = []
    for screen, d in p.groupby("screen"):
        for cohort, g in periods(d):
            for role, r in g.groupby("role"):
                for kind, label, s in slices(r):
                    for metric in ["past_speed", "initial_speed"] + [
                        f"{m}_{h}" for h in [2, 4, 6, 8] for m in ["projected", "path"]
                    ]:
                        z = s.dropna(subset=["delta_" + metric])
                        v = z.groupby("nfl_id")["delta_" + metric].mean().to_numpy()
                        if not len(v):
                            continue
                        lo, hi, _ = bootstrap(v, np.mean)
                        rows.append(
                            {
                                "screen": screen,
                                "period": cohort,
                                "role": role,
                                "stratum": kind,
                                "level": label,
                                "metric": metric,
                                "pairs": len(z),
                                "players": len(v),
                                "estimate": v.mean(),
                                "ci_low": lo,
                                "ci_high": hi,
                            }
                        )
    return pd.DataFrame(rows)


SCREENS = [
    ("primary", 0.30, 10, 1, False, False, False),
    ("same game", 0.30, 10, 1, True, False, False),
    ("same coverage and alignment", 0.30, 10, 1, False, True, False),
    ("same body rotation", 0.30, 10, 1, False, False, True),
    ("tighter geometry", 0.20, 7.5, 1, False, False, False),
    ("wider geometry", 0.50, 15, 1, False, False, False),
    ("braking gap >=0.5", 0.30, 10, 0.5, False, False, False),
    ("braking gap >=1.5", 0.30, 10, 1.5, False, False, False),
]


def braking_pairs(raw):
    meta = pd.read_parquet(CACHE / "defenders.parquet", columns=KEY + ["team_coverage_type"])
    sharp = (
        raw[raw.turn_angle.ge(45)]
        .dropna(
            subset=[
                "entry_speed",
                "turn_angle",
                "peak_braking",
                "exit_gain_0.5",
                "exit_distance_0.5",
                "speed_loss",
            ]
        )
        .merge(meta, on=KEY, validate="m:1")
    )
    rows = []
    for cohort, e in periods(sharp):
        for screen, ds, da, db, same_game, exact, body in SCREENS:
            used = set()
            keys = (
                ["nfl_id", "role", "season", "situation", "starting_posture", "exit_direction"]
                + (["game_id"] if same_game else [])
                + (["team_coverage_type", "lined_up_position"] if exact else [])
            )
            for _, g in e.groupby(keys, sort=False):
                if len(g) < 2:
                    continue
                a = g.reset_index(drop=True)
                speed = a.entry_speed.to_numpy()
                angle = a.turn_angle.to_numpy()
                brake = a.peak_braking.to_numpy()
                sg = abs(speed[:, None] - speed)
                ag = abs(angle[:, None] - angle)
                bg = brake[:, None] - brake
                distinct = (a.game_id.to_numpy()[:, None] != a.game_id.to_numpy()) | (
                    a.play_id.to_numpy()[:, None] != a.play_id.to_numpy()
                )
                legal = (sg <= ds) & (ag <= da) & (bg >= db) & distinct
                if body:
                    rot = a.body_rotation.to_numpy()
                    legal &= abs(rot[:, None] - rot) <= 15
                x, y = np.where(legal)
                costs = (sg[x, y] / ds) ** 2 + (ag[x, y] / da) ** 2
                for k in np.argsort(costs):
                    h, l = a.iloc[x[k]], a.iloc[y[k]]
                    plays = {(h.nfl_id, h.game_id, h.play_id), (l.nfl_id, l.game_id, l.play_id)}
                    if used & plays:
                        continue
                    used.update(plays)
                    rows.append(
                        {
                            "screen": screen,
                            "period": cohort,
                            "role": h.role,
                            "nfl_id": h.nfl_id,
                            "season": h.season,
                            "draft_year": h.draft_year,
                            "situation": h.situation,
                            "posture": h.starting_posture,
                            "exit_direction": h.exit_direction,
                            "high_game": h.game_id,
                            "high_play": h.play_id,
                            "high_center": h.center_ns,
                            "low_game": l.game_id,
                            "low_play": l.play_id,
                            "low_center": l.center_ns,
                            "high_speed": h.entry_speed,
                            "low_speed": l.entry_speed,
                            "high_angle": h.turn_angle,
                            "low_angle": l.turn_angle,
                            **{
                                f"delta_{m}": h[m] - l[m]
                                for m in [
                                    "peak_braking",
                                    "speed_loss",
                                    "entry_speed",
                                    "exit_speed",
                                    "exit_distance_0.3",
                                    "exit_distance_0.5",
                                    "exit_distance_1.0",
                                    "exit_gain_0.3",
                                    "exit_gain_0.5",
                                    "exit_gain_1.0",
                                ]
                            },
                        }
                    )
    p = pd.DataFrame(rows)
    p["speed_band"] = pd.cut(
        (p.high_speed + p.low_speed) / 2, [0, 2.5, np.inf], labels=["<2.5", "≥2.5"], right=False
    )
    p["angle_band"] = pd.cut(
        (p.high_angle + p.low_angle) / 2, [0, 90, np.inf], labels=["<90", "≥90"], right=False
    )
    for _, g in p.groupby(["screen", "period"]):
        a = g[["nfl_id", "high_game", "high_play"]].to_numpy()
        b = g[["nfl_id", "low_game", "low_play"]].to_numpy()
        assert len(np.unique(np.vstack([a, b]), axis=0)) == 2 * len(g)
    return p


def summarize_braking(p):
    rows = []
    role_compare = []
    sample = {}
    for (screen, period, role), g in p.groupby(["screen", "period", "role"]):
        for kind, label, s in slices(g):
            for metric in [
                "peak_braking",
                "speed_loss",
                "entry_speed",
                "exit_speed",
                "exit_distance_0.3",
                "exit_distance_0.5",
                "exit_distance_1.0",
                "exit_gain_0.3",
                "exit_gain_0.5",
                "exit_gain_1.0",
            ]:
                # For long-window sensitivity additionally use .5s on the identical complete-1.0s sample.
                for selection, z in [("available", s.dropna(subset=["delta_" + metric]))] + (
                    [
                        (
                            "complete 1.0 s",
                            s.dropna(subset=["delta_exit_distance_1.0", "delta_" + metric]),
                        )
                    ]
                    if metric.startswith("exit_distance_")
                    else []
                ):
                    v = z.groupby("nfl_id")["delta_" + metric].median().to_numpy()
                    if not len(v):
                        continue
                    lo, hi, boot = bootstrap(v, np.median, seed=23 if role == "CB" else 24)
                    rows.append(
                        {
                            "screen": screen,
                            "period": period,
                            "role": role,
                            "stratum": kind,
                            "level": label,
                            "metric": metric,
                            "sample": selection,
                            "pairs": len(z),
                            "players": len(v),
                            "estimate": np.median(v),
                            "ci_low": lo,
                            "ci_high": hi,
                        }
                    )
                    if boot is not None:
                        sample[(screen, period, kind, label, metric, selection, role)] = (
                            np.median(v),
                            boot,
                            len(v),
                        )
    for key, a in sample.items():
        if key[-1] != "CB":
            continue
        b = sample.get((*key[:-1], "safety"))
        if b is None:
            continue
        lo, hi = np.percentile(b[1] - a[1], [2.5, 97.5])
        role_compare.append(
            {
                **dict(
                    zip(
                        ["screen", "period", "stratum", "level", "metric", "sample"],
                        key[:-1],
                        strict=True,
                    )
                ),
                "CB_players": a[2],
                "safety_players": b[2],
                "safety_minus_CB": b[0] - a[0],
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(role_compare)


def within_cb_speed_check(p):
    d = p[
        (p.screen == "same season | same approach speed")
        & (p.role == "CB")
        & p.season.eq(p.draft_year)
    ].copy()
    d["high"] = (d.opening_past_speed + d.straight_past_speed) / 2 >= 5
    rows = []
    for label, keys in [
        ("within player", ["nfl_id"]),
        ("within player and situation", ["nfl_id", "situation"]),
    ]:
        w = d.groupby(keys + ["high"]).delta_projected_8.mean().unstack().dropna()
        v = (w[True] - w[False]).groupby("nfl_id").mean().to_numpy()
        lo, hi, _ = bootstrap(v, np.mean)
        rows.append(
            {
                "screen": label,
                "players": len(v),
                "estimate_high_minus_lower": v.mean(),
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows)


def run(combine, raw):
    OUT.mkdir(parents=True, exist_ok=True)
    o = opening_pairs(combine)
    o.to_csv(OUT / "stage1_opening_pairs.csv", index=False)
    summarize_opening(o).to_csv(OUT / "stage1_opening_sensitivity.csv", index=False)
    within_cb_speed_check(o).to_csv(OUT / "stage1_cb_within_player_speed.csv", index=False)
    print("Opening comparisons complete", flush=True)
    b = braking_pairs(raw)
    b.to_csv(OUT / "stage1_braking_pairs.csv", index=False)
    s, r = summarize_braking(b)
    s.to_csv(OUT / "stage1_braking_sensitivity.csv", index=False)
    r.to_csv(OUT / "stage1_role_difference.csv", index=False)
