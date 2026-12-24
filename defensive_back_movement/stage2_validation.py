"""Validate three-turn Box and W drill measurements on matched attempts."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold

from .combine_phase_discovery import nfl_cases
from .focused_validation import partial_rank
from .movement_profile import ANGLE_CATS
from .paths import MEASUREMENTS_DIR
from .predict_exit import ALPHA, CONTEXT, CORE, SEEDS, evaluate, make_regressor, targets
from .stage1_validation import OUT, bootstrap

KEYS = ["drill_name", "nfl_id", "event_id", "attempt"]

DRILLS = ["BOX_DRILL", "W_DRILL"]

WINDOWS = ["0.3", "0.5", "1.0"]

TARGETS = [
    "Safety all sharp | exit_gain_0.5",
    "Safety sharp half-open | exit_gain_0.5",
    "CB shallow opening | drive_distance_0.8",
]


def phase_data():
    e = pd.read_parquet(MEASUREMENTS_DIR / "combine_events.parquet")
    e = (
        e[e.status.eq("included") & e.drill_name.isin(DRILLS)]
        .sort_values(KEYS + ["center_ns"])
        .copy()
    )
    e["phase"] = e.groupby(KEYS).cumcount() + 1
    e["count"] = e.groupby(KEYS).phase.transform("size")
    details, contrasts, features, stability, audit, boundary_common = [], [], [], [], [], []
    for drill, g in e.groupby("drill_name"):
        d = g[g["count"].eq(3)]
        assert d["center_ns"].notna().all()
        timing = d.groupby(KEYS).center_ns.apply(lambda v: (np.diff(v.to_numpy()) > 0).all())
        assert timing.all()
        d = d.copy()
        d["previous_phase_gap"] = (d.start_ns - d.groupby(KEYS).end_ns.shift()) / 1e9
        assert d.previous_phase_gap.dropna().gt(0).all()
        for phase, q in d.groupby("phase"):
            audit.append(
                {
                    "drill": drill,
                    "phase": phase,
                    "events": len(q),
                    "median_entry_speed": q.entry_speed.median(),
                    "median_turn_angle": q.turn_angle.median(),
                    "median_turn_duration": q.turn_duration.median(),
                    "min_gap_from_previous_end": q.previous_phase_gap.min(),
                    **{f"complete_{h}": q[f"exit_distance_{h}"].notna().sum() for h in WINDOWS},
                    "0.5_heading_change_or_stall": q["exit_status_0.5"]
                    .eq("exit heading changes or movement stalls")
                    .sum(),
                }
            )
        metrics = ["peak_braking", "entry_speed", "turn_angle"] + [
            f"{m}_{h}" for h in WINDOWS for m in ["exit_distance", "exit_gain"]
        ]
        w = d.pivot(index=KEYS, columns="phase", values=metrics)
        repeats = d[KEYS].drop_duplicates().groupby("nfl_id").size()
        both = w[["exit_distance_0.3", "exit_distance_0.5"]].dropna()
        for horizon in ("0.3", "0.5"):
            a = both["exit_distance_" + horizon]
            z = (
                a.assign(whole=a.median(axis=1), final_minus_whole=a[3] - a.median(axis=1))
                .groupby("nfl_id")
                .median()
            )
            z.columns = ["first", "middle", "final", "whole", "final_minus_whole"]
            boundary_common.append(
                z.reset_index().assign(drill=drill, metric=f"exit_distance_{horizon}")
            )
        for metric in ["peak_braking"] + [
            f"{m}_{h}" for h in WINDOWS for m in ["exit_distance", "exit_gain"]
        ]:
            # Use exactly the same three measured turns for the whole and individual features.
            common = w[metric].dropna()
            if common.empty:
                continue
            for col in [1, 2, 3]:
                details.append(
                    {
                        "drill": drill,
                        "metric": metric,
                        "phase": col,
                        "attempts_exact_three": len(w),
                        "players_exact_three": len(repeats),
                        "repeated_players": sum(repeats.ge(2)),
                        "attempts_phase_observed": w[(metric, col)].count(),
                        "attempts_all_three": len(common),
                        "players_all_three": common.index.get_level_values("nfl_id").nunique(),
                        "median_observed": w[(metric, col)].groupby("nfl_id").median().median(),
                        "median_common": common[col].groupby("nfl_id").median().median(),
                    }
                )
            p = (
                common.assign(
                    whole=common.median(axis=1), last_minus_whole=common[3] - common.median(axis=1)
                )
                .groupby("nfl_id")
                .median()
            )
            p.columns = ["first", "middle", "final", "whole", "final_minus_whole"]
            features.append(p.reset_index().assign(drill=drill, metric=metric))
            similar = (abs(w[("entry_speed", 3)] - w[("entry_speed", 2)]) <= 0.5) & (
                abs(w[("turn_angle", 3)] - w[("turn_angle", 2)]) <= 15
            )
            # Direction chosen ahead of results: positive values mean greater middle braking or final burst.
            a, b = (2, 3) if metric == "peak_braking" else (3, 2)
            pair_delta = (w[(metric, a)] - w[(metric, b)]).dropna()
            for screen, v in [
                ("available phase pair", pair_delta),
                ("similar speed/angle", pair_delta[similar.reindex(pair_delta.index)]),
                ("all three observed", pair_delta.reindex(common.index)),
            ]:
                values = v.dropna().groupby("nfl_id").median().to_numpy()
                if not len(values):
                    continue
                lo, hi, _ = bootstrap(values, np.median)
                contrasts.append(
                    {
                        "drill": drill,
                        "metric": metric,
                        "contrast": f"{a}-{b}",
                        "screen": screen,
                        "attempts": len(v),
                        "players": len(values),
                        "estimate": np.median(values),
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
        for phase in [1, 2, 3]:
            for first, second in [("0.3", "0.5"), ("0.5", "1.0")]:
                z = (
                    pd.concat(
                        [
                            w[("exit_distance_" + first, phase)],
                            w[("exit_distance_" + second, phase)],
                        ],
                        axis=1,
                    )
                    .dropna()
                    .groupby("nfl_id")
                    .median()
                )
                if len(z) >= 8:
                    stability.append(
                        {
                            "drill": drill,
                            "phase": phase,
                            "windows": f"{first} vs {second}",
                            "players": len(z),
                            "rho": spearmanr(z.iloc[:, 0], z.iloc[:, 1]).statistic,
                        }
                    )
    pd.DataFrame(audit).to_csv(OUT / "stage2_phase_geometry_audit.csv", index=False)
    pd.concat(boundary_common, ignore_index=True).to_csv(
        OUT / "stage2_common_window_features.csv", index=False
    )
    return (
        pd.DataFrame(details),
        pd.DataFrame(contrasts),
        pd.concat(features, ignore_index=True),
        pd.DataFrame(stability),
    )


def correlation_comparison(features, profiles, combine):
    rows = []
    rng = np.random.default_rng(20261223)
    for (drill, metric), f in features[features.metric.str.startswith("exit_distance")].groupby(
        ["drill", "metric"]
    ):
        for outcome in TARGETS:
            subset = profiles[profiles.outcome.eq(outcome)]
            for (period, game_group), d in subset.groupby(["period", "game_group"]):
                g = d.merge(f, on="nfl_id", validate="1:1").merge(
                    combine[["nfl_id", "draft_year", "forty", "ten_yd_split"]],
                    on="nfl_id",
                    validate="1:1",
                )
                if len(g) < 8 or min(g[["value", "whole", "final"]].nunique()) < 2:
                    continue
                y = g.value.to_numpy()
                whole = g.whole.to_numpy()
                final = g.final.to_numpy()
                rh = spearmanr(y, whole).statistic
                rf = spearmanr(y, final).statistic
                # Stratified bootstrap of same-athlete differences; use vectorized ranks.
                from scipy.stats import rankdata

                strata = [
                    np.flatnonzero(g.draft_year.to_numpy() == year)
                    for year in g.draft_year.unique()
                ]
                samples = np.column_stack(
                    [rng.choice(idx, size=(1500, len(idx)), replace=True) for idx in strata]
                )
                z = rankdata(np.column_stack([y, whole, final])[samples], axis=1)
                z -= z.mean(axis=1, keepdims=True)
                norm = np.sqrt((z * z).sum(axis=1))
                legal = (norm > 0).all(axis=1)
                r1 = (z[:, :, 0] * z[:, :, 1]).sum(1)[legal] / (norm[:, 0] * norm[:, 1])[legal]
                r2 = (z[:, :, 0] * z[:, :, 2]).sum(1)[legal] / (norm[:, 0] * norm[:, 2])[legal]
                lo, hi = np.percentile(r2 - r1, [2.5, 97.5])
                abs_lo, abs_hi = np.percentile(abs(r2) - abs(r1), [2.5, 97.5])
                complete = g.dropna(subset=["forty", "ten_yd_split"])
                adj_whole = adj_final = np.nan
                if len(complete) >= 15:
                    adj_whole = partial_rank(complete, "whole", "value", ["forty", "ten_yd_split"])
                    adj_final = partial_rank(complete, "final", "value", ["forty", "ten_yd_split"])
                rows.append(
                    {
                        "drill": drill,
                        "metric": metric,
                        "outcome": outcome,
                        "period": period,
                        "game_group": game_group,
                        "players": len(g),
                        "whole_rho": rh,
                        "final_rho": rf,
                        "difference": rf - rh,
                        "diff_ci_low": lo,
                        "diff_ci_high": hi,
                        "absolute_rho_difference": abs(rf) - abs(rh),
                        "absolute_diff_ci_low": abs_lo,
                        "absolute_diff_ci_high": abs_hi,
                        "sprint_complete_players": len(complete),
                        "adjusted_whole_rho": adj_whole,
                        "adjusted_final_rho": adj_final,
                    }
                )
    return pd.DataFrame(rows)


def fit_models(features, profiles, combine, raw):
    outcome_frames = {
        label: (f, m) for label, f, m in nfl_cases(raw[raw.season.eq(raw.draft_year)])
    }
    rows, skipped = [], []
    # Primary .5 s and pre-specified shorter .3 s sensitivity, same cohort for all arms.
    for (drill, window), f in features[
        features.metric.isin(["exit_distance_0.3", "exit_distance_0.5"])
    ].groupby(["drill", "metric"]):
        for outcome in TARGETS:
            source, metric = outcome_frames[outcome]
            source = source.dropna(subset=[metric, *CONTEXT]).reset_index(drop=True)
            support = profiles[
                (profiles.period.eq("rookie"))
                & profiles.game_group.eq("all")
                & profiles.outcome.eq(outcome)
            ].nfl_id
            p = (
                combine[combine.nfl_id.isin(support)]
                .merge(f[["nfl_id", "whole", "middle", "final"]], on="nfl_id", validate="1:1")
                .sort_values("nfl_id")
                .reset_index(drop=True)
            )
            label = drill + " | " + window + " | " + outcome
            if len(p) < 15 or p.draft_year.nunique() < 3 or p.draft_year.value_counts().min() < 3:
                skipped.append(
                    {
                        "cohort": label,
                        "players": len(p),
                        "reason": "insufficient common exact-three athletes or draft-class support",
                    }
                )
                continue
            splits = [
                (
                    str(seed),
                    StratifiedKFold(3, shuffle=True, random_state=seed).split(p, p.draft_year),
                )
                for seed in SEEDS[:2]
            ] + [("leave draft year out", LeaveOneGroupOut().split(p, groups=p.draft_year))]
            for split, folds in splits:
                for fold, (tr, te) in enumerate(folds):
                    train, test = p.iloc[tr], p.iloc[te]
                    y, z = targets(source, train.nfl_id, test.nfl_id, metric, ANGLE_CATS)[
                        "context adjusted"
                    ]
                    y, z = y.reindex(train.nfl_id).to_numpy(), z.reindex(test.nfl_id).to_numpy()
                    pred = {"reference mean": np.full(len(test), y.mean())}
                    for name, cols in [
                        ("core", CORE),
                        ("whole only", ["whole"]),
                        ("final only", ["final"]),
                        ("middle only", ["middle"]),
                        ("core + whole", CORE + ["whole"]),
                        ("core + final", CORE + ["final"]),
                        ("core + whole + final", CORE + ["whole", "final"]),
                    ]:
                        est = make_regressor(ALPHA)
                        est.fit(train[cols], y)
                        pred[name] = est.predict(test[cols])
                    for name, values in pred.items():
                        rows.extend(
                            {
                                "cohort": label,
                                "target": "context adjusted",
                                "split": split,
                                "fold": fold,
                                "model": name,
                                "alpha": ALPHA,
                                "nfl_id": n,
                                "observed": a,
                                "predicted": b,
                                "error": a - b,
                            }
                            for n, a, b in zip(test.nfl_id, z, values, strict=True)
                        )
    p = pd.DataFrame(rows)
    return p, pd.DataFrame(skipped)


def increment(pred):
    rows = []
    rng = np.random.default_rng(22)
    p = pred.assign(error2=pred.error**2)
    for (cohort, split), g in p.groupby(["cohort", "split"]):
        w = g.pivot(index="nfl_id", columns="model", values="error2")
        bs = rng.integers(len(w), size=(4000, len(w)))
        for new, ref in [
            ("final only", "whole only"),
            ("core + final", "core + whole"),
            ("core + whole + final", "core + whole"),
            ("core + final", "core"),
        ]:
            a = w[new].to_numpy()
            b = w[ref].to_numpy()
            skill = 1 - a.sum() / b.sum()
            v = 1 - a[bs].sum(1) / b[bs].sum(1)
            lo, hi = np.percentile(v, [2.5, 97.5])
            rows.append(
                {
                    "cohort": cohort,
                    "split": split,
                    "model": new,
                    "reference": ref,
                    "players": len(w),
                    "skill": skill,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return pd.DataFrame(rows)


def run(combine, raw, profiles):
    OUT.mkdir(parents=True, exist_ok=True)
    details, contrasts, features, stability = phase_data()
    details.to_csv(OUT / "stage2_phase_support.csv", index=False)
    contrasts.to_csv(OUT / "stage2_phase_contrasts.csv", index=False)
    features.to_csv(OUT / "stage2_common_phase_features.csv", index=False)
    stability.to_csv(OUT / "stage2_boundary_sensitivity.csv", index=False)
    corr = correlation_comparison(features, profiles, combine)
    corr.to_csv(OUT / "stage2_common_cohort_correlations.csv", index=False)
    common_window = pd.read_csv(OUT / "stage2_common_window_features.csv")
    correlation_comparison(common_window, profiles, combine).to_csv(
        OUT / "stage2_same_attempt_window_correlations.csv", index=False
    )
    pred, skipped = fit_models(features, profiles, combine, raw)
    pred.to_csv(OUT / "stage2_predictions.csv", index=False)
    skipped.to_csv(OUT / "stage2_model_skipped.csv", index=False)
    evaluate(pred).to_csv(OUT / "stage2_model_comparison.csv", index=False)
    inc = increment(pred)
    inc.to_csv(OUT / "stage2_incremental_skill.csv", index=False)
