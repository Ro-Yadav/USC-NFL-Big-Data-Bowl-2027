"""Check the Box-drill association and its held-out prediction performance."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut, StratifiedKFold

from .movement_profile import ANGLE_CATS, add_partitions, aggregate_games, sharp_half_open
from .paths import RESULTS_DIR
from .predict_exit import ALPHA, BOX_EXIT_FEATURE, CORE, SEEDS, context_fit, make_regressor, targets

EXIT_GAIN_METRIC = "exit_gain_0.5"


OUT = RESULTS_DIR / "movement_profile/position_followup"


def role_name(positions):
    return positions.replace({"FS": "safety", "SS": "safety"})


def candidate_correlations(combine, raw, speed_games):
    partition = add_partitions(raw, speed_games)
    metric = EXIT_GAIN_METRIC
    frame = (
        sharp_half_open(raw)
        .dropna(subset=[metric, "entry_speed", "turn_angle", "body_rotation", "facing_field"])
        .reset_index(drop=True)
        .merge(partition, on=["nfl_id", "game_id"], validate="m:1")
    )
    adjusted = np.full(len(frame), np.nan)
    for train, test in GroupKFold(5).split(frame, groups=frame.nfl_id):
        adjusted[test] = frame.iloc[test][metric] - context_fit(
            frame.iloc[train], frame.iloc[test], metric, ANGLE_CATS
        )
    frame["adjusted"] = adjusted
    x = combine[["nfl_id", "nfl_position", BOX_EXIT_FEATURE]].copy()
    x["role"] = role_name(x.nfl_position)
    groups = [
        ("all", frame),
        ("rookie events", frame[frame.season.eq(frame.draft_year)]),
        ("later events", frame[frame.season.gt(frame.draft_year)]),
    ]
    for split in ("chronological", "shared"):
        groups.extend((f"{split} {side}", frame[frame[split].eq(side)]) for side in ("A", "B"))
    rows, differences = [], []
    rng = np.random.default_rng(2204)
    for label, events in groups:
        p = x.join(aggregate_games(events, "adjusted").rename("gain"), on="nfl_id").dropna(
            subset=[BOX_EXIT_FEATURE, "gain"]
        )
        estimates = {}
        for role, g in p.groupby("role"):
            n = len(g)
            if n < 4:
                continue
            rho = spearmanr(g[BOX_EXIT_FEATURE], g.gain).statistic
            values = g[[BOX_EXIT_FEATURE, "gain"]].to_numpy()
            samples = rng.integers(n, size=(2000, n))
            r = rankdata(values[samples], axis=1)
            r -= r.mean(axis=1, keepdims=True)
            den = np.sqrt((r[:, :, 0] ** 2).sum(1) * (r[:, :, 1] ** 2).sum(1))
            boot = (r[:, :, 0] * r[:, :, 1]).sum(1)[den > 0] / den[den > 0]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            estimates[role] = (rho, boot)
            rows.append(
                {
                    "role": role,
                    "game_group": label,
                    "players": n,
                    "rho": rho,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
        if "CB" in estimates and "safety" in estimates:
            cb, safety = estimates["CB"], estimates["safety"]
            n = min(len(cb[1]), len(safety[1]))
            lo, hi = np.percentile(safety[1][:n] - cb[1][:n], [2.5, 97.5])
            differences.append(
                {
                    "game_group": label,
                    "safety_minus_CB_rho": safety[0] - cb[0],
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(differences), frame


def candidate_predictions(combine, frame):
    # One newly identified candidate, held-out-player diagnostic on all post-Combine games.
    metric = EXIT_GAIN_METRIC
    eligible = aggregate_games(frame, "adjusted").index
    players = combine[combine.nfl_id.isin(eligible)].dropna(subset=[BOX_EXIT_FEATURE]).copy()
    players["role"] = role_name(players.nfl_position)
    rows = []
    for role, g in players.groupby("role"):
        g = g.sort_values("nfl_id").reset_index(drop=True)
        for split, folds in [
            (str(seed), StratifiedKFold(3, shuffle=True, random_state=seed).split(g, g.draft_year))
            for seed in SEEDS[:2]
        ] + [("leave draft year out", LeaveOneGroupOut().split(g, groups=g.draft_year))]:
            for fold, (tr, te) in enumerate(folds):
                train, test = g.iloc[tr], g.iloc[te]
                y, z = targets(frame, train.nfl_id, test.nfl_id, metric, ANGLE_CATS)[
                    "context adjusted"
                ]
                y, z = y.reindex(train.nfl_id).to_numpy(), z.reindex(test.nfl_id).to_numpy()
                preds = {"role mean": np.full(len(test), y.mean())}
                for name, cols in [
                    ("box exit only", [BOX_EXIT_FEATURE]),
                    ("core", CORE),
                    ("core + box exit", CORE + [BOX_EXIT_FEATURE]),
                ]:
                    model = make_regressor(ALPHA)
                    model.fit(train[cols], y)
                    preds[name] = model.predict(test[cols])
                for model, values in preds.items():
                    rows.extend(
                        {
                            "role": role,
                            "split": split,
                            "fold": fold,
                            "nfl_id": pid,
                            "model": model,
                            "actual": actual,
                            "prediction": estimate,
                        }
                        for pid, actual, estimate in zip(test.nfl_id, z, values, strict=True)
                    )
    pred = pd.DataFrame(rows)
    pred["error2"] = (pred.actual - pred.prediction) ** 2
    estimates = []
    for (role, split), g in pred.groupby(["role", "split"]):
        wide = g.pivot(index="nfl_id", columns="model", values="error2")
        rng = np.random.default_rng(22)
        bs = rng.integers(len(wide), size=(5000, len(wide)))
        for model in wide:
            e = wide[model].to_numpy()
            for baseline in ["role mean", "core"]:
                ref = wide[baseline].to_numpy()
                skill = 1 - e.sum() / ref.sum()
                boot = 1 - e[bs].sum(1) / ref[bs].sum(1)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                estimates.append(
                    {
                        "role": role,
                        "split": split,
                        "model": model,
                        "baseline": baseline,
                        "players": len(wide),
                        "skill": skill,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
    return pred, pd.DataFrame(estimates)
