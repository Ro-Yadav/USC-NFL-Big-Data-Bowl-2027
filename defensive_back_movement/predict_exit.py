"""Build Combine features and fit player-held-out exit-movement models."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "exit_distance_0.5"

CONTEXT = ["entry_speed", "turn_angle", "body_rotation", "facing_field"]

CATEGORIES = ["nfl_position", "season", "mode"]

BODY = ["combine_height", "combine_weight"]

CORE = BODY + ["ten_yd_split", "forty", "vertical", "broad_jump"]

SEEDS = [20261222, 81, 317]

ALPHA = 10.0

BOX_EXIT_FEATURE = "box_exit_distance_0.5"


def combine_features(source):
    combine = pd.read_csv(source / "combine_timed.csv")
    drill_events = pd.read_parquet(source / "combine_events.parquet")
    box = drill_events.loc[
        drill_events.status.eq("included") & drill_events.drill_name.eq("BOX_DRILL")
    ]
    attempts = box.groupby(["nfl_id", "event_id", "attempt"])[TARGET].median()
    player_exit = attempts.groupby("nfl_id").median().rename(BOX_EXIT_FEATURE)
    return combine.join(player_exit, on="nfl_id")


def context_design(events, categories=CATEGORIES):
    x = events[CONTEXT + categories].copy()
    for col in CONTEXT:
        x[col + "_sq"] = x[col] ** 2
    x[categories] = x[categories].astype(str)
    return x


def context_fit(train, test, metric=TARGET, categories=CATEGORIES):
    """Fit the expected movement metric exclusively on training players."""
    numeric = CONTEXT + [col + "_sq" for col in CONTEXT]
    design = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categories,
            ),
        ]
    )
    model = make_pipeline(design, Ridge(alpha=1.0))
    # Give each player equal total weight, and give each of their games equal weight.
    games = train.groupby("nfl_id").game_id.transform("nunique")
    events = train.groupby(["nfl_id", "game_id"]).game_id.transform("size")
    weight = 1 / (games * events)
    weight = weight / weight.mean()
    model.fit(context_design(train, categories), train[metric], ridge__sample_weight=weight)
    return model.predict(context_design(test, categories))


def aggregate(events, values):
    d = events[["nfl_id", "game_id"]].copy()
    d["value"] = values
    return d.groupby(["nfl_id", "game_id"]).value.median().groupby("nfl_id").median()


def targets(events, train_ids, test_ids, metric=TARGET, categories=CATEGORIES):
    train = events[events.nfl_id.isin(train_ids)]
    test = events[events.nfl_id.isin(test_ids)]
    if set(train.nfl_id) & set(test.nfl_id):
        raise ValueError("Player leakage")
    # Crossfit context adjustment for training players, so training and test targets
    # have the same interpretation (distance beyond what other players' movement predicts).
    predicted = pd.Series(np.nan, index=train.index)
    for fit, val in GroupKFold(n_splits=4).split(train, groups=train.nfl_id):
        predicted.iloc[val] = context_fit(train.iloc[fit], train.iloc[val], metric, categories)
    expected_test = context_fit(train, test, metric, categories)
    raw_train = aggregate(train, train[metric].to_numpy())
    raw_test = aggregate(test, test[metric].to_numpy())
    adjusted_train = aggregate(train, train[metric].to_numpy() - predicted.to_numpy())
    adjusted_test = aggregate(test, test[metric].to_numpy() - expected_test)
    return {"raw": (raw_train, raw_test), "context adjusted": (adjusted_train, adjusted_test)}


def make_regressor(alpha):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=alpha),
    )


def evaluate(predictions):
    rng = np.random.default_rng(6281)
    rows = []
    for key, frame in predictions.groupby(["cohort", "split", "target", "alpha"]):
        actual = frame[frame.model.eq("reference mean")].set_index("nfl_id").observed
        reference = (
            frame[frame.model.eq("reference mean")]
            .set_index("nfl_id")
            .error.reindex(actual.index)
            .to_numpy()
        )
        y = actual.to_numpy()
        n = len(y)
        sample = rng.integers(0, n, (2000, n))
        for model, g in frame.groupby("model"):
            p = g.set_index("nfl_id").reindex(actual.index).predicted.to_numpy()
            e = y - p
            mae = np.abs(e).mean()
            rmse = np.sqrt(np.mean(e**2))
            denom = np.sum((y - y.mean()) ** 2)
            r2 = 1 - np.sum(e**2) / denom
            skill = 1 - np.sum(e**2) / np.sum(reference**2)
            rho = (
                spearmanr(y, p).statistic
                if np.ptp(p) > 0 and model not in ["reference mean", "reference median"]
                else np.nan
            )
            delta = np.abs(e) - np.abs(reference)
            ci = np.percentile(delta[sample].mean(axis=1), [2.5, 97.5])
            skill_dist = 1 - (e[sample] ** 2).sum(axis=1) / (reference[sample] ** 2).sum(axis=1)
            slo, shi = np.percentile(skill_dist, [2.5, 97.5])
            rows.append(
                {
                    **dict(zip(["cohort", "split", "target", "alpha"], key, strict=True)),
                    "model": model,
                    "players": n,
                    "mae": mae,
                    "rmse": rmse,
                    "r2": r2,
                    "rank_rho": rho,
                    "delta_mae_vs_mean": delta.mean(),
                    "delta_mae_ci_low": ci[0],
                    "delta_mae_ci_high": ci[1],
                    "skill_vs_mean": skill,
                    "skill_ci_low": slo,
                    "skill_ci_high": shi,
                    "observed_sd": y.std(ddof=1),
                }
            )
    return pd.DataFrame(rows)
