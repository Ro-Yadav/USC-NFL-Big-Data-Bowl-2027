"""Check the selected Combine associations separately by game period."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

AUSTIN = "TERYL_AUSTIN_DRILL_2 | overall | exit_distance_0.5"

BOX_EXIT = "BOX_DRILL | overall | exit_distance_0.5"

BOX_LAST = "BOX_DRILL | phase 3 | exit_distance_0.5"

BOX_BRAKE = "BOX_DRILL | overall | peak_braking"

CANDIDATES = [
    ("CB shallow opening | drive_distance_0.8", AUSTIN, "forty"),
    ("CB shallow opening man/deep | drive_distance_0.8", AUSTIN, "forty"),
    ("Safety all sharp | exit_gain_0.5", BOX_LAST, BOX_EXIT),
    ("Safety sharp square other man/underneath | exit_gain_0.5", BOX_BRAKE, "forty"),
    ("Safety sharp half-open | exit_gain_0.5", BOX_EXIT, "forty"),
]


def partial_rank(d, first, second, controls):
    x = rankdata(d[first])
    y = rankdata(d[second])
    cov = pd.get_dummies(d.draft_year.astype(str), drop_first=True).to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(d)), cov] + [rankdata(d[c]) for c in controls])
    a = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    b = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-8:
        return np.nan
    return np.corrcoef(a, b)[0, 1]


def associations(combine, profiles, features):
    rows, comparisons = [], []
    rng = np.random.default_rng(2326)
    for outcome, candidate, reference in CANDIDATES:
        full = profiles[(profiles.outcome.eq(outcome)) & profiles.game_group.eq("all")]
        for period, frame in full.groupby("period"):
            d = frame.merge(features.reset_index(), on="nfl_id", validate="1:1").merge(
                combine[["nfl_id", "draft_year"]], on="nfl_id", validate="1:1"
            )
            for label, control in [
                ("candidate observed", None),
                ("common candidate/reference", []),
                ("draft year and sprint adjusted", ["forty", "ten_yd_split"]),
            ]:
                cols = [candidate, "value"] + ([] if control is None else [reference, *control])
                g = d.dropna(subset=list(set(cols)))
                minimum = 15 if label == "draft year and sprint adjusted" else 8
                if len(g) < minimum:
                    continue
                rho = (
                    spearmanr(g[candidate], g.value).statistic
                    if control is None or label == "common candidate/reference"
                    else partial_rank(g, candidate, "value", control)
                )
                strata = [x.index.to_numpy() for _, x in g.groupby("draft_year")]
                boot = []
                delta = []
                for _ in range(1000):
                    sample = g.loc[
                        np.concatenate([rng.choice(ids, len(ids), replace=True) for ids in strata])
                    ]
                    if sample[candidate].nunique() < 2 or sample.value.nunique() < 2:
                        continue
                    stat = (
                        spearmanr(sample[candidate], sample.value).statistic
                        if control is None or label == "common candidate/reference"
                        else partial_rank(sample, candidate, "value", control)
                    )
                    if np.isfinite(stat):
                        boot.append(stat)
                    if label == "common candidate/reference" and sample[reference].nunique() > 1:
                        delta.append(stat - spearmanr(sample[reference], sample.value).statistic)
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append(
                    {
                        "outcome": outcome,
                        "feature": candidate,
                        "period": period,
                        "screen": label,
                        "players": len(g),
                        "rho": rho,
                        "ci_low": lo,
                        "ci_high": hi,
                    }
                )
                if label == "common candidate/reference":
                    ref = spearmanr(g[reference], g.value).statistic
                    lo, hi = np.percentile(delta, [2.5, 97.5])
                    comparisons.append(
                        {
                            "outcome": outcome,
                            "feature": candidate,
                            "reference": reference,
                            "period": period,
                            "players": len(g),
                            "candidate_rho": rho,
                            "reference_rho": ref,
                            "difference": rho - ref,
                            "ci_low": lo,
                            "ci_high": hi,
                        }
                    )
    return pd.DataFrame(rows), pd.DataFrame(comparisons)
