"""
bdb_reps.py: measurement math for the main notebook (Ben_EDA/).

Steps 2, 4 and 5 of the argument:
- reliability: attempt-to-attempt agreement, Spearman-Brown, reps needed for a target;
- why 0.8: what a given reliability does to an injury effect, to the sample needed, and to whether the same player is flagged twice;
- split-half reliability curves from game reps (does Spearman-Brown hold in real data?);
- theme scores built from several reps (fade, consistency, left/right balance) and how many more reps they need than a plain average;
- Combine break measures for the DB and receiver drills;
- the theme map used to group the in-season signals.
"""
import numpy as np
import pandas as pd
from scipy import stats

import bdb_core as bc
import bdb_sweep as bs

TARGET = 0.8
SEED = 0
MIN_LEVEL_R = 0.30          # a theme-score ratio is only estimated when the plain average of the same reps reaches this
MAX_SPEED, TURN_SPEED_MIN = 12.5, 2.0

# ------------------------------------------------------------------ themes
# measure -> (theme, can a drill measure it?)
THEME_OF = {}
_THEMES = {
    "Fade": (True, ["top_fade", "q4_fade", "fat_top", "fat_dec", "resp_fade", "recovery", "repeat_sprint", "sustained",
                    "to_whistle", "signature"]),
    "Consistency across reps": (True, ["cv_dec", "cv_top", "route_consist", "flip_cv"]),
    "Left/right balance": (True, ["asym_turn", "asym_keep", "asym_sharp"]),
    "Break mechanics": (True, ["cod_cost", "brake_to_go", "jerk", "route_turn_z", "route_entry_z", "route_exit_z", "route_keep_z",
                               "turn_rate", "decel", "dec_fast", "retention", "bp_speed", "closing", "flip_time"]),
    "Reaction to the ball": (True, ["react_time"]),
    "Speed and break exposure": (False, ["top_speed", "deep_top", "man_top", "turn_fast", "hsd_pp", "bp_time_pp", "sprint_share",
                                         "hs_pp", "game_hs", "hdec_pp", "hacc_pp", "dist_pp", "game_dist", "game_hdec", "sharp_pp",
                                         "turn_load_pp", "effort_per_rep", "cuts_per_play", "targets", "tackles", "yac"]),
    "Contact-point braking": (False, ["catch_dec"]),
    "Line play (burst, get-off)": (False, ["A0", "S0", "burst", "first_step", "get_off", "lat", "retreat", "stop_power",
                                            "passpro_time", "pressures_allowed", "rushers_faced"]),
}
for _t, (_d, _ms) in _THEMES.items():
    for _m in _ms:
        THEME_OF[_m] = _t
DRILL_THEMES = [t for t, (d, _) in _THEMES.items() if d]
THEME_ORDER = list(_THEMES)

READING_NAME = {"_m1": "last game vs. normal", "_l2": "last 2 games vs. normal", "_trend": "season trend",
                "_acwr": "workload ratio", "_chg": "last game vs. normal", "_lvl": "season level (trait)"}


def theme_of(measure):
    return THEME_OF.get(measure, "Other")


def reading_of(signal):
    for suf, name in READING_NAME.items():
        if signal.endswith(suf):
            return name
    return "pattern"


# ------------------------------------------------------------------ reliability basics
def spearman_brown(r, k):
    return bc.spearman_brown(r, k)


def reps_for(r, target=TARGET):
    return bc.reps_for(r, target)


def single_rep_r(r_k, k):
    """Invert Spearman-Brown: the one-rep reliability implied by reliability r_k of a k-rep average."""
    return r_k / (k - (k - 1) * r_k)


def spearman_ci(r, n, alpha=0.05):
    if not np.isfinite(r) or n < 4:
        return np.nan, np.nan
    z, se = np.arctanh(np.clip(r, -0.999, 0.999)), 1.06 / np.sqrt(n - 3)        # Fieller-Hartley-Pearson SE for Spearman
    q = stats.norm.ppf(1 - alpha / 2)
    return np.tanh(z - q * se), np.tanh(z + q * se)


def attempt_reliability(att, measures, by=("group", "drill_name"), min_pairs=20):
    """Attempt 1 vs attempt 2 (first two attempts) Spearman r for each group x drill x measure."""
    rows = []
    for key, d in att.groupby(list(by)):
        d = d.sort_values(["drill_name", "attempt"])
        d = d.assign(rank=d.groupby(["nfl_id", "drill_name"]).cumcount())
        d = d[d["rank"] <= 1]
        for m in measures:
            if m not in d:
                continue
            w = d.pivot_table(index=["nfl_id", "drill_name"], columns="rank", values=m)
            if not {0, 1} <= set(w.columns):
                continue
            w = w.dropna(subset=[0, 1])
            if len(w) < min_pairs:
                continue
            r = w[0].corr(w[1], method="spearman")
            lo, hi = spearman_ci(r, len(w))
            rows.append(dict(zip(by, key if isinstance(key, tuple) else (key,)), measure=m, pairs=len(w), r=r, r_lo=lo, r_hi=hi,
                             reps_for_0_8=reps_for(r), reps_lo=reps_for(hi), reps_hi=reps_for(lo)))
    return pd.DataFrame(rows)


def cross_drill_reliability(first, measure, by="group", n_split=50, min_drills=4, seed=SEED):
    """Reliability of a player's average across all the drills he ran (one attempt each, z-scored within drill):
    random split of his drills into two halves, correlation of the half-averages, stepped up to the full set."""
    rng = np.random.default_rng(seed)
    rows = []
    for g, d in first.dropna(subset=[measure]).groupby(by):
        per = {p: v[measure].to_numpy() for p, v in d.groupby("nfl_id") if len(v) >= min_drills}
        if len(per) < 20:
            continue
        rs = []
        for _ in range(n_split):
            a, b = [], []
            for v in per.values():
                idx = rng.permutation(len(v)); h = len(v) // 2
                a.append(v[idx[:h]].mean()); b.append(v[idx[h:2 * h]].mean())
            rs.append(stats.spearmanr(a, b)[0])
        r_half = float(np.median(rs))
        rows.append(dict(group=g, measure=measure, players=len(per), drills_per_player=float(np.median([len(v) for v in per.values()])),
                         half_r=r_half, full_r=spearman_brown(r_half, 2) if r_half > 0 else r_half))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ why 0.8
def flag_agreement(rel, top=0.25, n=200_000, seed=SEED):
    """If a player is in the top quarter on one measurement, the chance he is in the top quarter again on a second,
    independent measurement with the same reliability (bivariate normal with correlation = reliability)."""
    rng = np.random.default_rng(seed)
    t = rng.standard_normal(n)
    e = np.sqrt(1 / max(rel, 1e-9) - 1)
    a, b = t + e * rng.standard_normal(n), t + e * rng.standard_normal(n)
    qa, qb = np.quantile(a, 1 - top), np.quantile(b, 1 - top)
    return float(((a > qa) & (b > qb)).sum() / (a > qa).sum())


def why_08_table(true_or=2.0, rels=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)):
    """For a true odds ratio per SD, what a measure with reliability `rel` shows.
    Standardized slope attenuates by sqrt(rel) (regression dilution), the players needed to detect it scale by 1/rel."""
    b = np.log(true_or)
    rows = []
    for r in rels:
        rows.append(dict(reliability=r, effect_kept=np.sqrt(r), observed_or=np.exp(b * np.sqrt(r)),
                         players_needed_vs_perfect=1 / r, same_player_flagged_again=flag_agreement(r)))
    return pd.DataFrame(rows)


def marginal_gain(r1, k_max=20):
    """Reliability added by each extra rep, for one-rep reliability r1."""
    k = np.arange(1, k_max + 1)
    rel = spearman_brown(r1, k)
    return pd.DataFrame(dict(reps=k, reliability=rel, gain_from_last_rep=np.r_[rel[0], np.diff(rel)]))


# ------------------------------------------------------------------ game reps: split-half curves
def _corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return stats.spearmanr(a[ok], b[ok])[0] if ok.sum() >= 20 else np.nan


def split_half_curve(reps, measure, ks=(1, 2, 4, 8, 16), unit=("nflId", "season"), n_draws=20, seed=SEED):
    """Reliability of the average of k reps: two disjoint random sets of k reps per player-season, correlation across
    players. Repeated `n_draws` times (median). Players need at least 2k reps with the measure."""
    rng = np.random.default_rng(seed)
    pools = [v for _, v in reps.dropna(subset=[measure]).groupby(list(unit))[measure]]
    pools = [v.to_numpy(float) for v in pools]
    rows = []
    for k in ks:
        ok = [v for v in pools if len(v) >= 2 * k]
        if len(ok) < 20:
            continue
        rs = []
        for _ in range(n_draws):
            a, b = np.empty(len(ok)), np.empty(len(ok))
            for i, v in enumerate(ok):
                idx = rng.choice(len(v), 2 * k, replace=False)
                a[i], b[i] = v[idx[:k]].mean(), v[idx[k:]].mean()
            rs.append(_corr(a, b))
        rows.append(dict(measure=measure, reps=k, players=len(ok), observed=float(np.nanmedian(rs))))
    out = pd.DataFrame(rows)
    if len(out):
        r1 = fit_single_rep(out.reps.to_numpy(), out.observed.to_numpy())
        out["r1_fit"] = r1
        out["predicted"] = spearman_brown(r1, out.reps) if np.isfinite(r1) else np.nan
    return out


def fit_single_rep(ks, rs):
    """Least-squares one-rep reliability for observed (k, r_k) pairs under Spearman-Brown."""
    ks, rs = np.asarray(ks, float), np.asarray(rs, float)
    ok = np.isfinite(rs)
    if ok.sum() == 0:
        return np.nan
    grid = np.linspace(-0.2, 0.99, 2381)
    sse = [np.nansum((spearman_brown(g, ks[ok]) - rs[ok]) ** 2) if g > -1 / ks[ok].max() else np.inf for g in grid]
    return float(grid[int(np.argmin(sse))])


# ------------------------------------------------------------------ theme scores: how many more reps than an average?
def _score(kind, vals, sides=None):
    if kind == "level":
        return np.nanmean(vals)
    if kind == "fade":                                   # later half minus earlier half (reps kept in order)
        h = len(vals) // 2
        return np.nanmean(vals[h:]) - np.nanmean(vals[:h])
    if kind == "consistency":                            # log SD across reps
        sd = np.nanstd(vals, ddof=1)
        return np.log(sd) if sd > 0 else np.nan
    if kind == "balance":                                # left minus right
        return np.nanmean(vals[sides == "L"]) - np.nanmean(vals[sides == "R"])
    raise ValueError(kind)


def score_curve(reps, measure, kind, ks, order_col="snap_time", n_draws=20, min_players=30, seed=SEED):
    """Split-half reliability of a theme score built from k reps, next to the plain average of the same reps.
    - fade: two different games; in each, the first k/2 and the last k/2 reps of the game (in order);
    - consistency: two disjoint random sets of k reps from the player-season;
    - balance: two disjoint random sets of k/2 left and k/2 right reps.
    Returns observed reliability for the score and for the average (level) of the very same reps."""
    rng = np.random.default_rng(seed)
    d = reps.dropna(subset=[measure]).copy()
    rows = []
    if kind == "fade":
        games = {key: [g.sort_values(order_col)[measure].to_numpy(float) for _, g in v.groupby("gameId")]
                 for key, v in d.groupby(["nflId", "season"])}
    elif kind == "balance":
        d = d[d.side.isin(["L", "R"])]
        pools = {key: (v[measure].to_numpy(float), v.side.to_numpy()) for key, v in d.groupby(["nflId", "season"])}
    else:
        pools = {key: v[measure].to_numpy(float) for key, v in d.groupby(["nflId", "season"])}
    for k in ks:
        h = k // 2
        rs_s, rs_l, n_ok = [], [], 0
        for _ in range(n_draws):
            A, B, LA, LB = [], [], [], []
            if kind == "fade":
                for gl in games.values():
                    long = [g for g in gl if len(g) >= k]
                    if len(long) < 2:
                        continue
                    i, j = rng.choice(len(long), 2, replace=False)
                    xa = np.r_[long[i][:h], long[i][-h:]]; xb = np.r_[long[j][:h], long[j][-h:]]
                    A.append(_score("fade", xa)); B.append(_score("fade", xb)); LA.append(xa.mean()); LB.append(xb.mean())
            elif kind == "balance":
                for v, s in pools.values():
                    li, ri = np.flatnonzero(s == "L"), np.flatnonzero(s == "R")
                    if len(li) < 2 * h or len(ri) < 2 * h:
                        continue
                    li, ri = rng.permutation(li), rng.permutation(ri)
                    ia, ib = np.r_[li[:h], ri[:h]], np.r_[li[h:2 * h], ri[h:2 * h]]
                    A.append(_score("balance", v[ia], s[ia])); B.append(_score("balance", v[ib], s[ib]))
                    LA.append(v[ia].mean()); LB.append(v[ib].mean())
            else:
                for v in pools.values():
                    if len(v) < 2 * k:
                        continue
                    idx = rng.choice(len(v), 2 * k, replace=False)
                    A.append(_score(kind, v[idx[:k]])); B.append(_score(kind, v[idx[k:]]))
                    LA.append(v[idx[:k]].mean()); LB.append(v[idx[k:]].mean())
            n_ok = len(A)
            if n_ok < min_players:
                break
            rs_s.append(_corr(np.array(A), np.array(B))); rs_l.append(_corr(np.array(LA), np.array(LB)))
        if n_ok >= min_players and rs_s:
            rows.append(dict(measure=measure, kind=kind, reps=k, players=n_ok,
                             score_r=float(np.nanmedian(rs_s)), level_r=float(np.nanmedian(rs_l))))
    return pd.DataFrame(rows)


def score_multiplier(curve):
    """How many times more reps the theme score needs than the plain average to reach the same reliability,
    from one-rep reliabilities fitted to each curve under Spearman-Brown."""
    if curve is None or not len(curve):
        return dict(r1_score=np.nan, r1_level=np.nan, multiplier=np.nan, estimable=False)
    if curve.level_r.max() < MIN_LEVEL_R:
        # the plain average itself never becomes reliable in these reps, so the ratio would be noise over noise
        return dict(r1_score=np.nan, r1_level=fit_single_rep(curve.reps, curve.level_r), multiplier=np.nan, estimable=False)
    r1s = fit_single_rep(curve.reps, curve.score_r)
    r1l = fit_single_rep(curve.reps, curve.level_r)
    if not (np.isfinite(r1s) and np.isfinite(r1l)) or r1s <= 0 or r1l <= 0:
        return dict(r1_score=r1s, r1_level=r1l, multiplier=np.inf, estimable=True)
    return dict(r1_score=r1s, r1_level=r1l, multiplier=reps_for(r1s) / reps_for(r1l), estimable=True)


def difference_reliability(rel_side, r_sides):
    """Classical reliability of a left-minus-right difference score from each side's reliability and the
    observed correlation between sides."""
    return (rel_side - r_sides) / (1 - r_sides) if r_sides < 1 else np.nan


# ------------------------------------------------------------------ Combine break measures (DB and receiver drills)
def combine_break_features(ct):
    """Per Combine attempt: speed kept through the sharpest break, peak turn rate at that break, peak braking,
    brake-to-go time, top speed. Same definitions as the game measures (no orientation in Combine tracking)."""
    ct, fps = bc.prep_tracking(ct, bc.COMBINE_KEYS)
    K = bc.COMBINE_KEYS
    ct = ct.sort_values(K + ["frameId"]).reset_index(drop=True)
    new = ct[K].ne(ct[K].shift()).any(axis=1)
    pid = new.cumsum()
    s = ct.s.astype(float).clip(0, MAX_SPEED)
    acc = bs.smooth3((s.diff() * fps).where(~new).clip(-bc.ACC_CLIP, bc.ACC_CLIP), pid, "mean")
    turn = bs.smooth3((((ct.dir.diff() + 180) % 360 - 180) * fps).where(~new & (s >= TURN_SPEED_MIN)), pid, "median")
    tabs = turn.abs()
    w = int(round(0.5 * fps))
    s_b, s_a = s.groupby(pid).shift(w), s.groupby(pid).shift(-w)
    peak = tabs.where(s_b > 3).groupby(pid).transform("max")
    at = _first_true((tabs == peak) & peak.notna(), pid)
    f = pd.DataFrame({**{k: ct[k] for k in K}, "keep": (s_a / s_b).where(at), "peak_turn": tabs.where(at),
                      "max_dec": -acc, "b2g": _brake_to_go(acc, pid, fps), "s": s})
    return f.groupby(K).agg(keep=("keep", "max"), peak_turn=("peak_turn", "max"), max_dec=("max_dec", "max"),
                            brake_to_go=("b2g", "max"), top_speed=("s", "max")).reset_index()


def _first_true(mask, pid):
    before = mask.astype(int).groupby(pid).cumsum() - mask.astype(int)
    return mask & (before == 0)


def _brake_to_go(acc, pid, fps, window_sec=2.0):
    pos = acc.groupby(pid).cumcount()
    dmin = acc.groupby(pid).transform("min")
    at_dec = _first_true((acc == dmin) & dmin.notna(), pid)
    pos_dec = pos.where(at_dec).groupby(pid).transform("max")
    acc_w = acc.where((pos > pos_dec) & (pos <= pos_dec + window_sec * fps))
    amax = acc_w.groupby(pid).transform("max")
    pos_acc = pos.where(_first_true((acc_w == amax) & amax.notna(), pid)).groupby(pid).transform("max")
    return ((pos_acc - pos_dec) / fps).where(at_dec)
