"""
bdb_breaks.py: wide vs. tight breaks for defensive backs, in Combine drills and in games.

A break = a speed minimum where the direction of travel changes by at least 45°. "Wide" means the path
through the break has a large radius and rounds off the corner; "tight" means a small radius that cuts the
corner. Both are measured after taking out the break's own entry speed and turn angle (faster and shallower
breaks are naturally wider), so wideness describes how the player breaks, not what the play asked for.

Builds on bdb_tstep.py (resampling and per-break measures). Used by bdb2027_breaks.ipynb.
"""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

import bdb_tstep as ts

MIN_TURN = 45.0           # degrees of direction change for a break
MIN_ENTRY = 1.5           # yd/s moving into the break
DT = ts.DT

DB_DRILLS = {
    "W_DRILL": "W drill", "TERYL_AUSTIN_DRILL_1": "Teryl Austin 1", "TERYL_AUSTIN_DRILL_2": "Teryl Austin 2",
    "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL": "Backpedal, 90° break",
    "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION": "Backpedal, 45° transition", "BOX_DRILL": "Box drill",
    "GAUNTLET_DRILL": "Gauntlet", "LINE_DRILL": "Line drill", "LINE": "Line", "SHORT_SHUTTLE": "Short shuttle",
    "THREE_CONE_DRILL": "Three-cone", "FORTY_YARD_DASH": "Forty",
}


def all_breaks(R, min_turn=MIN_TURN, min_entry=MIN_ENTRY):
    """Every place the direction of travel swings by at least min_turn degrees within about a second.
    Found from peaks in turning rate, not from speed dips, so rounded breaks taken without slowing down
    (the wide ones) are found as readily as sharp plant-and-drive ones. The break point is the slowest
    moment within 0.2 s of the turning peak."""
    v = np.hypot(R["vx"], R["vy"])
    head = np.unwrap(np.arctan2(R["vy"], R["vx"]))
    yaw = np.abs(np.degrees(np.gradient(head, DT)))
    yaw = np.where(v > 0.5, yaw, 0)                      # direction is meaningless when nearly stopped
    k = int(0.1 / DT)
    yaw_s = np.convolve(yaw, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    pk, _ = find_peaks(yaw_s, height=60, distance=int(0.5 / DT))
    out = []
    for p in pk:
        lo, hi = max(p - int(0.2 / DT), 0), min(p + int(0.2 / DT), len(v))
        i = lo + int(np.argmin(v[lo:hi]))
        pre = np.arange(max(i - int(0.6 / DT), 0), max(i - int(0.3 / DT), 0))
        post = np.arange(min(i + int(0.3 / DT), len(v)), min(i + int(0.6 / DT), len(v)))
        if len(pre) < 5 or len(post) < 5 or i < int(0.6 / DT) or i > len(v) - int(1.0 / DT):
            continue
        hin = np.arctan2(R["vy"][pre].mean(), R["vx"][pre].mean())
        hout = np.arctan2(R["vy"][post].mean(), R["vx"][post].mean())
        turn = abs(ts._ang(np.degrees(hout - hin)))
        if turn >= min_turn and v[pre].mean() >= min_entry and (not out or i - out[-1] > int(0.5 / DT)):
            out.append(i)
    return out


# ------------------------------------------------------------------ Combine
def combine_all_breaks(ct, players, drills=DB_DRILLS):
    pos = players.set_index("nfl_id").nfl_position
    c = ct[ct.drill_name.isin(drills) & ct.nfl_id.map(pos).isin(ts.DB_POSITIONS)].copy()
    c["t"] = pd.to_datetime(c.time)
    rows = []
    for (pid, drill, att), d in c.sort_values("t").groupby(["nfl_id", "drill_name", "attempt"]):
        d = d.reset_index(drop=True)
        R = ts.resample(d)
        if R is None:
            continue
        for k, i in enumerate(all_breaks(R)):
            f = ts.break_features(R, i)
            if f:
                rows.append(dict(nfl_id=pid, drill=drill, attempt=att, break_no=k + 1, **f))
    B = pd.DataFrame(rows)
    B["drill_label"] = B.drill.map(drills)
    return B


def wideness(B, group_cols, cols=("min_radius", "corner_gap"), quad=True):
    """Residual of log radius and corner gap after entry speed, turn angle and turn angle squared (within each
    group), z-scored; 'wide' = their average. Positive = wider and rounder than expected for that break."""
    out = B.copy()
    for c in cols:
        out[c + "_w"] = np.nan
        y_all = np.log(out[c].clip(lower=0.02)) if c == "min_radius" else out[c]
        for _, g in (out.groupby(group_cols) if group_cols else [(None, out)]):
            ok = g[["v_in", "turn_angle"]].notna().all(axis=1) & y_all.loc[g.index].notna()
            if ok.sum() < 30:
                continue
            ta = g.loc[ok, "turn_angle"].to_numpy()
            X = np.c_[np.ones(ok.sum()), g.loc[ok, "v_in"], ta, ta ** 2] if quad else np.c_[np.ones(ok.sum()), g.loc[ok, "v_in"], ta]
            y = y_all.loc[g.index[ok]].to_numpy()
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            r = y - X @ beta
            out.loc[g.index[ok], c + "_w"] = (r - r.mean()) / (r.std() + 1e-9)
    out["wide"] = out[[c + "_w" for c in cols]].mean(axis=1, skipna=False)
    return out


def drill_survey(B, ref="W_DRILL"):
    """Per drill: how many breaks, how sharp, how fast, whether wideness repeats within a rep, and whether a
    player's wideness in this drill agrees with his W-drill wideness."""
    rows = []
    P = B.groupby(["nfl_id", "drill"]).wide.mean().unstack()
    for d, g in B.groupby("drill"):
        reps = g.groupby(["nfl_id", "attempt"])
        # within-rep repeatability: same player, same rep, break k vs. break k+1 (each position pair with 30+ reps)
        wide = g.pivot_table(index=["nfl_id", "attempt"], columns="break_no", values="wide")
        pr = {(a, b): wide[[a, b]].dropna().pipe(lambda m: m[a].corr(m[b], method="spearman"))
              for a in wide.columns for b in wide.columns if b > a and wide[[a, b]].dropna().shape[0] >= 30}
        within = np.median(list(pr.values())) if pr else np.nan
        pairs = "; ".join(f"{a}v{b} {r:.2f}" for (a, b), r in pr.items())
        both = P[[d, ref]].dropna() if (d != ref and ref in P) else pd.DataFrame()
        rows.append(dict(drill=d, drill_label=DB_DRILLS.get(d, d), players=g.nfl_id.nunique(),
                         breaks_per_rep=reps.size().median(), break_pairs=pairs if pr else "", median_turn=g.turn_angle.median(),
                         median_entry_speed=g.v_in.median(), within_rep_r=within,
                         vs_w_drill_r=both[d].corr(both[ref], method="spearman") if len(both) >= 30 else np.nan,
                         vs_w_drill_n=len(both)))
    return pd.DataFrame(rows).sort_values("players", ascending=False)


# ------------------------------------------------------------------ games
def game_all_breaks(trk, ids, min_frames=15):
    """Every break by the given players in games, with how the player entered it (from facing vs. travel):
    backpedal (facing > 120° from travel), forward (< 60°) or side (between)."""
    t = trk[trk.nfl_id.isin(ids)].copy()
    t["t"] = pd.to_datetime(t.time)
    rows = []
    for (g, p, pid), d in t.sort_values("t").groupby(["game_id", "play_id", "nfl_id"]):
        if len(d) < min_frames:
            continue
        d = d.reset_index(drop=True)
        R = ts.resample(d)
        if R is None:
            continue
        tt = (d.t - d.t.iloc[0]).dt.total_seconds().to_numpy()
        gap = np.abs(ts._ang(d.o.to_numpy() - d.dir.to_numpy()))
        for i in all_breaks(R):
            f = ts.break_features(R, i)
            if not f:
                continue
            tb = R["t"][i]
            pre = (tt > tb - 0.6) & (tt < tb - 0.2)
            gp = np.nanmean(gap[pre]) if pre.any() else np.nan
            entry = "backpedal" if gp > 120 else ("forward" if gp < 60 else "side")
            rows.append(dict(game_id=g, play_id=p, nfl_id=pid, entry=entry, facing_gap=gp, **f))
    return pd.DataFrame(rows)


def game_level(GB, min_breaks=4, tight_q=0.2, min_entry_breaks=3):
    """Per player-game: how many breaks and how wide they were, overall and by entry. Tight / wide = the
    tightest / widest `tight_q` share of all breaks in the data (default a fifth). A game's medians need
    `min_breaks` breaks (`min_entry_breaks` for the backpedal / forward medians)."""
    GB = GB.copy()
    lo, hi = GB.wide.quantile([tight_q, 1 - tight_q])
    GB["tight"] = GB.wide < lo
    GB["wide_flag"] = GB.wide > hi
    GB["fast"] = GB.v_in >= 4.0
    keys = ["nfl_id", "game_id"]
    g = GB.groupby(keys)
    out = pd.DataFrame({
        "n_breaks": g.size(),
        "wide_med": g.wide.median(),
        "radius_med": g.min_radius_w.median(),
        "gap_med": g.corner_gap_w.median(),
        "wide_sd": g.wide.std(),
        "share_tight": g.tight.mean(),
        "share_wide": g.wide_flag.mean(),
        "lat_med": g.peak_lat.median(),
        "tight_fast": GB.assign(tf=GB.tight & GB.fast).groupby(keys).tf.sum(),
    })
    for e in ["backpedal", "forward"]:
        s = GB[GB.entry == e].groupby(keys)
        out[f"wide_{e[:2]}"] = s.wide.median()
        out[f"n_{e[:2]}"] = s.size()
    for c in ["wide_med", "radius_med", "gap_med", "wide_sd", "share_tight", "share_wide", "lat_med"]:
        out[c] = out[c].where(out.n_breaks >= min_breaks)
    for e in ["ba", "fo"]:
        out[f"wide_{e}"] = out[f"wide_{e}"].where(out[f"n_{e}"].fillna(0) >= min_entry_breaks)
    return out.reset_index()


SHAPE = ["wide_med", "wide_ba", "wide_fo", "radius_med", "gap_med", "wide_sd", "share_tight", "share_wide", "lat_med"]
COUNT = ["tight_fast_pp", "tight_pp", "wide_pp", "n_breaks_pp"]


def game_table(F, GB, **kw):
    """The family's player-game table with the break measures added (per-play counts included)."""
    GL = game_level(GB, **kw).rename(columns={"nfl_id": "nflId", "game_id": "gameId"})
    gl = F["gl"].merge(GL, on=["nflId", "gameId"], how="left")
    gl["tight_fast_pp"] = gl.tight_fast / gl.n_plays
    gl["n_breaks_pp"] = gl.n_breaks / gl.n_plays
    gl["tight_pp"] = gl.share_tight * gl.n_breaks / gl.n_plays
    gl["wide_pp"] = gl.share_wide * gl.n_breaks / gl.n_plays
    return gl


def make_signals(use, ratio):
    """Readings from a player's earlier games: _chg / _l2 / _lvl for shape measures, _m1 / _acwr for counts."""
    def signals_from(prev):
        o = {}
        base, m1, l2 = prev.iloc[:-2], prev.iloc[-1], prev.iloc[-2:]
        for c in SHAPE:
            if c in use:
                bm = base[c].median()
                o[f"{c}_chg"] = m1[c] - bm if np.isfinite(m1[c]) and np.isfinite(bm) else np.nan
                lm = l2[c].mean()
                o[f"{c}_l2"] = lm - bm if np.isfinite(lm) and np.isfinite(bm) else np.nan
                o[f"{c}_lvl"] = prev[c].median()
                o[f"{c}_ngames"] = int(prev[c].notna().sum())
        for c in COUNT:
            if c in use:
                o[f"{c}_m1"] = ratio(m1[c], base[c].median(), smooth=0.01)
                o[f"{c}_acwr"] = ratio(l2[c].mean(), base[c].mean(), smooth=0.01)
        o["breaks_so_far"] = float(prev.n_breaks.sum())
        return o
    return signals_from


def player_weeks(F, GB, bs, min_cover=0.65, **kw):
    """Player-weeks (bdb_sweep rules) with break signals and a knee label. `bs` = the bdb_sweep module."""
    gl = game_table(F, GB, **kw)
    use = {c for c in SHAPE + COUNT if gl[c].notna().mean() >= min_cover}
    R = bs.player_weeks(F, gl, make_signals(use, bs.ratio), bs.listings(F["T"]))
    if len(R):
        knee = R.injury_part.fillna("").str.contains("knee")
        R["label_knee"] = np.where(R.label_list.isna() | ((R.label_list == 1) & ~knee), np.nan, R.label_list)
    return R


def glm_fit(d, sig, label, covars, interact=None):
    """Binomial GLM, player-clustered SEs. Signal and covariates z-scored (0/1 columns left as is). With
    `interact` (a 0/1 column), also returns the signal x interact term."""
    import statsmodels.api as sm
    cols = [sig] + covars + ([interact] if interact and interact not in covars else [])
    d = d.dropna(subset=cols + [label])
    d = d[np.isfinite(d[sig].astype(float))]
    if d[label].sum() < 3:
        return None
    X = d[cols].astype(float).copy()
    for c in X:
        if X[c].nunique() > 2:
            X[c] = (X[c] - X[c].mean()) / X[c].std()
    if interact:
        X["inter"] = X[sig] * X[interact]
    X = sm.add_constant(X.loc[:, X.std() > 0], has_constant="add")
    if sig not in X:
        return None
    try:
        m = sm.GLM(d[label].astype(float), X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": d.nflId.to_numpy()}, maxiter=100)
    except Exception:
        return None
    if not np.isfinite(m.params[sig]) or abs(m.params[sig]) > 10:
        return None
    out = dict(effect=np.exp(m.params[sig]), p=m.pvalues[sig], n=len(d), events=int(d[label].sum()))
    if interact and "inter" in m.params:
        out.update(inter_effect=np.exp(m.params["inter"]), inter_p=m.pvalues["inter"])
    return out


def gee_fit(d, sig, label, covars):
    """Same model as glm_fit but GEE with an exchangeable within-player correlation."""
    import statsmodels.api as sm
    d = d.dropna(subset=[sig, label] + covars).sort_values("nflId")
    if d[label].sum() < 3:
        return None
    X = d[[sig] + covars].astype(float).copy()
    for c in X:
        if X[c].nunique() > 2:
            X[c] = (X[c] - X[c].mean()) / X[c].std()
    X = sm.add_constant(X.loc[:, X.std() > 0], has_constant="add")
    try:
        m = sm.GEE(d[label].astype(float), X, groups=d.nflId.to_numpy(), family=sm.families.Binomial(),
                   cov_struct=sm.cov_struct.Exchangeable()).fit(maxiter=100)
    except Exception:
        return None
    return dict(effect=np.exp(m.params[sig]), p=m.pvalues[sig], n=len(d), events=int(d[label].sum()))


# ------------------------------------------------------------------ case studies
def player_tracking(data_dir, nfl_ids, seasons=None):
    """All tracking frames for a few players (reads each game file in chunks)."""
    from pathlib import Path
    out = []
    for f in sorted(Path(data_dir).glob("game_tracking_*.csv")):
        if seasons and not any(str(s) in f.stem for s in seasons):
            continue
        for ch in pd.read_csv(f, chunksize=2_000_000):
            out.append(ch[ch.nfl_id.isin(nfl_ids)])
    t = pd.concat(out) if out else pd.DataFrame()
    if len(t):
        t["t"] = pd.to_datetime(t.time)
    return t


def break_paths(trk, breaks, half=0.6):
    """Path through each break, re-centred on the break point and rotated so the player enters moving straight
    up (+y) and turns to the right. Returns a list of (x, y, wide) arrays, one per break."""
    out = []
    plays = {k: d.sort_values("t") for k, d in trk.groupby(["game_id", "play_id", "nfl_id"])}
    for b in breaks.itertuples():
        d = plays.get((b.game_id, b.play_id, b.nfl_id))
        if d is None:
            continue
        tt = (d.t - d.t.iloc[0]).dt.total_seconds().to_numpy()
        m = (tt >= b.t_break - half) & (tt <= b.t_break + half)
        if m.sum() < 6:
            continue
        x, y = d.x.to_numpy()[m] - b.x_break, d.y.to_numpy()[m] - b.y_break
        pre = tt[m] < b.t_break - 0.2
        if pre.sum() < 2:
            continue
        hx, hy = -x[pre].mean(), -y[pre].mean()                 # direction from the entry points to the break
        ang = np.arctan2(hy, hx)
        rot = np.pi / 2 - ang
        xr = x * np.cos(rot) - y * np.sin(rot)
        yr = x * np.sin(rot) + y * np.cos(rot)
        if xr[-1] < 0:                                           # mirror so every break turns right
            xr = -xr
        out.append((xr, yr, b.wide))
    return out
