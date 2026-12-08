"""
bdb_tstep.py: tracking proxies for how a defensive back breaks out of his backpedal (T-step vs. not).

Tracking has one point per player at 10 frames a second and no foot data, so the foot placement itself is
never observed. What is observed is the body's path through the break. This module measures that path
several ways, so each candidate proxy can be checked for (1) two distinct styles, (2) a repeatable habit,
(3) agreement with film labels, when the team adds them, and (4) a link to knee injuries.

Used by bdb2027_tstep.ipynb. Everything here is plain numpy / pandas / scipy.
"""
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline

DB_POSITIONS = {"CB", "S", "FS", "SS", "DB"}
# Combine drills that start with a backpedal and break out of it
BREAK_DRILLS = {
    "W_DRILL": "W drill",
    "TERYL_AUSTIN_DRILL_1": "Teryl Austin 1",
    "TERYL_AUSTIN_DRILL_2": "Teryl Austin 2",
    "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL": "Backpedal, 90° break",
    "BACK_PEDAL_AND_TRANSITION_45_DEGREE_REACTION": "Backpedal, 45° transition",
}
DT = 0.02                       # resample step (s)

FEATURES = {
    "v_min": "slowest speed at the plant (yd/s)",
    "stop_time": "time under 1 yd/s around the plant (s)",
    "v_in": "speed into the plant (yd/s)",
    "v_out": "peak speed in the 1 s after the plant (yd/s)",
    "turn_angle": "direction change through the break (deg)",
    "turn_time": "time to complete 15–85% of the direction change (s)",
    "peak_yaw": "fastest direction change (deg/s)",
    "min_radius": "tightest radius of the path near the plant (yd)",
    "corner_gap": "how far the path rounds off the corner (yd)",
    "peak_lat": "peak sideways (centripetal) acceleration through the break (yd/s²)",
    "peak_decel": "hardest braking into the plant (yd/s²)",
    "peak_accel": "hardest acceleration out of the plant (yd/s²)",
    "redirect": "change in velocity across the break per second (yd/s²)",
    "counter_drift": "slide away from the break side just before the plant (yd)",
}
# features that describe HOW the break is made, with speed and angle taken out (see style_residuals)
STYLE = ["v_min", "turn_time", "peak_yaw", "min_radius", "corner_gap", "peak_lat", "redirect", "counter_drift"]


def _ang(a):
    return (a + 180) % 360 - 180


def resample(d, smooth=0.02):
    """Smoothing spline through x, y at 10 Hz, resampled at DT. Returns t, x, y, vx, vy, ax, ay."""
    t = (d.t - d.t.iloc[0]).dt.total_seconds().to_numpy()
    keep = np.r_[True, np.diff(t) > 0]
    t, x, y = t[keep], d.x.to_numpy()[keep], d.y.to_numpy()[keep]
    if len(t) < 8:
        return None
    w = np.full(len(t), 1.0)
    sx = UnivariateSpline(t, x, w=w, k=4, s=smooth * len(t))
    sy = UnivariateSpline(t, y, w=w, k=4, s=smooth * len(t))
    tt = np.arange(t[0], t[-1], DT)
    return dict(t=tt, x=sx(tt), y=sy(tt), vx=sx.derivative(1)(tt), vy=sy.derivative(1)(tt),
                ax=sx.derivative(2)(tt), ay=sy.derivative(2)(tt))


def find_breaks(R, max_breaks=3, v_sprint=5.0):
    """Breaks out of a backpedal. Backpedal = moving toward +x, which is how every one of these drills starts
    (players line up facing -x). A break = a speed minimum where the direction of travel then swings more
    than 45° away from +x within 0.5 s. Only the part of the rep before the final sprint is searched."""
    t, vx, vy = R["t"], R["vx"], R["vy"]
    v = np.hypot(vx, vy)
    cosx = vx / np.maximum(v, 1e-6)              # 1 = straight backpedal (+x), -1 = straight downhill
    back = (cosx > 0.7) & (v > 0.8)
    need, hold = int(0.3 / DT), int(0.2 / DT)
    out, run, i = [], 0, 0
    while i < len(t) - hold - 1 and len(out) < max_breaks:
        run = run + 1 if back[i] else 0
        # leaving a backpedal of at least 0.3 s: heading more than 45° off +x and staying off for 0.2 s
        if run >= need and cosx[i + 1] < 0.7 and np.all(cosx[i + 1: i + 1 + hold] < 0.7):
            lo, hi = max(i - int(0.4 / DT), 0), min(i + int(0.3 / DT), len(t))
            k = lo + int(np.argmin(v[lo:hi]))
            if k > int(0.6 / DT) and k < len(t) - int(0.6 / DT):
                out.append(k)
            run = 0
            i += hold
        i += 1
    return out


def find_breaks_w(R, v_sprint=5.0):
    """W drill: the backpedal legs run diagonally, so the breaks are the turning points of the zigzag where the
    player stops moving toward +x (backpedal) and starts moving toward -x (downhill): the local maxima of x.
    The plant = the slowest point within 0.2 s of each."""
    from scipy.signal import find_peaks
    t, x = R["t"], R["x"]
    v = np.hypot(R["vx"], R["vy"])
    fast = np.where((v > v_sprint) & (t > t[0] + 1.0))[0]      # skip spline edge effects at the first frames
    stop = fast[0] if len(fast) else len(t)
    pk, _ = find_peaks(x[: min(stop + int(0.3 / DT), len(x))], prominence=0.4)
    out = []
    for p in pk:
        lo, hi = max(p - int(0.2 / DT), 0), min(p + int(0.2 / DT), len(t))
        k = lo + int(np.argmin(v[lo:hi]))
        if int(0.6 / DT) < k < len(t) - int(0.6 / DT):
            out.append(k)
    return out[:3]


def break_features(R, i):
    t, x, y, vx, vy, ax, ay = (R[k] for k in ["t", "x", "y", "vx", "vy", "ax", "ay"])
    n = len(t)
    v = np.hypot(vx, vy)
    head = np.unwrap(np.arctan2(vy, vx))
    w = lambda a, b: np.arange(max(i + int(a / DT), 0), min(i + int(b / DT), n))
    pre, post, near = w(-0.6, -0.3), w(0.3, 0.6), w(-0.5, 0.5)
    if len(pre) < 5 or len(post) < 5:
        return None
    vin = np.array([vx[pre].mean(), vy[pre].mean()])
    vout = np.array([vx[post].mean(), vy[post].mean()])
    hin, hout = np.arctan2(vin[1], vin[0]), np.arctan2(vout[1], vout[0])
    turn = _ang(np.degrees(hout - hin))
    # heading progress through the break, for the 15-85% turn time
    seg = w(-0.6, 0.6)
    h = np.degrees(head[seg]) - np.degrees(head[seg][0])
    h0, h1 = h[: len(pre)].mean(), h[-len(post):].mean()
    frac = (h - h0) / (h1 - h0) if abs(h1 - h0) > 1 else np.full(len(h), np.nan)
    try:
        t15 = t[seg][np.where(frac >= 0.15)[0][0]]
        t85 = t[seg][np.where(frac >= 0.85)[0][0]]
        turn_time = t85 - t15
    except IndexError:
        turn_time = np.nan
    yaw = np.degrees(np.gradient(head, DT))
    kappa = np.abs(vx * ay - vy * ax) / np.maximum(v, 1e-3) ** 3
    moving = near[v[near] > 0.5]
    radius = 1 / kappa[moving].max() if len(moving) else np.nan
    lat = (v ** 2 * kappa)[near]
    dv = np.gradient(v, DT)
    # corner: where the incoming and outgoing straight lines meet; gap = closest path point to it
    p_in, p_out = np.array([x[pre].mean(), y[pre].mean()]), np.array([x[post].mean(), y[post].mean()])
    d_in, d_out = vin / (np.linalg.norm(vin) + 1e-9), vout / (np.linalg.norm(vout) + 1e-9)
    A = np.array([d_in, -d_out]).T
    try:
        s_ = np.linalg.solve(A, p_out - p_in)
        corner = p_in + s_[0] * d_in
        gap = np.min(np.hypot(x[near] - corner[0], y[near] - corner[1]))
    except np.linalg.LinAlgError:
        gap = np.nan
    stop = near[v[near] < 1.0]
    # counter-drift: before redirecting, does the body slide AWAY from the side it breaks to (as when the plant
    # foot is set outside the body and turned, then pushed off)? Measured perpendicular to the backpedal line,
    # signed so positive = toward the break side; the most negative value in the 0.4 s before the plant.
    perp = np.array([-d_in[1], d_in[0]]) * np.sign(turn)
    rel = np.c_[x[w(-0.4, 0.05)] - x[pre[0]], y[w(-0.4, 0.05)] - y[pre[0]]]
    side = rel @ perp
    stop_ = side.min() if len(side) else np.nan
    return dict(
        counter_drift=-min(stop_, 0.0) if np.isfinite(stop_) else np.nan,
        t_break=t[i], x_break=x[i], y_break=y[i],
        v_min=v[i], stop_time=len(stop) * DT, v_in=np.linalg.norm(vin),
        v_out=v[w(0, 1.0)].max(), turn_angle=abs(turn), turn_time=turn_time,
        peak_yaw=np.abs(yaw[near]).max(), min_radius=radius, corner_gap=gap,
        peak_lat=lat.max(), peak_decel=-dv[w(-0.6, 0)].min(), peak_accel=dv[w(0, 0.6)].max(),
        redirect=np.linalg.norm(vout - vin) / max(t[post].mean() - t[pre].mean(), DT),
        turn_side=np.sign(turn),
    )


def combine_breaks(ct, players):
    """One row per break out of a backpedal, for every DB rep of every break drill."""
    pos = players.set_index("nfl_id").nfl_position
    c = ct[ct.drill_name.isin(BREAK_DRILLS) & ct.nfl_id.map(pos).isin(DB_POSITIONS)].copy()
    c["t"] = pd.to_datetime(c.time)
    rows = []
    for (pid, drill, att), d in c.sort_values("t").groupby(["nfl_id", "drill_name", "attempt"]):
        d = d.reset_index(drop=True)
        R = resample(d)
        if R is None:
            continue
        for k, i in enumerate(find_breaks_w(R) if drill == "W_DRILL" else find_breaks(R)):
            f = break_features(R, i)
            if f:
                rows.append(dict(nfl_id=pid, drill=drill, attempt=att, break_no=k + 1, **f, **raw_features(d, f["t_break"])))
    B = pd.DataFrame(rows)
    B["position"] = B.nfl_id.map(pos)
    return B


def raw_features(d, t_break):
    """The same break read from the device's own speed, acceleration and direction columns (no smoothing)."""
    ts_ = (d.t - d.t.iloc[0]).dt.total_seconds()
    win = d[(ts_ > t_break - 0.4) & (ts_ < t_break + 0.4)]
    if len(win) < 5:
        return dict(s_min_raw=np.nan, a_at_min_raw=np.nan, a_max_raw=np.nan, dir_rate_raw=np.nan)
    turn = np.abs(_ang(np.diff(win.dir.to_numpy()))) / 0.1
    return dict(s_min_raw=win.s.min(), a_at_min_raw=win.a.to_numpy()[np.argmin(win.s.to_numpy())],
                a_max_raw=win.a.max(), dir_rate_raw=turn.max())


def style_residuals(B, cols=STYLE):
    """Each style measure with the break's own speed and angle taken out (within drill x break number), then
    z-scored. What is left is how the break was made, not how fast or how sharp the drill asked it to be."""
    out = B.copy()
    for c in cols:
        out[c + "_z"] = np.nan
        for _, g in B.groupby(["drill", "break_no"]):
            ok = g[[c, "v_in", "turn_angle"]].notna().all(axis=1)
            if ok.sum() < 15:
                continue
            X = np.c_[np.ones(ok.sum()), g.loc[ok, "v_in"], g.loc[ok, "turn_angle"]]
            beta, *_ = np.linalg.lstsq(X, g.loc[ok, c].to_numpy(), rcond=None)
            r = g.loc[ok, c].to_numpy() - X @ beta
            out.loc[g.index[ok], c + "_z"] = (r - r.mean()) / (r.std() + 1e-9)
    return out


# ------------------------------------------------------------------ game tracking
def game_breaks(trk, db_ids, fps=10):
    """Breaks out of a backpedal in games. Here facing is known: a backpedal frame has the player facing more
    than 120° away from his direction of travel. A break = backpedal for at least 0.4 s, then within 1 s the
    player is moving the way he faces (gap under 60°). Adds how the body turns through the break."""
    t = trk[trk.nfl_id.isin(db_ids)].copy()
    t["t"] = pd.to_datetime(t.time)
    t = t.sort_values(["game_id", "play_id", "nfl_id", "t"])
    rows = []
    for (g, p, pid), d in t.groupby(["game_id", "play_id", "nfl_id"]):
        if len(d) < 15:
            continue
        o, dr, s = d.o.to_numpy(), d.dir.to_numpy(), d.s.to_numpy()
        gap = np.abs(_ang(o - dr))
        back = (gap > 120) & (s > 1.0)
        run = 0
        for i in range(len(d)):
            run = run + 1 if back[i] else 0
            if run >= int(0.4 * fps) and i + 1 < len(d) and not back[i + 1]:
                j_end = min(i + fps, len(d) - 1)
                fwd = np.where((gap[i + 1: j_end + 1] < 60) & (s[i + 1: j_end + 1] > 1.0))[0]
                if len(fwd):
                    j = i + 1 + fwd[0]
                    dd = d.iloc[max(i - 10, 0): min(j + 12, len(d))]
                    R = resample(dd.reset_index(drop=True))
                    if R is not None:
                        v = np.hypot(R["vx"], R["vy"])
                        lo = int((i - max(i - 10, 0)) * 0.1 / DT)
                        k = lo + int(np.argmin(v[lo: lo + int(1.2 / DT)])) if lo < len(v) - 5 else None
                        f = break_features(R, k) if k is not None else None
                        if f:
                            # how the body turns: total change in facing across the break, and whether the hips/
                            # shoulders open before the direction of travel changes (lead > 0) or after
                            oo = np.unwrap(np.radians(o[max(i - 5, 0): j + 6]))
                            ddr = np.unwrap(np.radians(dr[max(i - 5, 0): j + 6]))
                            o_turn = abs(np.degrees(oo[-1] - oo[0]))
                            def t_half(a):
                                a = np.degrees(a - a[0])
                                tot = a[-1]
                                if abs(tot) < 20:
                                    return np.nan
                                return np.argmax(np.abs(a) >= abs(tot) / 2) / fps
                            rows.append(dict(game_id=g, play_id=p, nfl_id=pid, frame=i,
                                             backpedal_s=run / fps, o_turn=o_turn,
                                             o_lead=t_half(ddr) - t_half(oo), **f))
                    run = 0
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ outcomes
def knee_outcomes(players, injuries, id_map, last_season=2025):
    """Per DB: any knee listing on an NFL injury report (game or practice), any lower-body listing, a control
    listing (illness, upper body), and NFL seasons of follow-up in the data."""
    inj = injuries.merge(id_map[["gsis_id", "nfl_id"]], on="gsis_id")
    txt = (inj.report_primary_injury.fillna("") + " " + inj.practice_primary_injury.fillna("")).str.lower()
    lower = "knee|acl|mcl|meniscus|patella|ankle|hamstring|calf|groin|quad|hip|foot|toe|achilles|heel|shin|thigh|leg"
    upper = "illness|shoulder|hand|wrist|finger|thumb|elbow|chest|pectoral|rib|back|neck|head|concussion"
    out = players[["nfl_id", "display_name", "draft_year", "nfl_position", "draft_round"]].copy()
    after = inj.season >= inj.nfl_id.map(players.set_index("nfl_id").draft_year)
    for name, pat in [("knee", "knee|acl|mcl|meniscus|patella"), ("lower_body", lower), ("control", upper)]:
        ids = set(inj[after & txt.str.contains(pat)].nfl_id)
        out[name] = out.nfl_id.isin(ids)
    ko = inj[after & txt.str.contains("knee|acl|mcl|meniscus|patella") & (inj.report_status == "Out")]
    out["knee_out"] = out.nfl_id.isin(set(ko.nfl_id))
    out["seasons"] = (last_season - out.draft_year + 1).clip(lower=1)
    return out


# ------------------------------------------------------------------ statistics helpers
def split_half(df, id_col, col, n=200, seed=0):
    """Split-half reliability of a player's average: shuffle each player's breaks once, alternate them into two
    halves, correlate the half-averages across players, repeat. Returns (r for half the breaks, Spearman-Brown
    for all of them). Negative r means players barely differ on this measure: treat as zero."""
    rng = np.random.default_rng(seed)
    d = df[[id_col, col]].dropna()
    d = d[d.groupby(id_col)[col].transform("size") >= 6]
    if d[id_col].nunique() < 10:
        return np.nan, np.nan
    rs = []
    for _ in range(n):
        g = d.sample(frac=1, random_state=int(rng.integers(1e9)))
        g = g.assign(half=g.groupby(id_col).cumcount() % 2)
        h = g.groupby([id_col, "half"])[col].mean().unstack()
        rs.append(h[0].corr(h[1]))
    r = float(np.mean(rs))
    return r, (2 * r / (1 + r) if r > 0 else 0.0)


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    po = (a == b).mean()
    pe = sum((a == k).mean() * (b == k).mean() for k in np.unique(np.r_[a, b]))
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def logit_or(D, y, x, covars):
    """Odds ratio per SD of x for outcome y, adjusted for covars. Returns dict or None."""
    import statsmodels.api as sm
    d = D[[y, x] + covars].dropna()
    if d[y].sum() < 3 or len(d) < 20:
        return None
    X = sm.add_constant(pd.concat([(d[x] - d[x].mean()) / d[x].std(), d[covars]], axis=1).astype(float))
    try:
        m = sm.Logit(d[y].astype(float), X).fit(disp=0)
    except Exception:
        return None
    lo, hi = m.conf_int().loc[x]
    return dict(n=len(d), events=int(d[y].sum()), odds_ratio=np.exp(m.params[x]), lo=np.exp(lo), hi=np.exp(hi), p=m.pvalues[x])


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = pd.notna(y) & pd.notna(s)
    y, s = np.asarray(y)[ok].astype(int), np.asarray(s)[ok]
    return roc_auc_score(y, s) if len(np.unique(y)) == 2 else np.nan


def boot_auc(y, s, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        vals.append(auc(y[i], s[i]))
    vals = np.array(vals)
    return np.nanpercentile(vals, [2.5, 97.5])
