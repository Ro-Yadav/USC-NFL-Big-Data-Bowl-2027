"""
bdb_sweep.py: shared machinery for the in-season injury signal sweeps (Ben_EDA/).

Injury labels from the injury report, player-week building, the primary test, the seven checks, false-discovery
control and tiers. The sweep notebooks import this so every sweep is tested the same way.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.conditional_models import ConditionalLogit

import bdb_core as bc

SEED, N_BOOT, FDR_Q = 0, 200, 0.10
PLACEBO_SHIFTS = [3, 5]
MIN_PRIOR_GAMES = 4
MIN_EVENTS_TIER = 10
EARLY_EXIT = 0.75
LISTING_CLEAR_WEEKS = 2
ADJUST = ["games_so_far", "plays_m1"]
JOINT = "ankle|knee|foot|toe|achilles|heel"
LOWER_BODY = bc.SOFT_TISSUE + "|ankle|knee|foot|toe|achilles|heel|hip|groin|leg|shin|pelvis|glute"
READINGS = ("_m1", "_l2", "_trend", "_acwr", "_chg", "_lvl")
GATES = {"gate_fdr": "FDR", "gate_bootstrap": "bootstrap", "gate_seasons": "seasons", "gate_placebo": "placebo",
         "gate_lead": "lead time", "gate_cross": "cross-outcome", "gate_within": "within-player"}
G5 = ["gate_seasons", "gate_placebo", "gate_lead", "gate_cross", "gate_within"]
TIER_ORDER = {"Verified": 0, "Near-verified": 1, "Supported": 2, "Exploratory": 3, "null": 4}


# ------------------------------------------------------------------ small helpers
def ratio(x, base, smooth=0.0):
    return (x + smooth) / (base + smooth) if np.isfinite(x) and np.isfinite(base) and (base + smooth) > 0 else np.nan


def trend(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return np.polyfit(np.arange(len(v))[ok], v[ok], 1)[0] if ok.sum() >= MIN_PRIOR_GAMES else np.nan


def smooth3(x, pid, how="mean"):
    a, c = x.groupby(pid).shift(1).to_numpy(), x.groupby(pid).shift(-1).to_numpy()
    st = np.vstack([a, x.to_numpy(), c])
    return pd.Series(np.nanmean(st, axis=0) if how == "mean" else np.nanmedian(st, axis=0), index=x.index)


def group_slope(df, x, y, keys, min_n):
    d = df[keys + [x, y]].dropna().copy()
    d["xy"], d["xx"] = d[x] * d[y], d[x] ** 2
    g = d.groupby(keys)
    n, sx, sy, sxx, sxy = g.size(), g[x].sum(), g[y].sum(), g.xx.sum(), g.xy.sum()
    den = n * sxx - sx ** 2
    slope = ((n * sxy - sx * sy) / den).where((n >= min_n) & (den > 0))
    return slope, (sy - slope * sx) / n, n


def angle_diff(a, b):
    return np.abs(((a - b) + 180) % 360 - 180)


# ------------------------------------------------------------------ injury labels
def listings(T):
    """New-listing candidates: on the report (game status or limited/no practice) with a football injury."""
    inj = T["injuries"]
    inj = inj[inj.game_type == "REG"].copy()
    part = inj.get("report_primary_injury")
    if "practice_primary_injury" in inj.columns:
        part = part.fillna(inj.practice_primary_injury) if part is not None else inj.practice_primary_injury
    inj["part"] = part.astype(str).str.lower()
    status = inj.report_status.astype(str).isin(["Out", "Doubtful", "Questionable"])
    if "practice_status" in inj.columns:
        status |= inj.practice_status.astype(str).str.contains("Did Not|Limited", case=False)
    inj = inj[status & ~inj["part"].isin(["nan", "none", ""]) & ~inj["part"].str.contains(bc.EXCLUDE_INJURY)]
    inj = inj.merge(T["id_map"][["gsis_id", "nflId"]], on="gsis_id")
    inj["nflId"] = inj.nflId.astype(int)
    return inj.sort_values("part").drop_duplicates(["season", "nflId", "week"])[["season", "nflId", "week", "part"]]


def player_weeks(F, gl, signals_from, listing):
    """One row per player-week (week 5+, steady usage, until the first snap onset) with labels and signals.
    `signals_from(prev)` returns a dict of signals from the player's earlier games; it is also called on
    prev without the last game, stored as `<signal>__lead`."""
    spec, T = F["spec"], F["T"]
    grid = F["grid"].merge(T["id_map"][["pfr_id", "nflId"]], left_on="pfr_player_id", right_on="pfr_id")
    team_weeks = grid.groupby(["season", "nflId"]).week.apply(lambda w: sorted(set(w))).to_dict()
    conf = {(r.season, int(r.nflId)): r.onset_week for r in F["inj"].itertuples()}
    first_any = F["onsets"].dropna(subset=["nflId"]).groupby(["season", "nflId"]).onset_week.min().to_dict()
    listed = listing.groupby(["season", "nflId"]).week.apply(set).to_dict()
    part = {(r.season, r.nflId, r.week): r.part for r in listing.itertuples()}
    pos_of = T["players"].set_index("nflId").position
    rows = []
    for (nid, season), g in gl.groupby(["nflId", "season"]):
        nid = int(nid)
        if F["base_usage"].get((season, nid), 0) < spec["min_pct"]:
            continue
        g = g.sort_values("week")
        stop, on, lw = first_any.get((season, nid), 99), conf.get((season, nid)), listed.get((season, nid), set())
        for w in team_weeks.get((season, nid), []):
            if w > stop:
                break
            prev = g[g.week < w]
            if len(prev) < MIN_PRIOR_GAMES:
                continue
            r = dict(nflId=nid, season=season, week=w, position=pos_of.get(nid), games_so_far=len(prev),
                     plays_m1=ratio(prev.iloc[-1].n_plays, prev.iloc[:-2].n_plays.median()))
            r["label_onset"] = np.nan if (w == stop and on != w) else float(on == w)
            recent = any((w - k) in lw for k in range(1, LISTING_CLEAR_WEEKS + 1))
            is_new = (w in lw) and not recent
            p = part.get((season, nid, w), "") if is_new else ""
            r["label_list"] = np.nan if recent else float(is_new)
            for name, rx in [("label_lower", LOWER_BODY), ("label_soft", bc.SOFT_TISSUE), ("label_joint", JOINT)]:
                r[name] = np.nan if np.isnan(r["label_list"]) or (is_new and not pd.Series([p]).str.contains(rx).iloc[0]) else float(is_new)
            r["injury_part"] = p or None
            r.update(signals_from(prev))
            if len(prev) > MIN_PRIOR_GAMES:
                r.update({f"{k}__lead": v for k, v in signals_from(prev.iloc[:-1]).items()})
            rows.append(r)
    R = pd.DataFrame(rows)
    R["group"] = spec["label"]
    return R


# ------------------------------------------------------------------ tests and checks
def is_flag(sig):
    return sig.startswith("signature") or sig.endswith("_flag")


def design(d, sig, pooled):
    cols = [sig] + [c for c in ADJUST if d[c].astype(float).std() > 0]
    X = d[cols].astype(float).copy()
    for c in cols:
        if not is_flag(c):
            X[c] = (X[c] - X[c].mean()) / X[c].std()
    if pooled:
        X = X.join(pd.get_dummies(d.group, prefix="grp", drop_first=True).astype(float))
    return sm.add_constant(X, has_constant="add")


def fit(R, sig, label, pooled):
    if sig not in R:
        return None
    d = R.dropna(subset=[sig, label] + ADJUST)
    d = d[np.isfinite(d[sig].astype(float))]
    if d[label].sum() < 3 or d[sig].nunique() < 2:
        return None
    try:
        m = sm.GLM(d[label].astype(float), design(d, sig, pooled), family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": d.nflId.to_numpy()}, maxiter=100)
    except Exception:
        return None
    if not np.isfinite(m.params[sig]) or abs(m.params[sig]) > 10 or not np.isfinite(m.bse[sig]):
        return None
    return dict(coef=m.params[sig], p=m.pvalues[sig], n=len(d), events=int(d[label].sum()))


def boot_ci(R, sig, label, pooled, n_boot=N_BOOT):
    rng = np.random.default_rng(SEED)
    R = R.reset_index(drop=True)
    idx = {p: g.to_numpy() for p, g in R.groupby("nflId").groups.items()}
    players = np.array(list(idx))
    coefs = []
    for _ in range(n_boot):
        pick = rng.choice(players, len(players), replace=True)
        rows = np.concatenate([idx[p] for p in pick])
        d = R.iloc[rows].reset_index(drop=True).assign(nflId=np.repeat(np.arange(len(pick)), [len(idx[p]) for p in pick]))
        f = fit(d, sig, label, pooled)
        if f:
            coefs.append(f["coef"])
    return np.percentile(coefs, [2.5, 97.5]) if len(coefs) >= n_boot * 0.5 else (np.nan, np.nan)


def placebo(R, shift, label):
    ev = R[R[label] == 1].groupby(["nflId", "season"]).week.min().rename("real")
    d = R.join(ev, on=["nflId", "season"])
    d = d[d.real.isna() | (d.week < d.real)].copy()
    d[label] = np.where(d[label].isna(), np.nan, (d.real.notna() & (d.week == d.real - shift)).astype(float))
    return d.drop(columns="real")


def within_player(R, sig, label):
    d = R.dropna(subset=[sig, label, "plays_m1"]).copy()
    d["ps"] = d.nflId.astype(str) + "_" + d.season.astype(str)
    d = d[(d.groupby("ps")[label].transform("max") == 1) & (d.groupby("ps")[sig].transform("nunique") > 1)]
    if d[label].sum() < 3:
        return np.nan, np.nan
    # games_so_far is left out: each injured player-season ends at its injury week, so it would separate perfectly
    X = d[[sig] + (["plays_m1"] if d.plays_m1.std() > 0 else [])].astype(float)
    if not is_flag(sig):
        X[sig] = (X[sig] - R[sig].mean()) / R[sig].std()
    try:
        m = ConditionalLogit(d[label].astype(float), X, groups=d.ps).fit(disp=0)
        return np.exp(m.params[sig]), m.pvalues[sig]
    except Exception:
        return np.nan, np.nan


def evaluate(R, sig, label, cross, pooled):
    """Primary test plus the checks. Checks run only when p < 0.10: above that no tier is reachable
    (all need p < 0.05, and a q-value can't be below its p-value), so tiers are identical and it runs faster."""
    f = fit(R, sig, label, pooled)
    if f is None:
        return None
    sgn = np.sign(f["coef"])
    o = dict(signal=sig, effect=np.exp(f["coef"]), coef=f["coef"], p=f["p"], n=f["n"], events=f["events"])
    if f["p"] >= 0.10:
        o.update(boot_lo=np.nan, boot_hi=np.nan, placebo="not run (p >= 0.10)", lead_effect=np.nan, lead_p=np.nan,
                 cross_effect=np.nan, within_effect=np.nan, within_p=np.nan, checks_run=False,
                 **{g: False for g in ["gate_bootstrap", "gate_seasons", "gate_placebo", "gate_lead", "gate_cross", "gate_within"]})
        return o
    o["checks_run"] = True
    lo, hi = boot_ci(R, sig, label, pooled)
    o["boot_lo"], o["boot_hi"] = np.exp(lo), np.exp(hi)
    o["gate_bootstrap"] = bool(np.isfinite(lo) and (lo > 0 or hi < 0))
    signs = [np.sign(x["coef"]) for _, g in R.groupby("season") for x in [fit(g, sig, label, pooled)] if x and x["events"] >= 3]
    o["gate_seasons"] = bool(len(signs) >= 2 and all(s == sgn for s in signs))
    pl = [x for x in (fit(placebo(R, s, label), sig, label, pooled) for s in PLACEBO_SHIFTS) if x]
    o["placebo"] = ", ".join(f"{np.exp(x['coef']):.2f} (p={x['p']:.2f})" for x in pl) or "n/a"
    o["gate_placebo"] = np.nan if sig.endswith("_lvl") else bool(pl and all(x["p"] > 0.10 and abs(x["coef"]) < abs(f["coef"]) for x in pl))
    fl = fit(R, sig + "__lead", label, pooled)
    o["lead_effect"], o["lead_p"] = (np.exp(fl["coef"]), fl["p"]) if fl else (np.nan, np.nan)
    o["gate_lead"] = bool(fl and np.sign(fl["coef"]) == sgn)
    fc = fit(R, sig, cross, pooled)
    o["cross_effect"] = np.exp(fc["coef"]) if fc else np.nan
    o["gate_cross"] = bool(fc and np.sign(fc["coef"]) == sgn)
    we, wp = within_player(R, sig, label)
    o["within_effect"], o["within_p"] = we, wp
    o["gate_within"] = bool(np.isfinite(we) and np.sign(np.log(we)) == sgn)
    fe = fit(R[~((R[label] == 1) & (R.plays_m1 < EARLY_EXIT))], sig, label, pooled)
    o["holds_without_early_exits"] = bool(fe and np.sign(fe["coef"]) == sgn and fe["p"] < 0.10)
    return o


def signal_cols(R, exclude=()):
    sigs = [c for c in R.columns if (c.endswith(READINGS) or is_flag(c)) and "__lead" not in c and c not in ADJUST
            and c not in exclude and R[c].notna().sum() > 50 and R[c].nunique() > (1 if is_flag(c) else 2)]
    if R.group.nunique() > 1:
        sigs = [c for c in sigs if (R.groupby("group")[c].apply(lambda v: v.notna().sum()) > 50).sum() >= 2]
    return sigs


def bh(p):
    p = np.asarray(p, float); n = len(p)
    order = np.argsort(p); ranked = p[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n); out[order] = np.minimum(q, 1)
    return out


def _failed(v):
    return v is False or (isinstance(v, (bool, np.bool_)) and not v) or (isinstance(v, float) and v == 0.0)


def add_tiers(L, family_cols, ev_count):
    """FDR within each family (e.g. family x outcome), then tiers. `ev_count[(outcome, group)]` = events."""
    L = L.copy()
    L["q_fdr"] = L.groupby(family_cols).p.transform(lambda p: pd.Series(bh(p.to_numpy()), index=p.index))
    L["gate_fdr"] = L.q_fdr < FDR_Q
    gv = L[list(GATES)].astype(object)
    fails = gv.apply(lambda row: [GATES[c] for c in GATES if _failed(row[c])], axis=1)
    L["checks_failed"] = fails.str.len()
    L["missing_check"] = fails.apply(lambda f: ", ".join(f) if f else "none")
    fail5 = L[G5].astype(object).apply(lambda row: sum(_failed(v) for v in row), axis=1)
    L["tier"] = np.select(
        [L.checks_failed == 0,
         (L.p < 0.05) & (L.checks_failed == 1),
         (L.p < 0.05) & (L.gate_bootstrap == True) & (fail5 <= 1),
         L.p < 0.05], ["Verified", "Near-verified", "Supported", "Exploratory"], "null")
    L["few_events"] = [ev_count.get((o, g), 99) < MIN_EVENTS_TIER for o, g in zip(L.outcome, L.group)]
    L.loc[L.few_events & L.tier.isin(["Verified", "Near-verified", "Supported"]), "tier"] = "Exploratory"
    L["direction"] = np.where(L.coef > 0, "higher → more injury", "lower → more injury")
    return L.sort_values(["tier", "p"], key=lambda s: s.map(TIER_ORDER) if s.name == "tier" else s).reset_index(drop=True)
