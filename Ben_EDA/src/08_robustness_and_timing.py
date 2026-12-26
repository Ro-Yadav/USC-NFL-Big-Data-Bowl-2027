# %% [markdown]
# # 08 · Robustness of the risk profile: the dip line, position, and timing
#
# Three checks on the dip-versus-steady result from notebook 06, each written down before it was run.
#
# | Part | Question | Fixed |
# |---|---|---|
# | R | Does the dip-vs-steady result depend on where the dip line is drawn, the outcome, or one player? | 2026-12-23 |
# | P | Does the signal differ between corners and safeties? | 2026-12-23 |
# | T | Did the tightening come before the injury, or could it be a result of it? | 2026-12-25 (after the partner review) |
#
# **Run** from `Ben_EDA/` after notebook 02 (uses `outputs/cache/`). About 5–10 minutes: part P refits the model 10,000 times. Outputs go to `outputs/08_robustness/`.

# %% [markdown]
# ## Pre-registration
#
# Same player-weeks, signal and labels as notebook 06 (`bb.player_weeks`; `wide_ba_chg` = last game's backpedal-break median wideness minus his own normal; negative = tighter). Dip = the tightest 30% of weeks with a signal and a lower-body label (401 weeks); steady = the rest. Intervals resample DBs, not weeks.
#
# **R1, headline.** Dip vs. steady listing rate, per 100 weeks, difference and ratio, 5,000 player resamples. Within-player permutation: shuffle which of each DB's own weeks are dips. **Rule:** holds if the ratio's interval excludes 1 and permutation p < 0.05.
# **R2, the line.** Repeat at cuts from the tightest 10% to 50%, steps of 5. **Rule:** robust if the ratio is above 1 at all nine cuts and its interval excludes 1 at seven or more.
# **R3, other outcomes.** Any new listing; start of missed time. **Rule:** consistent if the ratio is above 1 for both.
# **R4, one player.** Drop each listed DB in turn. **Rule:** not driven by one player if the ratio stays above 2.
# **R5, subgroups.** By season; corners vs. safeties. Descriptive.
#
# **P1, interaction (decides).** Lower-body listing ~ `wide_ba_chg` (per SD) × safety + 02's adjustments, errors clustered by player; plus a permutation of which DBs are safeties (5,000). **Rule:** "differs by position" only if both p < 0.05 (two-sided). Otherwise the DB-wide headline stays.
# **P2, partial pooling.** Random-effects pooling of the two position estimates. Descriptive.
# **P3, dip vs. steady by position.** Descriptive.
#
# **T1.** Find listings whose player has an injury recorded in the measured (last) game, from the play text "… was injured during the play".
# **T2.** For those, rebuild the dip from backpedal breaks before the injury play only.
# **T3.** Drop those listings.
# **T4.** The same signal one game earlier (`wide_ba_chg__lead`).
# **Rule:** "the tightening is not explained by in-game injuries" if the odds ratio per SD tighter stays above 1 with p < 0.05 in both T2 and T3. T4 is descriptive: it says how far ahead the warning reaches.

# %%
import sys
sys.path.insert(0, "lib")
import re
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from IPython.display import display

import bdb_core as bc
import bdb_sweep as bs
import bdb_breaks as bb

pd.set_option("display.width", 200)
DATA, CACHE, OUT = Path("../data"), Path("outputs/cache"), Path("outputs/08_robustness")
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(2027)
B = 5000

games = pd.read_csv(DATA / "games.csv")
players = pd.read_csv(DATA / "players.csv").set_index("nfl_id")
caches = sorted(CACHE.glob("breaks_game_tracking_*.parquet"))
assert caches, "No game-break caches in outputs/cache/. Run 02_break_shape_and_injury.ipynb first."
GB = pd.concat([pd.read_parquet(p) for p in caches], ignore_index=True)
GB = bb.wideness(GB.drop(columns=[c for c in GB if c.endswith("_w") or c == "wide"]), ["entry"])
GB = GB.merge(games[["game_id", "season", "week"]], on="game_id")
F = bc.Project(data_dir=DATA).family("db")
ADJ = bs.ADJUST
R = bb.player_weeks(F, GB, bs)
R["group"] = np.where(R.position == "CB", "Corners", "Safeties")
print(f"{len(R)} player-weeks, {R.nflId.nunique()} DBs; lower-body listings with a signal: "
      f"{int(R.loc[R.wide_ba_chg.notna(), 'label_lower'].sum())}")

# %% [markdown]
# ## R. Stress test of the dip-vs-steady split

# %%
def frame(d, label):
    """The weeks notebook 06 A used: a signal and a label."""
    return d.dropna(subset=["wide_ba_chg", label]).copy()


def split(d, q):
    cut = d.wide_ba_chg.quantile(q)
    return d.assign(dip=d.wide_ba_chg <= cut), cut


def player_sums(d, label):
    y = d[label].astype(float)
    t = pd.DataFrame({"nflId": d.nflId, "nd": d.dip.astype(float), "yd": y * d.dip,
                      "ns": (~d.dip).astype(float), "ys": y * ~d.dip})
    return t.groupby("nflId")[["nd", "yd", "ns", "ys"]].sum().to_numpy()


def boot(A, b=B):
    idx = RNG.integers(0, len(A), (b, len(A)))
    S = A[idx].sum(1)
    rd_, rs = S[:, 1] / S[:, 0], S[:, 3] / S[:, 2]
    ratio = np.divide(rd_, rs, out=np.full(b, np.inf), where=rs > 0)
    return rd_, rs, rd_ - rs, ratio


def ci(x):
    x = x[np.isfinite(x)]
    return np.percentile(x, 2.5), np.percentile(x, 97.5)


def perm_p(d, label, b=B):
    """Shuffle which of each DB's own weeks are dips; one-sided (dip rate higher)."""
    grp = [(g.dip.to_numpy(), g[label].to_numpy(float)) for _, g in d.groupby("nflId")]
    N, ND, Y = len(d), d.dip.sum(), d[label].sum()
    obs = d.loc[d.dip, label].mean() - d.loc[~d.dip, label].mean()
    yv = np.concatenate([y for _, y in grp])
    dips = [dv for dv, _ in grp]
    hits = 0
    for _ in range(b):
        perm = np.concatenate([RNG.permutation(dv) for dv in dips])
        yd = yv[perm].sum()
        hits += (yd / ND - (Y - yd) / (N - ND)) >= obs - 1e-12
    return (hits + 1) / (b + 1)


def summary(d, label, q=0.30, b=B, with_perm=True):
    d, cut = split(frame(d, label), q)
    A = player_sums(d, label)
    rd_, rs, diff, ratio = boot(A, b)
    nd, yd, ns, ys = A.sum(0)
    out = dict(cut=cut, dip_weeks=int(nd), dip_events=int(yd), steady_weeks=int(ns), steady_events=int(ys),
               dip_rate=yd / nd, steady_rate=ys / ns, ratio=(yd / nd) / (ys / ns) if ys else np.inf,
               ratio_lo=ci(ratio)[0], ratio_hi=ci(ratio)[1], diff_lo=ci(diff)[0], diff_hi=ci(diff)[1],
               dip_lo=ci(rd_)[0], dip_hi=ci(rd_)[1], st_lo=ci(rs)[0], st_hi=ci(rs)[1],
               inf_share=float(np.mean(~np.isfinite(ratio))), dbs=d.nflId.nunique(),
               dbs_listed=d.loc[d[label] == 1, "nflId"].nunique())
    if with_perm:
        out["perm_p"] = perm_p(d, label, b)
    return out


h = summary(R, "label_lower")
print("R1 HEADLINE (lower-body listing, dip = tightest 30%)")
print(f"   cut {h['cut']:+.3f}; {h['dbs']} DBs, {h['dbs_listed']} with a listing")
print(f"   dip    {h['dip_events']}/{h['dip_weeks']} = {h['dip_rate']:.1%}  [{h['dip_lo']:.1%}, {h['dip_hi']:.1%}]")
print(f"   steady {h['steady_events']}/{h['steady_weeks']} = {h['steady_rate']:.1%}  [{h['st_lo']:.1%}, {h['st_hi']:.1%}]")
print(f"   difference {h['dip_rate'] - h['steady_rate']:+.1%} [{h['diff_lo']:+.1%}, {h['diff_hi']:+.1%}]")
print(f"   ratio {h['ratio']:.2f} [{h['ratio_lo']:.2f}, {h['ratio_hi']:.2f}] (resamples with no steady listing: {h['inf_share']:.1%})")
print(f"   within-player permutation p {h['perm_p']:.4f}")
print(f"   rule: {'holds' if (h['ratio_lo'] > 1 and h['perm_p'] < 0.05) else 'does not hold'}")

# %%
rows = []
for q in np.round(np.arange(0.10, 0.501, 0.05), 2):
    s = summary(R, "label_lower", q, b=2000)
    rows.append(dict(q=q, cut=round(s["cut"], 3), dip=f"{s['dip_events']}/{s['dip_weeks']}",
                     steady=f"{s['steady_events']}/{s['steady_weeks']}", dip_rate=round(s["dip_rate"], 3),
                     steady_rate=round(s["steady_rate"], 3), ratio=round(s["ratio"], 2),
                     lo=round(s["ratio_lo"], 2), hi=round(s["ratio_hi"], 2), perm_p=round(s["perm_p"], 4)))
SW = pd.DataFrame(rows)
print("R2 THE LINE (2,000 resamples and shuffles per cut; permutation p near 0.05 can move by about 0.005 between runs)")
display(SW)
ok = (SW.ratio > 1).all() and (SW.lo > 1).sum() >= 7
print(f"   ratio > 1 at {int((SW.ratio > 1).sum())}/9 cuts; interval above 1 at {int((SW.lo > 1).sum())}/9; "
      f"permutation p < 0.05 at {int((SW.perm_p < 0.05).sum())}/9 -> rule: {'robust' if ok else 'not robust'}")
SW.to_csv(OUT / "R2_cut_sweep.csv", index=False)

# %%
print("R3 OTHER OUTCOMES (dip = tightest 30% within each outcome's weeks)")
r3 = []
for lab, name in [("label_lower", "lower-body listing"), ("label_list", "any new listing"), ("label_onset", "start of missed time")]:
    s = summary(R, lab)
    r3.append(s["ratio"])
    print(f"   {name:<22} dip {s['dip_events']}/{s['dip_weeks']} = {s['dip_rate']:.1%}, steady {s['steady_events']}/{s['steady_weeks']} = "
          f"{s['steady_rate']:.1%}; ratio {s['ratio']:.2f} [{s['ratio_lo']:.2f}, {s['ratio_hi']:.2f}], perm p {s['perm_p']:.4f}")
print(f"   rule: {'consistent' if all(x > 1 for x in r3[1:]) else 'not consistent'}")

d0, _ = split(frame(R, "label_lower"), 0.30)
lo_rows = []
for pid in d0.loc[d0.label_lower == 1, "nflId"].unique():
    d = d0[d0.nflId != pid]
    a, b_ = d.loc[d.dip, "label_lower"], d.loc[~d.dip, "label_lower"]
    lo_rows.append(dict(player=players.display_name.get(pid, pid), ratio=a.mean() / b_.mean() if b_.mean() > 0 else np.inf))
LO = pd.DataFrame(lo_rows).sort_values("ratio")
print("R4 LEAVE ONE LISTED DB OUT (cut held at the full-data value)")
display(LO.round(2))
print(f"   min ratio {LO.ratio.min():.2f} -> rule: {'not driven by one player' if LO.ratio.min() > 2 else 'one player matters'}")

print("R5 SUBGROUPS (descriptive)")
for col in ["season", "group"]:
    for k, d in d0.groupby(col):
        a, b_ = d.loc[d.dip, "label_lower"], d.loc[~d.dip, "label_lower"]
        r_ = a.mean() / b_.mean() if b_.mean() > 0 else np.inf
        print(f"   {col} {k}: dip {int(a.sum())}/{len(a)} = {a.mean():.1%}, steady {int(b_.sum())}/{len(b_)} = {b_.mean():.1%}, ratio {r_:.2f}")

# %% [markdown]
# ## P. Does the signal differ by position?

# %%
COV = list(ADJ)
D = R.dropna(subset=["wide_ba_chg", "label_lower", *COV]).copy()
D["safety"] = (D.group == "Safeties").astype(int)
D["z"] = D.wide_ba_chg / D.wide_ba_chg.std()            # per SD wider (OR < 1 = tighter -> more risk)
D["y"] = D.label_lower.astype(int)
cov = " + ".join(COV)


def fit(d, formula):
    return smf.glm(formula, d, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": d.loc[:, "nflId"].to_numpy()})


def or_ci(m, term):
    b, se = m.params[term], m.bse[term]
    return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), m.pvalues[term], b, se


for name, s in [("corners", 0), ("safeties", 1)]:
    d = D[D.safety == s]
    print(f"{name}: {len(d)} weeks, {d.nflId.nunique()} DBs, {int(d.y.sum())} listings")
mi = fit(D, f"y ~ z * safety + {cov}")
ORi, loi, hii, pi_, *_ = or_ci(mi, "z:safety")
per = {name: or_ci(fit(D[D.safety == s], f"y ~ z + {cov}"), "z") for name, s in [("Corners", 0), ("Safeties", 1)]}
allr = or_ci(fit(D, f"y ~ z + {cov}"), "z")
print("P1 INTERACTION")
print(f"   safeties vs. corners, ratio of ORs {ORi:.3f} [{loi:.3f}, {hii:.3f}], interaction p {pi_:.4f}")
for k, v in {**per, "All DBs": allr}.items():
    print(f"   {k:<9} OR per SD wider {v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}], p {v[3]:.4f}")

obs_gap = per["Safeties"][4] - per["Corners"][4]
pos_of_player = D.groupby("nflId").safety.first()
gaps, fails = [], 0
for _ in range(B):
    lab = pd.Series(RNG.permutation(pos_of_player.to_numpy()), index=pos_of_player.index)
    Dp = D.assign(safety=D.nflId.map(lab))
    try:
        gaps.append(fit(Dp[Dp.safety == 1], f"y ~ z + {cov}").params["z"] - fit(Dp[Dp.safety == 0], f"y ~ z + {cov}").params["z"])
    except Exception:
        fails += 1
gaps = np.array(gaps)
p_perm = (np.sum(np.abs(gaps) >= abs(obs_gap)) + 1) / (len(gaps) + 1)
print(f"   permutation: observed gap in log OR {obs_gap:+.3f}; two-sided p {p_perm:.4f} ({len(gaps)} shuffles, {fails} failed fits)")
print(f"   rule: {'the signal differs by position' if (pi_ < 0.05 and p_perm < 0.05) else 'no evidence it differs: keep the DB-wide headline'}")

b_ = np.array([per["Corners"][4], per["Safeties"][4]]); se = np.array([per["Corners"][5], per["Safeties"][5]])
w = 1 / se ** 2; bbar = np.sum(w * b_) / np.sum(w)
Q = np.sum(w * (b_ - bbar) ** 2); tau2 = max(0.0, (Q - 1) / (np.sum(w) - np.sum(w ** 2) / np.sum(w)))
wr = 1 / (se ** 2 + tau2); mu = np.sum(wr * b_) / np.sum(wr); shrink = tau2 / (tau2 + se ** 2)
print("P2 PARTIAL POOLING (descriptive; with two groups the spread between them is poorly estimated)")
print(f"   pooled OR per SD {np.exp(mu):.3f}; between-position spread tau^2 {tau2:.4f}")
for i, name in enumerate(["Corners", "Safeties"]):
    print(f"   {name:<9} raw {np.exp(b_[i]):.3f} -> pooled {np.exp(shrink[i] * b_[i] + (1 - shrink[i]) * mu):.3f} (weight on own data {shrink[i]:.0%})")

cut = D.wide_ba_chg.quantile(0.30)
D["dip"] = D.wide_ba_chg <= cut
print(f"P3 DIP VS. STEADY BY POSITION (cut {cut:+.3f}; intervals resample players within position)")
for name, s in [("Corners", 0), ("Safeties", 1)]:
    d = D[D.safety == s]
    A = d.assign(yd=d.y * d.dip, ys=d.y * ~d.dip, nd=d.dip.astype(int), ns=(~d.dip).astype(int)).groupby("nflId")[["nd", "yd", "ns", "ys"]].sum().to_numpy(float)
    _, _, _, rr = boot(A)
    nd, yd, ns, ys = A.sum(0)
    lo_, hi_ = ci(rr)
    print(f"   {name:<9} dip {int(yd)}/{int(nd)} = {yd / nd:.1%}, steady {int(ys)}/{int(ns)} = {ys / ns:.1%}; "
          f"ratio {(yd / nd) / (ys / ns) if ys else np.inf:.2f} [{lo_:.2f}, {hi_:.2f}]")

# %% [markdown]
# ## T. Did the tightening come before the injury?
#
# The week-w injury report follows the week w−1 game, and the dip is measured in that same game. If a DB was hurt during it and kept playing, the dip could be a result of the injury. Injury plays come from the play text; the injured player is matched by abbreviated name ("T.Arnold") among the players on that play.

# %%
pp = pd.read_csv(DATA / "player_play.csv", usecols=lambda c: c in ["game_id", "play_id", "nfl_id", "play_description"])
reg = set(games[games.season_type == "REG"].game_id)
inj = pp[pp.game_id.isin(reg) & pp.play_description.fillna("").str.contains("was injured", case=False)].copy()


def norm_name(s):
    return re.sub(r"[^a-z]", "", str(s).lower())


def abbrev(full):
    parts = [p for p in str(full).split() if p.rstrip(".").lower() not in {"jr", "sr", "ii", "iii", "iv", "v"}]
    return norm_name(parts[0][0] + "".join(parts[1:])) if len(parts) >= 2 else norm_name(full)


inj["abbr"] = inj.nfl_id.map(players.display_name).map(abbrev)
SUFFIX = r"(?:\s+(?:Jr|Sr|II|III|IV|V)\.?)?"
NAME = re.compile(r"([A-Z][a-z]?\.\s?[A-Z][\w'\-\.]*(?:\s[A-Z][\w'\-\.]+)?)" + SUFFIX + r"\s+was injured")


def hurt_names(text):
    """Abbreviated names before 'was injured' (e.g. 'T.Arnold', 'A.St. Brown'), suffixes dropped."""
    return {norm_name(re.sub(r"\s+(Jr|Sr|II|III|IV|V)\.?$", "", m)) for m in NAME.findall(str(text))}


inj["hurt"] = inj.play_description.map(hurt_names)
INJ = (inj[[a in h for a, h in zip(inj.abbr, inj.hurt)]].sort_values("play_id")
       .drop_duplicates(["nfl_id", "game_id"])[["nfl_id", "game_id", "play_id"]])
print(f"injury plays in the text: {inj.drop_duplicates(['game_id', 'play_id']).shape[0]}; matched to a player on the play: {len(INJ)}")

gl = bb.game_table(F, GB)[["nflId", "gameId", "season", "week", "wide_ba"]]
lastg = (R[["nflId", "season", "week"]].merge(gl.rename(columns={"week": "gweek"}), on=["nflId", "season"])
         .query("gweek < week").sort_values("gweek").groupby(["nflId", "season", "week"]).last().reset_index())
RT = R.merge(lastg[["nflId", "season", "week", "gameId", "wide_ba"]].rename(columns={"gameId": "last_game", "wide_ba": "last_ba"}),
             on=["nflId", "season", "week"], how="left")
RT["normal"] = RT.last_ba - RT.wide_ba_chg
RT = RT.merge(INJ.rename(columns={"nfl_id": "nflId", "game_id": "last_game", "play_id": "inj_play"}), on=["nflId", "last_game"], how="left")
BP = {k: g for k, g in GB[GB.entry == "backpedal"].groupby(["nfl_id", "game_id"])}


def pre_injury_chg(r):
    if pd.isna(r.inj_play) or pd.isna(r.wide_ba_chg):
        return r.wide_ba_chg
    b = BP.get((r.nflId, r.last_game))
    b = b[b.play_id < r.inj_play] if b is not None else None
    return b.wide.median() - r.normal if b is not None and len(b) >= 3 else np.nan


RT["chg_pre"] = [pre_injury_chg(r) for r in RT.itertuples()]
ev = RT[(RT.label_lower == 1) & RT.wide_ba_chg.notna()]
print(f"T1: of {len(ev)} lower-body listings with a signal, {int(ev.inj_play.notna().sum())} had an injury recorded in the measured game")
display(ev.assign(player=ev.nflId.map(players.display_name), injured_in_game=ev.inj_play.notna())
        [["player", "season", "week", "injured_in_game", "wide_ba_chg", "chg_pre"]].round(3))


def odds_tighter(d, col):
    f = bb.glm_fit(d, col, "label_lower", ADJ)
    return dict(events=f["events"], odds_per_SD_tighter=1 / f["effect"], p=f["p"])


TT = pd.DataFrame([dict(check="Original", **odds_tighter(RT, "wide_ba_chg")),
                   dict(check="T2: breaks before the injury only", **odds_tighter(RT, "chg_pre")),
                   dict(check="T3: drop in-game injuries", **odds_tighter(RT[RT.inj_play.isna()], "wide_ba_chg")),
                   dict(check="T4: one game earlier", **odds_tighter(RT, "wide_ba_chg__lead"))])
display(TT.round(3)); TT.to_csv(OUT / "T_timing.csv", index=False)
t_ok = all((TT.loc[i, "odds_per_SD_tighter"] > 1) and (TT.loc[i, "p"] < 0.05) for i in [1, 2])
print(f"rule: {'the tightening is not explained by in-game injuries' if t_ok else 'in-game injuries may explain part of it'}; "
      f"one game earlier: {TT.loc[3, 'odds_per_SD_tighter']:.2f}x (p {TT.loc[3, 'p']:.2f})")
