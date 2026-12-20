# %% [markdown]
# # 06 · Risk profiles: tiers, injury type, what else dips, and break workload
#
# Follow-ups from the USC sports science conversation, all built on notebook 02's break-shape finding for DBs.
#
# | Item | Question | Kind |
# |---|---|---|
# | A | Listing rates in risk tiers (steady / mild dip / big dip) instead of "prediction" | Descriptive, gradient rule |
# | B | Which body parts follow a dip (Jackson's hip-adductor point) | Descriptive only |
# | C | Is it break shape, or does everything dip before a listing? | Pre-registered |
# | D | Break workload, acute vs. chronic (1 game vs. last 4) | Pre-registered |
#
# **Run** from `Ben_EDA/` after notebook 02 (uses `outputs/cache/`). Takes a few minutes. Each item ends with a **SEND BACK** cell: copy what that one cell prints and paste it back. Outputs also go to `outputs/06_risk_profiles/`.

# %% [markdown]
# ## Pre-registration (fixed 2026-12-17, before the full-data run)
#
# Player-weeks, signals and labels exactly as in notebook 02 (`bb.player_weeks`). Headline signal `wide_ba_chg`: last game's backpedal-break median wideness minus the player's normal (median of earlier games, leaving out the last two). Negative = tighter than his normal.
#
# **A. Risk tiers.** Cut points fixed now: among player-weeks with the signal, *big dip* = the tightest 10%, *mild dip* = the next 20%, *steady* = the other 70%. Lower-body listing rate per tier with 95% intervals from resampling players; ratio to the overall rate. Same for season style (`wide_med_lvl` thirds: tight / middle / wide) against start of missed time (`label_onset`). Run for all DBs and for corners. **Rule:** claim a gradient only if big dip > mild dip > steady *and* the big-dip interval lies above the overall rate. Otherwise report the rates as they are.
#
# **B. Injury type.** For each new lower-body listing with a signal: body part, grouped as hip/groin, hamstring, other soft tissue (quad, calf, thigh), knee, ankle/foot (incl. Achilles), other. Cross with dip (signal < 0) and big dip. Descriptive only: no p values (1–6 per cell expected).
#
# **C. What else dips.** For the same lower-body listings, each per-game measure's last-game deviation from the player's own normal (same rule as `wide_ba_chg`), standardized by its spread in ordinary weeks so all measures share one scale: backpedal break shape, top speed, deceleration, speed kept through cuts (`retention`), turn rate, plays. Event-minus-ordinary difference per measure, 95% interval from resampling players. **Rule:** "specific to break shape" if break shape's difference is below zero with an interval excluding zero *and* below every other measure's interval (its upper bound under each other measure's lower bound). "General state" if two or more other measures also have intervals below zero. Otherwise "unclear".
#
# **D. Break workload.** Break load = hard backpedal breaks (backpedal entry, turn ≥ 90°) per game. Acute = last game; chronic = mean of the last four games (including the last); ratio = acute ÷ chronic (players need 4 prior games). D1: does the ratio predict a lower-body listing? Binomial GLM, player-clustered, adjusted as in 02 (`games_so_far`, `plays_m1`). **Rule:** one-sided p < 0.05 with OR > 1. D2: does `wide_ba_chg` hold after adding the ratio as a covariate? **Rule:** "holds" if its OR stays below 1 with p < 0.05 on the same player-weeks.

# %%
import sys
sys.path.insert(0, "lib")
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display

import bdb_core as bc
import bdb_sweep as bs
import bdb_breaks as bb

pd.set_option("display.width", 200)
DATA, CACHE, OUT = Path("../data"), Path("outputs/cache"), Path("outputs/06_risk_profiles")
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(2027)
N_BOOT = 2000
EXCL, MIN_NORMAL = 2, 2

games = pd.read_csv(DATA / "games.csv")
players = pd.read_csv(DATA / "players.csv").set_index("nfl_id")
caches = sorted(CACHE.glob("breaks_game_tracking_*.parquet"))
assert caches, "No game-break caches in outputs/cache/. Run 02_break_shape_and_injury.ipynb first."
GB = pd.concat([pd.read_parquet(p) for p in caches], ignore_index=True)
GB = bb.wideness(GB.drop(columns=[c for c in GB if c.endswith("_w") or c == "wide"]), ["entry"])
GB = GB.merge(games[["game_id", "season", "week"]], on="game_id")
P = bc.Project(data_dir=DATA)
F = P.family("db")
ADJ = bs.ADJUST
R = bb.player_weeks(F, GB, bs)
R["group"] = np.where(R.position == "CB", "Corners", "Safeties")
ORD = (R.label_list == 0) & (R.label_onset == 0)          # ordinary weeks: no listing, no onset
print(f"{len(R)} player-weeks, {R.nflId.nunique()} DBs; lower-body listings: {int(R.label_lower.sum())}; "
      f"with wide_ba_chg: {int(R.loc[R.wide_ba_chg.notna(), 'label_lower'].sum())}")


def boot_rate(d, col, ids="nflId", n=N_BOOT):
    """Mean of a 0/1 (or numeric) column with a 95% interval from resampling players."""
    d = d.dropna(subset=[col])
    if d.empty:
        return np.nan, np.nan, np.nan
    g = d.groupby(ids)[col].agg(["sum", "size"])
    idx = RNG.integers(0, len(g), (n, len(g)))
    s, c = g["sum"].to_numpy()[idx].sum(1), g["size"].to_numpy()[idx].sum(1)
    return d[col].mean(), np.percentile(s / c, 2.5), np.percentile(s / c, 97.5)


# %% [markdown]
# ## A. Risk tiers

# %%
def tier_table(d, sig, label, cuts, names):
    d = d.dropna(subset=[sig, label]).copy()
    q = d[sig].quantile(cuts).to_numpy()
    d["tier"] = pd.cut(d[sig], [-np.inf, *q, np.inf], labels=names)
    base = d[label].mean()
    rows = []
    for t in names:
        m, lo, hi = boot_rate(d[d.tier == t], label)
        rows.append(dict(tier=t, weeks=int((d.tier == t).sum()), events=int(d.loc[d.tier == t, label].sum()),
                         rate=m, lo=lo, hi=hi, vs_overall=m / base if base else np.nan))
    T = pd.DataFrame(rows)
    T.attrs["base"], T.attrs["cuts"] = base, q
    return T


def gradient_verdict(T, top, mid, low):
    r = T.set_index("tier")
    ok = (r.loc[top, "rate"] > r.loc[mid, "rate"] > r.loc[low, "rate"]) and (r.loc[top, "lo"] > T.attrs["base"])
    return "gradient" if ok else "no clear gradient"


TIERS = {}
for grp, d in [("All DBs", R), ("Corners", R[R.group == "Corners"])]:
    T = tier_table(d, "wide_ba_chg", "label_lower", [0.10, 0.30], ["big dip", "mild dip", "steady"])
    TIERS[("dip", grp)] = T
    S = tier_table(d, "wide_med_lvl", "label_onset", [1 / 3, 2 / 3], ["tight", "middle", "wide"])
    TIERS[("style", grp)] = S
    print(f"\n{grp}: run-up tiers (wide_ba_chg cut points {np.round(T.attrs['cuts'], 3)}), lower-body listing; overall {T.attrs['base']:.2%}")
    display(T.round(4))
    print(f"{grp}: season style tiers (wide_med_lvl), start of missed time; overall {S.attrs['base']:.2%}")
    display(S.round(4))
pd.concat({f"{k[0]}|{k[1]}": v for k, v in TIERS.items()}).to_csv(OUT / "A_tiers.csv")

# %%
# ===== SEND BACK: A =====
print("A. RISK TIERS")
for (kind, grp), T in TIERS.items():
    top, mid, low = (["big dip", "mild dip", "steady"] if kind == "dip" else ["tight", "middle", "wide"])
    lab = "lower-body listing" if kind == "dip" else "start of missed time"
    print(f"{grp} | {kind} tiers -> {lab} | overall {T.attrs['base']:.2%} | cuts {np.round(T.attrs['cuts'], 3).tolist()} | "
          f"verdict: {gradient_verdict(T, top, mid, low)}")
    for r in T.itertuples():
        print(f"   {r.tier:<9} weeks {r.weeks:>5}  events {r.events:>3}  rate {r.rate:6.2%}  [{r.lo:6.2%}, {r.hi:6.2%}]  x{r.vs_overall:4.2f}")

# %% [markdown]
# ## B. Injury type

# %%
def part_group(p):
    p = str(p).lower()
    if any(k in p for k in ["groin", "hip", "adductor", "pelvis", "abdom"]): return "hip/groin"
    if "hamstring" in p: return "hamstring"
    if any(k in p for k in ["quad", "calf", "thigh", "glute", "shin"]): return "other soft tissue"
    if "knee" in p: return "knee"
    if any(k in p for k in ["ankle", "foot", "toe", "achilles", "heel"]): return "ankle/foot"
    return "other"


EV = R[R.label_lower == 1].copy()
EV["part_group"] = EV.injury_part.map(part_group)
EV["has_signal"] = EV.wide_ba_chg.notna()
EV["dip"] = np.where(EV.has_signal, np.where(EV.wide_ba_chg < 0, "dip", "no dip"), "no signal")
big_cut = R.wide_ba_chg.quantile(0.10)
EV["big_dip"] = EV.wide_ba_chg <= big_cut
EV["player"] = EV.nflId.map(players.display_name)
PART = pd.crosstab(EV.part_group, EV.dip, margins=True)
display(PART)
display(EV[EV.has_signal][["player", "group", "season", "week", "injury_part", "part_group", "wide_ba_chg", "big_dip"]].sort_values("wide_ba_chg"))
EV.to_csv(OUT / "B_listings_by_part.csv", index=False)

# %%
# ===== SEND BACK: B =====
print("B. INJURY TYPE (lower-body listings)")
print(f"all lower-body listings: {len(EV)}; with the run-up signal: {int(EV.has_signal.sum())}; big-dip cut {big_cut:.3f}")
print(PART.to_string())
s = EV[EV.has_signal]
soft = s.part_group.isin(["hip/groin", "hamstring", "other soft tissue"])
print(f"soft tissue share: after a dip {soft[s.dip == 'dip'].mean():.0%} ({int(soft[s.dip == 'dip'].sum())}/{int((s.dip == 'dip').sum())}), "
      f"no dip {soft[s.dip == 'no dip'].mean():.0%} ({int(soft[s.dip == 'no dip'].sum())}/{int((s.dip == 'no dip').sum())}), "
      f"all lower-body listings {EV.part_group.isin(['hip/groin', 'hamstring', 'other soft tissue']).mean():.0%}")
for r in s.sort_values("wide_ba_chg").itertuples():
    print(f"   {r.player:<22} {r.group:<9} {r.season} wk{r.week:<3} {str(r.injury_part):<14} {r.part_group:<17} chg {r.wide_ba_chg:+.3f}{'  BIG DIP' if r.big_dip else ''}")

# %% [markdown]
# ## C. What else dips before a listing?
#
# Per-game series for each measure; deviation of the last game from the player's normal, as in `wide_ba_chg`. Standardized by the spread of that deviation in ordinary weeks.

# %%
bp = (GB[GB.entry == "backpedal"].groupby(["nfl_id", "season", "week"]).wide.agg(["median", "size"]).reset_index())
bp = bp[bp["size"] >= 3].rename(columns={"nfl_id": "nflId", "median": "break_shape"})[["nflId", "season", "week", "break_shape"]]
MEAS = ["break_shape", "top_speed", "decel", "retention", "turn_rate", "n_plays"]
series = F["gl"][["nflId", "season", "week", "top_speed", "decel", "retention", "turn_rate", "n_plays"]].merge(
    bp, on=["nflId", "season", "week"], how="left")
SER = {k: g.sort_values("week") for k, g in series.groupby(["nflId", "season"])}


def last_vs_normal(pid, season, week, col):
    g = SER.get((pid, season))
    if g is None:
        return np.nan
    prev = g[(g.week < week)].dropna(subset=[col])
    if len(prev) < MIN_NORMAL + EXCL:
        return np.nan
    return prev[col].iloc[-1] - prev[col].iloc[:-EXCL].median()


rowsC = []
for r in R[(R.label_lower == 1) | ORD].itertuples():
    rowsC.append(dict(nflId=r.nflId, season=r.season, week=r.week, event=int(r.label_lower == 1),
                      **{m: last_vs_normal(r.nflId, r.season, r.week, m) for m in MEAS}))
DC = pd.DataFrame(rowsC)
for m in MEAS:                                               # one scale: SD of the deviation in ordinary weeks
    DC[m] = DC[m] / DC.loc[DC.event == 0, m].std()


def boot_diff(d, col, n=N_BOOT):
    """Event mean minus ordinary mean, 95% interval resampling players within each group."""
    d = d.dropna(subset=[col])
    e, o = d[d.event == 1], d[d.event == 0]
    if len(e) < 3:
        return np.nan, np.nan, np.nan, len(e)
    eg, og = e.groupby("nflId")[col].apply(np.array), o.groupby("nflId")[col].apply(np.array)
    out = []
    for _ in range(n):
        se = np.concatenate([eg.iloc[i] for i in RNG.integers(0, len(eg), len(eg))])
        so = np.concatenate([og.iloc[i] for i in RNG.integers(0, len(og), min(len(og), 400))])
        out.append(se.mean() - so.mean())
    return e[col].mean() - o[col].mean(), np.percentile(out, 2.5), np.percentile(out, 97.5), len(e)


CT = pd.DataFrame([dict(measure=m, **dict(zip(["diff_sd", "lo", "hi", "events"], boot_diff(DC, m)))) for m in MEAS])
display(CT.round(3)); CT.to_csv(OUT / "C_what_else_dips.csv", index=False)
bs_row = CT.set_index("measure").loc["break_shape"]
others = CT[CT.measure != "break_shape"].dropna(subset=["lo"])
specific = (bs_row.hi < 0) and all(bs_row.hi < o.lo for o in others.itertuples())
general = (others.hi < 0).sum() >= 2
verdict_C = "specific to break shape" if specific else ("general state" if general else "unclear")

# %%
# ===== SEND BACK: C =====
print("C. WHAT ELSE DIPS (last game vs. own normal, in SDs of ordinary weeks; event minus ordinary)")
for r in CT.itertuples():
    print(f"   {r.measure:<12} {r.diff_sd:+.2f}  [{r.lo:+.2f}, {r.hi:+.2f}]  events {r.events}")
print(f"verdict: {verdict_C}")

# %% [markdown]
# ## D. Break workload (acute vs. chronic)

# %%
hard = GB[(GB.entry == "backpedal") & (GB.turn_angle >= 90)].groupby(["nfl_id", "season", "week"]).size().rename("hard_bp")
load = (F["gl"][["nflId", "season", "week"]].merge(hard.reset_index().rename(columns={"nfl_id": "nflId"}),
                                                   on=["nflId", "season", "week"], how="left").fillna({"hard_bp": 0}))
LOAD = {k: g.sort_values("week") for k, g in load.groupby(["nflId", "season"])}


def acwr(pid, season, week):
    g = LOAD.get((pid, season))
    if g is None:
        return np.nan, np.nan
    prev = g[g.week < week]
    if len(prev) < 4:
        return np.nan, np.nan
    acute, chronic = prev.hard_bp.iloc[-1], prev.hard_bp.iloc[-4:].mean()
    return (acute / chronic if chronic > 0 else np.nan), acute


R[["acwr_break", "acute_break"]] = [acwr(r.nflId, r.season, r.week) for r in R.itertuples()]
D1 = bb.glm_fit(R, "acwr_break", "label_lower", ADJ)
same = R.dropna(subset=["wide_ba_chg", "acwr_break"])
D2a = bb.glm_fit(same, "wide_ba_chg", "label_lower", ADJ)
D2b = bb.glm_fit(same, "wide_ba_chg", "label_lower", ADJ + ["acwr_break"])
D2c = bb.glm_fit(R, "wide_ba_chg", "label_lower", ADJ)
print("D1 acwr:", D1); print("D2 without:", D2a); print("D2 with acwr:", D2b); print("02 reference (all weeks):", D2c)

# %%
# ===== SEND BACK: D =====
def fmt(f):
    return "not estimable" if not f else f"OR {f['effect']:.3f} per SD, p {f['p']:.4f}, n {f['n']}, events {f['events']}"


print("D. BREAK WORKLOAD (hard backpedal breaks: last game / mean of last 4)")
print(f"ratio available for {R.acwr_break.notna().mean():.0%} of player-weeks; median {R.acwr_break.median():.2f}")
print(f"D1 ratio -> lower-body listing: {fmt(D1)}")
d1_pass = bool(D1 and D1['effect'] > 1 and D1['p'] / 2 < 0.05)
print(f"   verdict D1: {'workload signal' if d1_pass else 'null'}")
print(f"D2 wide_ba_chg, same weeks, without ratio: {fmt(D2a)}")
print(f"D2 wide_ba_chg, same weeks, with ratio:    {fmt(D2b)}")
print(f"   (notebook 02 reference, all weeks: {fmt(D2c)})")
d2_hold = bool(D2b and D2b['effect'] < 1 and D2b['p'] < 0.05)
print(f"   verdict D2: {'holds' if d2_hold else 'does not hold at p < 0.05'}")
