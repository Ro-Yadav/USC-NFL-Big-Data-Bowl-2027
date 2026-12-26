# %% [markdown]
# # 05 · Does breaking tight buy anything on the play?
#
# **The objection this answers.** The deck says DBs who break tighter get hurt more. A scout could reply that tight breaks are exactly what good coverage looks like, so a DB who breaks less sharply may last longer but lose more plays. This notebook measures the play-level side of that trade-off, so both sides can be put in numbers.
#
# **Two kinds of "tight", kept apart throughout.**
# - *Style (between players):* a DB whose breaks are tighter than other DBs' on average, all season. This is what the objection is about.
# - *Deviation (within a player):* a break tighter than that player's own average. The deck's run-up warning sign is of this kind.
#
# Each model splits wideness into the two (the player-season average, and each break's distance from it), so both are estimated at once.
#
# **Sections**
# 0. Setup: game breaks, play context, throw times
# 1. Break mechanics: does a tighter break keep more speed or turn faster? (all breaks)
# 2. Completions: on pass plays where the DB is the credited defender, does tighter go with fewer completions?
# 3. Receiver separation at the throw (matched-receiver subset)
# 4. Are tight breakers the better players? (player level, descriptive)
# 5. Verdicts (pre-registered) and the trade-off in numbers
# 6. Summary of results
#
# **Run** from `Ben_EDA/` after notebook 02 (reuses `outputs/cache/`). The first run reads each game tracking file once for throw times and, if the old notebook 05 cache is missing, once more to match receivers; later runs use the cache. Outputs go to `outputs/05_tight_on_the_play/`. *Replaces* the earlier 05 (context tests), whose results are in the findings doc.

# %% [markdown]
# ## Pre-registration (fixed 2026-12-17, before the full-data run)
#
# **Data.** Regular-season DB game breaks from notebook 02 (wideness within entry type). Throw time = first `pass_forward` or `pass_shovel` frame on the play. *The break at the throw* = the DB's break closest in time to the throw, from 1.5 s before to 1.0 s after it.
#
# **Credited defender.** On a pass play (`pass_result` C, I or IN, not nullified by penalty), the DB is *credited* if his abbreviated name ("J.Ramsey") appears in the play description, after removing "was injured" and "PENALTY" sentences. That covers the tackler after a catch, a pass defensed and an interception. It is a proxy for "the DB in coverage on the throw", and it misses plays where he was beaten but someone else tackled.
#
# **Style and deviation.** For each break, `style` = the player-season's average wideness, standardized across player-seasons (1 unit = 1 SD of player-season averages); `dev` = that break's wideness minus the average, standardized across breaks. Negative = tighter.
#
# | # | Question | Model | Supports "tight is better" if |
# |---|---|---|---|
# | Q1 | Do tighter-breaking DBs allow fewer completions when credited? | logistic GLM: complete ~ style + dev + entry + air yards, player-clustered SEs, on the break at the throw | OR for style > 1 (wider style → more completions) |
# | Q2 | Do tighter-breaking DBs allow less receiver separation at the throw? | OLS: separation ~ style + dev + entry, player-clustered, matched-receiver subset (receiver within 3 yd at the break) | coefficient on style > 0 |
# | Q3 | Does a tighter break turn faster? | OLS: turn time (15–85% of the heading change) ~ style + dev + entry, player-clustered, all breaks | coefficient on dev > 0 (wider → slower turn) |
#
# **Verdicts.** One-sided p values in the stated direction, Holm-corrected across Q1–Q3.
# - *Trade-off shown:* Holm p < 0.05, and for Q1 and Q2 the same direction in 2024 and 2025.
# - *No meaningful trade-off:* Q1's 90% CI for the style OR lies entirely within 0.90–1.11 (less than a 10% change in completion odds per SD of style).
# - *Inconclusive:* anything else. Reported as such; not read as "no trade-off".
#
# **Descriptive only:** speed kept, minimum speed and acceleration out of the break (Section 1); EPA on credited plays; the player-level correlations in Section 4; the injury side of the trade-off in Section 5, which reuses notebook 02's definitions.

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
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from IPython.display import display

import bdb_core as bc
import bdb_sweep as bs
import bdb_breaks as bb

pd.set_option("display.width", 220)
DATA = Path("../data")
OUT, CACHE = Path("outputs/05_tight_on_the_play"), Path("outputs/cache")
OUT.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
PASS_EVENTS = {"pass_forward", "pass_shovel"}
WIN_BEFORE, WIN_AFTER = 1.5, 1.0

players = pd.read_csv(DATA / "players.csv")
games = pd.read_csv(DATA / "games.csv")
reg = set(games[games.season_type == "REG"].game_id)
pname = players.set_index("nfl_id").display_name
P = bc.Project(data_dir=DATA)
FDB = P.family("db")
DB_IDS = set(FDB["fam_ids"])

PP_COLS = ["game_id", "play_id", "nfl_id", "team_abbr", "possession_team", "lined_up_position", "play_description",
           "pass_result", "pass_length", "play_nullified_by_penalty", "expected_points_added", "yards_gained",
           "separation_at_pass_forward", "route_ran", "tackle", "assist"]
pp = pd.read_csv(DATA / "player_play.csv", usecols=lambda c: c in PP_COLS)
pp = pp[pp.game_id.isin(reg)]


def breaks_for(ids):
    """The DB game breaks cached by notebook 02 (extracted here if the cache is missing)."""
    out = []
    for f in sorted(DATA.glob("game_tracking_*.csv")):
        p = CACHE / f"breaks_{f.stem}.parquet"
        if not p.exists():
            print(f"extracting DB breaks from {f.name} ...")
            parts = [ch[ch.nfl_id.isin(ids) & ch.game_id.isin(reg)] for ch in pd.read_csv(f, chunksize=2_000_000)]
            bb.game_all_breaks(pd.concat(parts), ids).to_parquet(p)
        out.append(pd.read_parquet(p))
    G = pd.concat(out, ignore_index=True)
    return G.drop(columns=[c for c in G if c.endswith("_w") or c == "wide"])


def play_times():
    """Per play: first tracking frame and the throw, in seconds from that frame. One pass per file, cached."""
    out = []
    for f in sorted(DATA.glob("game_tracking_*.csv")):
        p = CACHE / f"pass_times_{f.stem}.parquet"
        if not p.exists():
            print(f"reading throw times from {f.name} ...")
            t0s, tps = [], []
            for ch in pd.read_csv(f, usecols=["game_id", "play_id", "time", "event"], chunksize=5_000_000):
                ch["t"] = pd.to_datetime(ch.time)
                t0s.append(ch.groupby(["game_id", "play_id"]).t.min())
                ev = ch[ch.event.isin(PASS_EVENTS)]
                if len(ev):
                    tps.append(ev.groupby(["game_id", "play_id"]).t.min())
            t0 = pd.concat(t0s).groupby(level=[0, 1]).min().rename("t0")
            tp = (pd.concat(tps).groupby(level=[0, 1]).min().rename("tp") if tps else pd.Series(dtype="datetime64[ns]", name="tp"))
            T = pd.concat([t0, tp], axis=1).reset_index()
            T["t_pass"] = (T.tp - T.t0).dt.total_seconds()
            T[["game_id", "play_id", "t0", "t_pass"]].to_parquet(p)
        out.append(pd.read_parquet(p))
    return pd.concat(out, ignore_index=True)


def matched_receivers(B, T):
    """Nearest tracked route runner to the DB at each break frame (reuses the old notebook 05 cache if present)."""
    rr = pp[(pp.team_abbr == pp.possession_team) & pp.route_ran.notna()][["game_id", "play_id", "nfl_id", "route_ran"]]
    out = []
    for f in sorted(DATA.glob("game_tracking_*.csv")):
        p = CACHE / f"matched_routes_{f.stem}.parquet"
        if not p.exists():
            print(f"matching receivers in {f.name} ...")
            want = B[["game_id", "play_id", "nfl_id", "t_break"]].merge(T[["game_id", "play_id", "t0"]], on=["game_id", "play_id"])
            want["tk"] = (want.t_break * 10).round().astype(int)
            keys = set(zip(want.game_id, want.play_id))
            start = T[["game_id", "play_id", "t0"]]
            frames = []
            for ch in pd.read_csv(f, usecols=["game_id", "play_id", "nfl_id", "time", "x", "y"], chunksize=5_000_000):
                ch = ch[[k in keys for k in zip(ch.game_id, ch.play_id)]]
                if len(ch):
                    ch = ch.merge(start, on=["game_id", "play_id"])
                    ch["tk"] = ((pd.to_datetime(ch.time) - ch.t0).dt.total_seconds() * 10).round().astype(int)
                    frames.append(ch[["game_id", "play_id", "nfl_id", "tk", "x", "y"]])
            fr = pd.concat(frames) if frames else pd.DataFrame(columns=["game_id", "play_id", "nfl_id", "tk", "x", "y"])
            me = want.merge(fr, on=["game_id", "play_id", "nfl_id", "tk"])
            rec = fr.merge(rr, on=["game_id", "play_id", "nfl_id"]).rename(columns={"nfl_id": "rec_id", "x": "rx", "y": "ry"})
            m = me.merge(rec, on=["game_id", "play_id", "tk"])
            m["dist"] = np.hypot(m.x - m.rx, m.y - m.ry)
            m = m.sort_values("dist").drop_duplicates(["game_id", "play_id", "nfl_id", "tk"])
            m[["game_id", "play_id", "nfl_id", "t_break", "rec_id", "route_ran", "dist"]].to_parquet(p)
        out.append(pd.read_parquet(p))
    return pd.concat(out, ignore_index=True)


SUFFIX = re.compile(r"\s+(Jr\.?|Sr\.?|II|III|IV|V)$")


def short_name(n):
    n = SUFFIX.sub("", str(n)).strip()
    parts = n.split(" ", 1)
    return f"{parts[0][0]}.{parts[1]}" if len(parts) == 2 else n


def credited(desc, short):
    """Is the DB named in the play, outside injury and penalty sentences?"""
    text = re.sub(r"[^.]*was injured during the play\.?", "", str(desc))
    text = re.split(r"PENALTY", text)[0]
    return re.search(rf"(?<![\w.]){re.escape(short)}(?![\w])", text) is not None


def fit_ols(formula, d):
    m = smf.ols(formula, data=d)
    return m.fit(cov_type="cluster", cov_kwds={"groups": d.loc[m.data.row_labels, "nfl_id"].to_numpy()})


def fit_logit(formula, d):
    m = smf.glm(formula, data=d, family=sm.families.Binomial())
    return m.fit(cov_type="cluster", cov_kwds={"groups": d.loc[m.data.row_labels, "nfl_id"].to_numpy()})


# --- breaks with style / deviation
GB = bb.wideness(breaks_for(DB_IDS), ["entry"]).merge(games[["game_id", "season", "week"]], on="game_id")
GB["ps"] = GB.nfl_id.astype(str) + "_" + GB.season.astype(str)
GB_ALL = GB.copy()                                            # every break, for the injury side in Section 5 (same as notebook 02)
psm = GB.groupby("ps").wide.agg(["mean", "size"])
psm = psm[psm["size"] >= 30]                                  # a player-season needs 30+ breaks for a stable average
GB = GB[GB.ps.isin(psm.index)].copy()
GB["style_raw"] = GB.ps.map(psm["mean"])
GB["style"] = (GB.style_raw - psm["mean"].mean()) / psm["mean"].std()
GB["dev"] = (GB.wide - GB.style_raw) / (GB.wide - GB.style_raw).std()
GB["speed_kept"] = GB.v_out / GB.v_in
T = play_times()
GB = GB.merge(T[["game_id", "play_id", "t_pass"]], on=["game_id", "play_id"], how="left")
GB["to_throw"] = GB.t_break - GB.t_pass
print(f"{len(GB)} breaks from {GB.nfl_id.nunique()} DBs in {GB.ps.nunique()} player-seasons (30+ breaks each); "
      f"throw time found for {GB.t_pass.notna().mean():.0%} of breaks' plays. "
      f"1 SD of style = {psm['mean'].std():.3f} wideness units; 1 SD of dev = {(GB.wide - GB.style_raw).std():.3f}.")

# %% [markdown]
# ## 1. Break mechanics: does a tighter break keep more speed or turn faster?
#
# All breaks. Outcomes: turn time (Q3), speed kept (exit ÷ entry speed), minimum speed in the break, and peak acceleration out of it. Coefficients are per 1 SD of style and of deviation; negative style/deviation = tighter, so a *positive* coefficient means tighter breaks have *less* of the outcome. Caveat: wideness and these outcomes come from the same few frames of the same path, so some link is built in; the direction and size are what matter.

# %%
rows = []
for y in ["turn_time", "speed_kept", "v_min", "peak_accel"]:
    d = GB.dropna(subset=[y, "style", "dev"])
    d = d[np.isfinite(d[y])]
    m = fit_ols(f"{y} ~ style + dev + C(entry)", d)
    for term in ["style", "dev"]:
        rows.append(dict(outcome=y, term=term, coef=m.params[term], lo=m.conf_int().loc[term, 0], hi=m.conf_int().loc[term, 1],
                         p=m.pvalues[term], mean_outcome=d[y].mean(), n=int(m.nobs)))
MECH = pd.DataFrame(rows).round(4)
display(MECH); MECH.to_csv(OUT / "mechanics.csv", index=False)
q3 = MECH[(MECH.outcome == "turn_time") & (MECH.term == "dev")].iloc[0]

# %% [markdown]
# ## 2. Completions when the DB is the credited defender (Q1)
#
# Pass plays where the DB is named in the description, using his break closest to the throw (1.5 s before to 1.0 s after). Outcome: complete (1) vs. incomplete or intercepted (0), adjusted for air yards and entry type. Also EPA on those plays (descriptive; lower = better for the defense).

# %%
ctx = pp[pp.nfl_id.isin(DB_IDS) & pp.pass_result.isin(["C", "I", "IN"])].copy()
ctx = ctx[ctx.play_nullified_by_penalty.astype(str).str.upper().isin(["N", "FALSE", "0", "NAN"])]
ctx["short"] = ctx.nfl_id.map(pname).map(short_name)
ctx["credited"] = [credited(d, s) for d, s in zip(ctx.play_description, ctx.short)]
ctx["complete"] = (ctx.pass_result == "C").astype(int)
near = GB[GB.to_throw.between(-WIN_BEFORE, WIN_AFTER)].copy()
near["abs_tt"] = near.to_throw.abs()
at_throw = near.sort_values("abs_tt").drop_duplicates(["game_id", "play_id", "nfl_id"])
CRED = ctx[ctx.credited].merge(at_throw, on=["game_id", "play_id", "nfl_id"])
print(f"DB pass plays: {len(ctx)}; credited: {ctx.credited.sum()} ({ctx.credited.mean():.0%}); "
      f"credited with a break at the throw: {len(CRED)} from {CRED.nfl_id.nunique()} DBs; completion rate {CRED.complete.mean():.2f}")
display(CRED.groupby("season").agg(plays=("complete", "size"), completion=("complete", "mean"), dbs=("nfl_id", "nunique")).round(3))
q1 = fit_logit("complete ~ style + dev + C(entry) + pass_length", CRED.dropna(subset=["pass_length"]))
Q1 = pd.DataFrame({"OR": np.exp(q1.params), "lo90": np.exp(q1.conf_int(0.10)[0]), "hi90": np.exp(q1.conf_int(0.10)[1]),
                   "lo95": np.exp(q1.conf_int()[0]), "hi95": np.exp(q1.conf_int()[1]), "p": q1.pvalues}).loc[["style", "dev"]].round(3)
display(Q1)
q1_seasons = {}
for s, d in CRED.dropna(subset=["pass_length"]).groupby("season"):
    if len(d) >= 50 and d.complete.nunique() == 2:
        try:
            q1_seasons[s] = float(np.exp(fit_logit("complete ~ style + dev + C(entry) + pass_length", d).params["style"]))
        except Exception:
            q1_seasons[s] = np.nan
print("Style OR by season:", {k: round(v, 3) for k, v in q1_seasons.items()})
epa = fit_ols("expected_points_added ~ style + dev + C(entry) + pass_length", CRED.dropna(subset=["pass_length", "expected_points_added"]))
print(f"EPA per 1 SD of style: {epa.params['style']:+.3f} (95% CI {epa.conf_int().loc['style', 0]:+.3f} to {epa.conf_int().loc['style', 1]:+.3f}); "
      f"per 1 SD of deviation: {epa.params['dev']:+.3f} (95% CI {epa.conf_int().loc['dev', 0]:+.3f} to {epa.conf_int().loc['dev', 1]:+.3f})")

# %% [markdown]
# ## 3. Receiver separation at the throw (Q2)
#
# Matched-receiver subset: the DB's break at the throw had a tracked route runner within 3 yards at the break frame. Outcome: that receiver's `separation_at_pass_forward`. A small, non-random subset (receivers in the data are the drafted classes), reported as such.

# %%
MR = matched_receivers(GB, T)
S = (at_throw.merge(MR[MR.dist <= 3][["game_id", "play_id", "nfl_id", "t_break", "rec_id", "route_ran"]],
                    on=["game_id", "play_id", "nfl_id", "t_break"])
       .merge(pp[["game_id", "play_id", "nfl_id", "separation_at_pass_forward"]].rename(columns={"nfl_id": "rec_id"}),
              on=["game_id", "play_id", "rec_id"]).dropna(subset=["separation_at_pass_forward"]))
print(f"Matched breaks at the throw with receiver separation: {len(S)} from {S.nfl_id.nunique()} DBs; "
      f"median separation {S.separation_at_pass_forward.median():.2f} yd")
if len(S) >= 30 and S.nfl_id.nunique() >= 10:
    q2 = fit_ols("separation_at_pass_forward ~ style + dev + C(entry)", S)
    Q2 = pd.DataFrame({"coef": q2.params, "lo": q2.conf_int()[0], "hi": q2.conf_int()[1], "p": q2.pvalues}).loc[["style", "dev"]].round(3)
    display(Q2)
    q2_seasons = {s: float(fit_ols("separation_at_pass_forward ~ style + dev + C(entry)", d).params["style"])
                  for s, d in S.groupby("season") if len(d) >= 30 and d.nfl_id.nunique() >= 8}
    print("Style coefficient by season:", {k: round(v, 3) for k, v in q2_seasons.items()})
else:
    q2, Q2, q2_seasons = None, None, {}
    print("Too few matched plays to fit Q2.")

# %% [markdown]
# ## 4. Are tight breakers the better players? (descriptive)
#
# Player level (all seasons pooled, 60+ breaks): average wideness vs. draft slot, career games started, Pro Bowls, snaps per game, and completion rate when credited (15+ credited plays). Spearman correlations; negative = tighter breakers have more of it.

# %%
car = pd.read_csv(DATA / "player_career_successes.csv")
pl = GB.groupby("nfl_id").agg(wide=("wide", "mean"), breaks=("wide", "size"))
pl = pl[pl.breaks >= 60]
snaps = FDB["gl"].groupby("nflId").n_plays.mean().rename("plays_per_game")
cred = CRED.groupby("nfl_id").agg(credited=("complete", "size"), completion=("complete", "mean"))
pl = (pl.join(players.set_index("nfl_id")[["nfl_position", "draft_overall_pick"]])
        .join(car.set_index("nfl_id")[["career_games_started", "pro_bowl_original_ballot"]])
        .join(snaps).join(cred))
rows = []
for c in ["draft_overall_pick", "career_games_started", "pro_bowl_original_ballot", "plays_per_game", "completion"]:
    d = pl[pl.credited >= 15] if c == "completion" else pl
    d = d.dropna(subset=["wide", c])
    if len(d) >= 15:
        r, p = spearmanr(d.wide, d[c])
        rows.append(dict(measure=c, spearman_r=r, p=p, players=len(d)))
PLAYER = pd.DataFrame(rows).round(3)
display(PLAYER); PLAYER.to_csv(OUT / "player_level.csv", index=False)

# %% [markdown]
# ## 5. Verdicts and the trade-off in numbers
#
# Pre-registered verdicts for Q1–Q3, then both sides on one scale: per 1 SD tighter *style*, the change in completion probability on credited plays (from Q1) beside the change in injury odds from notebook 02's season-level signal (`wide_med_lvl`, rebuilt here with the same definitions).

# %%
def one_sided(p, effect, expect_up):
    right = (effect > 0) == expect_up
    return (p / 2 if right else 1 - p / 2), right


v = []
p1, r1 = one_sided(q1.pvalues["style"], q1.params["style"], True)
v.append(dict(question="Q1 completions ~ style", effect=f"OR {np.exp(q1.params['style']):.3f}", p_one_sided=p1, right_way=r1,
              seasons=q1_seasons, season_check=len(q1_seasons) >= 2 and all(x > 1 for x in q1_seasons.values())))
if q2 is not None:
    p2, r2 = one_sided(q2.pvalues["style"], q2.params["style"], True)
    v.append(dict(question="Q2 separation ~ style", effect=f"{q2.params['style']:+.3f} yd", p_one_sided=p2, right_way=r2,
                  seasons=q2_seasons, season_check=len(q2_seasons) >= 2 and all(x > 0 for x in q2_seasons.values())))
else:
    v.append(dict(question="Q2 separation ~ style", effect="not fitted", p_one_sided=1.0, right_way=False, seasons={}, season_check=False))
p3, r3 = one_sided(q3.p, q3.coef, True)
v.append(dict(question="Q3 turn time ~ deviation", effect=f"{q3.coef:+.4f} s", p_one_sided=p3, right_way=r3, seasons={}, season_check=True))
VERD = pd.DataFrame(v)
VERD["p_holm"] = multipletests(VERD.p_one_sided, method="holm")[1]
VERD["tradeoff_shown"] = VERD.right_way & (VERD.p_holm < 0.05) & VERD.season_check
lo90, hi90 = Q1.loc["style", "lo90"], Q1.loc["style", "hi90"]
q1_call = ("trade-off shown" if VERD.loc[0, "tradeoff_shown"] else
           "no meaningful trade-off (90% CI within 0.90-1.11)" if (lo90 >= 0.90 and hi90 <= 1.11) else "inconclusive")
print(f"Q1 verdict: {q1_call} (style OR 90% CI {lo90:.3f} to {hi90:.3f})")
display(VERD.round(4)); VERD.to_csv(OUT / "verdicts.csv", index=False)

# play side, in percentage points: completion probability for a DB 1 SD tighter in style, everything else at its average
Cf = CRED.dropna(subset=["pass_length"]).copy()
base = q1.predict(Cf).mean()
tight = q1.predict(Cf.assign(style=Cf["style"] - 1)).mean()
# injury side: notebook 02's season-level signal, same player-weeks and adjustments
R = bb.player_weeks(FDB, GB_ALL, bs)
inj = bb.glm_fit(R, "wide_med_lvl", "label_onset", bs.ADJUST) if "wide_med_lvl" in R else None
rate = R.label_onset.mean()
if inj:
    sd_sig = R.wide_med_lvl.std()
    odds = rate / (1 - rate) / inj["effect"]                     # 1 SD tighter = divide by the OR per SD wider
    print(f"Injury side (02's wide_med_lvl -> onset): OR {inj['effect']:.3f} per 1 SD wider (p = {inj['p']:.3f}; {inj['events']} onsets); "
          f"weekly onset rate {rate:.3%} -> {odds / (1 + odds):.3%} for 1 SD tighter "
          f"(1 SD of that signal = {sd_sig:.3f} wideness units, vs. {psm['mean'].std():.3f} for style here)")
print(f"Play side (Q1): completion on credited plays {base:.1%} -> {tight:.1%} for a DB 1 SD tighter in style")

# %%
comp = CRED[CRED.complete == 1].dropna(subset=["pass_length", "yards_gained"])
m = fit_ols("yards_gained ~ style + dev + C(entry) + pass_length", comp)
print(len(comp), "catches from", comp.nfl_id.nunique(), "DBs; median yards", comp.yards_gained.median())
print(pd.DataFrame({"coef": m.params, "lo": m.conf_int()[0], "hi": m.conf_int()[1], "p": m.pvalues}).loc[["style", "dev"]].round(2))

# %% [markdown]
# ## 6. Summary of results
#
# 1. The setup line (breaks, player-seasons, throw-time coverage, SD sizes).
# 2. The `MECH` table (Section 1).
# 3. The credited-play line and season table, the `Q1` table, the by-season ORs and the EPA line (Section 2).
# 4. The matched-subset line, `Q2` and its by-season line (Section 3).
# 5. The `PLAYER` table (Section 4).
# 6. The Q1 verdict line, the `VERD` table and the two trade-off lines (Section 5).
#
# All tables are also saved in `outputs/05_tight_on_the_play/`.
