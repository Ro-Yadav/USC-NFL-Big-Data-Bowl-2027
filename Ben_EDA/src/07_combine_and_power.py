# %% [markdown]
# # 07 · What the Combine already tells us, and how many classes it would take
#
# | Item | Question | Kind |
# |---|---|---|
# | E | Do standard Combine measures (and today's drill break shape) predict rookie-season outcomes? | Pre-registered |
# | F | How many Combine classes would it take to detect a break-shape injury effect, at today's reliability vs. the extended drill's? | Simulation |
# | F2 | The same at 8 and 16 reps | Simulation |
# | F3 | The same with only the DBs who have a rookie outcome (about 28 per class), including the 90°-only core | Simulation |
#
# **Run** from `Ben_EDA/` after notebook 02 (uses `outputs/cache/`). Each item ends with a summary cell that prints its results. Outputs also go to `outputs/07_combine/`.

# %% [markdown]
# ## Pre-registration (fixed 2026-12-17, before the full-data run)
#
# **Players:** Combine DBs (2023–25 drafts) who appear in the game data. **Rookie season only** (season = draft year), as suggested by USC sports science.
#
# **Outcomes (4):** (1) any lower-body injury listing in the rookie regular season; (2) rookie backpedal break shape (median wideness, players with 50+ backpedal breaks); (3) rookie plays per game; (4) rookie speed kept through cuts (`retention`, mean over games).
#
# **Predictors (5, chosen for coverage):** 10-yard split, vertical jump, broad jump, weight, arm length; z-scored. Short shuttle and three-cone are too sparse (about 20–27% of DBs) for the main model and are reported as a subset.
#
# **E1 models:** one per outcome (logistic for 1, OLS for 2–4), complete cases, HC1 robust SEs. Overall test = likelihood-ratio (1) or F-test (2–4) of the five predictors together. **Rule:** an outcome is "predicted by the Combine" if the overall test survives Holm across the four outcomes *and* the strongest predictor (largest |t|) keeps its sign in every leave-one-draft-class-out fit.
#
# **E2 drill block:** add the player's mean break wideness in the W drill, box drill and backpedal-90° drill to each E1 model (players with all three). **Rule:** "adds information" if the nested test of the three drill terms has p < 0.05 after Holm across outcomes.
#
# **E3 correlation matrix:** Spearman, every Combine variable × every outcome, Benjamini–Hochberg q. Descriptive only.
#
# **Expectation stated now:** mostly nulls, given about 120 DBs.
#
# **F. Power simulation.** Classes of 40 DBs; rookie lower-body listing rate taken from E (outcome 1). Each player has a true risk trait; true effect OR per SD = 1.5 (and, as a second scenario, notebook 02's season-style effect, OR ≈ 2.15 per SD). The trait is measured with reliability ρ, so the observed score correlates √ρ with the trait. ρ values: 0.15 (Teryl Austin drill as run today), 0.47 (W drill), 0.76 (box drill), 0.84 (proposed 12-rep core), 0.92 (proposed 24-rep full). Answer: classes needed for 80% power, one-sided α = 0.05, from 1,000 simulations per point. Descriptive (no pass rule).

# %%
import sys
sys.path.insert(0, "lib")
import warnings
warnings.filterwarnings("ignore")
import re
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr, chi2, norm
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
from IPython.display import display

import bdb_core as bc
import bdb_sweep as bs
import bdb_breaks as bb

pd.set_option("display.width", 200)
DATA, CACHE, OUT = Path("../data"), Path("outputs/cache"), Path("outputs/07_combine")
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(2027)

games = pd.read_csv(DATA / "games.csv")
players = pd.read_csv(DATA / "players.csv")
cr = pd.read_csv(DATA / "combine_results.csv")
P = bc.Project(data_dir=DATA)
F = P.family("db")
DB_IDS = set(F["fam_ids"])
cr = cr[cr.nfl_id.isin(DB_IDS)].copy()
PRED = ["ten_yd_split", "vertical", "broad_jump", "combine_weight", "arm_length"]

# ---- rookie outcomes
lst = bs.listings(F["T"])
lst = lst[lst.part.str.contains(bs.LOWER_BODY)]
rook = cr[["nfl_id", "draft_year"]].rename(columns={"draft_year": "season"})
low = lst.merge(rook.rename(columns={"nfl_id": "nflId"}), on=["nflId", "season"])
cr["inj_rookie"] = cr.nfl_id.isin(low.nflId).astype(int)

caches = sorted(CACHE.glob("breaks_game_tracking_*.parquet"))
assert caches, "No game-break caches in outputs/cache/. Run 02_break_shape_and_injury.ipynb first."
GB = pd.concat([pd.read_parquet(p) for p in caches], ignore_index=True)
GB = bb.wideness(GB.drop(columns=[c for c in GB if c.endswith("_w") or c == "wide"]), ["entry"])
GB = GB.merge(games[["game_id", "season"]], on="game_id")
bpr = (GB[GB.entry == "backpedal"].merge(rook, on=["nfl_id", "season"])
         .groupby("nfl_id").wide.agg(["median", "size"]))
cr["break_shape_rookie"] = cr.nfl_id.map(bpr.loc[bpr["size"] >= 50, "median"])
glr = F["gl"].merge(rook.rename(columns={"nfl_id": "nflId"}), on=["nflId", "season"])
gsum = glr.groupby("nflId").agg(plays_pg=("n_plays", "mean"), speed_kept=("retention", "mean"), games=("n_plays", "size"))
cr["plays_pg_rookie"] = cr.nfl_id.map(gsum.plays_pg)
cr["speed_kept_rookie"] = cr.nfl_id.map(gsum.speed_kept)
cr["played_rookie"] = cr.nfl_id.isin(gsum.index)
# injury outcome only for players who played as rookies (otherwise not at risk in the data)
cr.loc[~cr.played_rookie, "inj_rookie"] = np.nan
OUTC = {"inj_rookie": "logit", "break_shape_rookie": "ols", "plays_pg_rookie": "ols", "speed_kept_rookie": "ols"}

# ---- Combine drill break shape (notebook 02's cache)
cb_path = CACHE / "breaks_combine_all.parquet"
CB = (pd.read_parquet(cb_path) if cb_path.exists()
      else bb.wideness(bb.combine_all_breaks(pd.read_csv(DATA / "combine_tracking.csv"), players), ["drill", "break_no"]))
DRILLS = {"W_DRILL": "w_drill_wide", "BOX_DRILL": "box_drill_wide", "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL": "bp90_wide"}
for d, col in DRILLS.items():
    cr[col] = cr.nfl_id.map(CB[CB.drill == d].groupby("nfl_id").wide.mean())
print(f"Combine DBs in the game data: {len(cr)}; played as rookies: {int(cr.played_rookie.sum())}; "
      f"rookie lower-body listing rate: {cr.inj_rookie.mean():.1%} ({int(cr.inj_rookie.sum())})")
print("coverage:", cr[PRED + list(OUTC) + list(DRILLS.values())].notna().mean().round(2).to_dict())

# %% [markdown]
# ## E1. Standard Combine measures vs. rookie outcomes

# %%
def zs(d, cols):
    d = d.copy()
    for c in cols:
        d[c] = (d[c] - d[c].mean()) / d[c].std()
    return d


def fit(d, y, X, kind):
    Xc = sm.add_constant(d[X], has_constant="add")
    if kind == "logit":
        m = sm.GLM(d[y], Xc, family=sm.families.Binomial()).fit(cov_type="HC1")
        m0 = sm.GLM(d[y], Xc[["const"]], family=sm.families.Binomial()).fit()
        p_all = chi2.sf(2 * (m.llf - m0.llf), len(X))
    else:
        m = sm.OLS(d[y], Xc).fit(cov_type="HC1")
        p_all = m.f_pvalue
    return m, p_all


E1, MODELS = [], {}
for y, kind in OUTC.items():
    d = zs(cr.dropna(subset=PRED + [y]), PRED)
    if len(d) < 30 or (kind == "logit" and d[y].sum() < 5):
        E1.append(dict(outcome=y, n=len(d), note="too few")); continue
    m, p_all = fit(d, y, PRED, kind)
    t = (m.params / m.bse).drop("const")
    top = t.abs().idxmax()
    keeps = []
    for yr in sorted(d.draft_year.unique()):
        dd = d[d.draft_year != yr]
        try:
            keeps.append(np.sign(fit(dd, y, PRED, kind)[0].params[top]) == np.sign(m.params[top]))
        except Exception:
            keeps.append(False)
    MODELS[y] = m
    E1.append(dict(outcome=y, n=len(d), events=int(d[y].sum()) if kind == "logit" else np.nan, p_overall=p_all,
                   strongest=top, coef=m.params[top], p_strongest=m.pvalues[top], sign_stable=all(keeps),
                   r2=(m.rsquared if kind == "ols" else np.nan)))
E1 = pd.DataFrame(E1).reindex(columns=["outcome", "n", "events", "p_overall", "strongest", "coef", "p_strongest", "sign_stable", "r2", "note"])
ok = E1.p_overall.notna()
E1["p_holm"] = np.nan
if ok.any():
    E1.loc[ok, "p_holm"] = multipletests(E1.loc[ok, "p_overall"], method="holm")[1]
E1["predicted"] = (E1.p_holm < 0.05) & (E1.sign_stable == True)
display(E1.round(4)); E1.to_csv(OUT / "E1_models.csv", index=False)
for y, m in MODELS.items():
    print(f"\n{y}:"); print(pd.DataFrame({"coef": m.params, "lo": m.conf_int()[0], "hi": m.conf_int()[1], "p": m.pvalues}).round(3).to_string())

# %% [markdown]
# ## E2. Does today's drill break shape add anything?

# %%
DCOLS = list(DRILLS.values())
E2 = []
for y, kind in OUTC.items():
    d = zs(cr.dropna(subset=PRED + DCOLS + [y]), PRED + DCOLS)
    if len(d) < 30 or (kind == "logit" and d[y].sum() < 5):
        E2.append(dict(outcome=y, n=len(d), note="too few")); continue
    m0, _ = fit(d, y, PRED, kind)
    m1, _ = fit(d, y, PRED + DCOLS, kind)
    if kind == "logit":
        p = chi2.sf(2 * (m1.llf - m0.llf), len(DCOLS))
    else:
        r0, r1 = m0.ssr, m1.ssr
        df1, df2 = len(DCOLS), m1.df_resid
        from scipy.stats import f as fdist
        p = fdist.sf(((r0 - r1) / df1) / (r1 / df2), df1, df2)
    E2.append(dict(outcome=y, n=len(d), p_drills=p, **{c: m1.params[c] for c in DCOLS}))
E2 = pd.DataFrame(E2).reindex(columns=["outcome", "n", "p_drills", *DCOLS, "note"])
ok = E2.p_drills.notna()
E2["p_holm"] = np.nan
if ok.any():
    E2.loc[ok, "p_holm"] = multipletests(E2.loc[ok, "p_drills"], method="holm")[1]
E2["adds"] = E2.p_holm < 0.05
display(E2.round(4)); E2.to_csv(OUT / "E2_drill_block.csv", index=False)

# %% [markdown]
# ## E3. Correlation matrix (descriptive)

# %%
VARS = ["combine_height", "combine_weight", "hand_size", "arm_length", "wing_span", "ten_yd_split", "forty", "vertical",
        "broad_jump", "three_cone", "short_shuttle", "bench_reps"] + DCOLS
rows = []
for v in VARS:
    for y in OUTC:
        d = cr[[v, y]].dropna()
        if len(d) >= 15 and d[y].nunique() > 1:
            r, p = spearmanr(d[v], d[y])
            rows.append(dict(variable=v, outcome=y, r=r, p=p, n=len(d)))
E3 = pd.DataFrame(rows, columns=["variable", "outcome", "r", "p", "n"])
E3["q"] = multipletests(E3.p, method="fdr_bh")[1] if len(E3) else []
E3.to_csv(OUT / "E3_correlations.csv", index=False)
if len(E3):
    M = E3.pivot(index="variable", columns="outcome", values="r").reindex(VARS)
    fig, ax = plt.subplots(figsize=(7, 7))
    im = ax.imshow(M.to_numpy(dtype=float), cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, rotation=30, ha="right")
    ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M.iat[i, j]):
                ax.text(j, i, f"{M.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.6, label="Spearman r")
    ax.set_title("Combine measures vs. rookie outcomes (DBs)")
    fig.tight_layout(); fig.savefig(OUT / "E3_correlations.png", dpi=150); plt.show()

# %%
# Summary: E
print("E. COMBINE VS. ROOKIE OUTCOMES")
print(f"Combine DBs {len(cr)}, played as rookies {int(cr.played_rookie.sum())}, rookie lower-body listing rate {cr.inj_rookie.mean():.1%} ({int(cr.inj_rookie.sum())})")
print("E1 (5 standard measures):")
for r in E1.itertuples():
    if pd.isna(getattr(r, "p_overall", np.nan)):
        print(f"   {r.outcome:<20} n {r.n}: too few"); continue
    print(f"   {r.outcome:<20} n {r.n:<4} overall p {r.p_overall:.4f} holm {r.p_holm:.4f} | strongest {r.strongest} "
          f"coef {r.coef:+.3f} p {r.p_strongest:.4f} sign-stable {r.sign_stable} | predicted: {r.predicted}")
print("E2 (adding W, box, 90-degree drill break shape):")
for r in E2.itertuples():
    if pd.isna(getattr(r, "p_drills", np.nan)):
        print(f"   {r.outcome:<20} n {r.n}: too few"); continue
    print(f"   {r.outcome:<20} n {r.n:<4} drills p {r.p_drills:.4f} holm {r.p_holm:.4f} adds: {r.adds}")
print("E3 strongest correlations (|r|, BH q):")
for r in E3.reindex(E3.r.abs().sort_values(ascending=False).index).head(10).itertuples():
    print(f"   {r.variable:<16} vs {r.outcome:<20} r {r.r:+.2f} n {r.n:<4} p {r.p:.4f} q {r.q:.3f}")
print(f"E3 correlations with q < 0.10: {int((E3.q < 0.10).sum())} of {len(E3)}")

# %% [markdown]
# ## F. Power simulation: classes needed

# %%
P0 = float(cr.inj_rookie.mean()) if cr.inj_rookie.notna().sum() else 0.15
CLASS = 40
RHOS = {"Teryl Austin 2 today": 0.15, "W drill today": 0.47, "Box drill today": 0.76, "Proposed core (12 reps)": 0.84,
        "Proposed full (24 reps)": 0.92}
EFFECTS = {"OR 1.5 per SD": 1.5, "OR 2.15 per SD (02 style effect)": 1 / 0.465}
N_SIM = 1000


def power(n, rho, OR, p0=P0, nsim=N_SIM):
    """Share of simulated studies of n players where the observed score's logistic slope is positive with one-sided p < 0.05."""
    b1, b0 = np.log(OR), np.log(p0 / (1 - p0))
    hits = 0
    for _ in range(nsim):
        t = RNG.standard_normal(n)
        y = RNG.random(n) < 1 / (1 + np.exp(-(b0 + b1 * t)))
        x = np.sqrt(rho) * t + np.sqrt(1 - rho) * RNG.standard_normal(n)
        if y.sum() < 2 or y.sum() > n - 2:
            continue
        # one Newton fit with a score test is fast and close to the Wald test at these sizes
        xc = x - x.mean()
        p = y.mean()
        z = (xc @ (y - p)) / np.sqrt(p * (1 - p) * (xc @ xc))
        hits += z > norm.ppf(0.95)
    return hits / nsim


def classes_needed(rho, OR, max_classes=60):
    """Smallest number of classes with power >= 0.8, by bisection on classes."""
    lo, hi = 1, max_classes
    if power(hi * CLASS, rho, OR) < 0.8:
        return np.nan
    while lo < hi:
        mid = (lo + hi) // 2
        if power(mid * CLASS, rho, OR) >= 0.8:
            hi = mid
        else:
            lo = mid + 1
    return lo


FT = pd.DataFrame([dict(effect=e, measure=k, reliability=rho, classes=classes_needed(rho, OR))
                   for e, OR in EFFECTS.items() for k, rho in RHOS.items()])
FT["years_at_1_class_per_year"] = FT.classes
display(FT); FT.to_csv(OUT / "F_power.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4))
for e in EFFECTS:
    d = FT[FT.effect == e]
    ax.plot(d.reliability, d.classes, marker="o", label=e)
ax.set_xlabel("reliability of the break-shape score"); ax.set_ylabel("Combine classes for 80% power (cap 60)")
ax.legend(frameon=False); ax.set_title(f"Classes of {CLASS} DBs, rookie listing rate {P0:.0%}")
fig.tight_layout(); fig.savefig(OUT / "F_power.png", dpi=150); plt.show()

# %%
# reliability per SD
print(f"F. POWER: classes of {CLASS} DBs, rookie lower-body listing rate {P0:.1%}, 80% power, one-sided 0.05, {N_SIM} sims per point (blank = more than 60)")
for r in FT.itertuples():
    c = "more than 60" if pd.isna(r.classes) else int(r.classes)
    print(f"   {r.effect:<32} {r.measure:<26} reliability {r.reliability:.2f}: {c} classes")

# %% [markdown]
# ## F2. Classes needed at 8 and 16 reps
#
# Added 2026-12-23 after the core changed from 12 reps to 8: the same simulation at the 8-rep reliabilities (0.78 worst case, 0.93 best) and 16 reps (0.88).

# %%
# F2. Classes needed at 8 and 16 reps
R8 = {"8-rep core, worst (0.31)": 0.78, "8-rep core, best (0.62)": 0.93, "16 reps, worst (0.31)": 0.88}
for e, OR in EFFECTS.items():
    for k, rho in R8.items():
        c = classes_needed(rho, OR)
        print(f"{e:<32} {k:<26} rho {rho:.2f}: {c} classes")

# %% [markdown]
# ## F3. 28 usable DBs per class, and the 90°-only core
#
# Added 2026-12-25 after the partner review. F and F2 assume all 40 DBs in a class have a rookie outcome; in this sample only about 70% do, so F3 uses the share actually observed. It also covers the 90°-only core (4 left + 4 right): its worst case depends on how much left and right breaks share (notebook 09, part 4). Same simulation as F; with 1,000 simulations per point, counts can move by about one class between runs.

# %%
SHARE = float(cr.inj_rookie.notna().mean()) if "inj_rookie" in cr else 0.70
CLASS = int(round(40 * SHARE))
RHOS3 = {"Teryl Austin 2 today": 0.15, "W drill today": 0.47, "Box drill today": 0.76,
         "90° core, worst, left and right unrelated": 0.64, "90° core, worst, halfway": 0.73,
         "90° core, worst, one trait": 0.78, "90° core, best": 0.93}
F3 = pd.DataFrame([dict(effect=e, measure=k, reliability=rho, classes=classes_needed(rho, OR))
                   for e, OR in EFFECTS.items() for k, rho in RHOS3.items()])
print(f"F3. POWER: {SHARE:.0%} of DBs have a rookie outcome -> {CLASS} usable DBs per class; rookie listing rate {P0:.1%}; 80% power, one-sided 0.05")
for r in F3.itertuples():
    c = "more than 60" if pd.isna(r.classes) else int(r.classes)
    print(f"   {r.effect:<32} {r.measure:<42} reliability {r.reliability:.2f}: {c} classes")
F3.to_csv(OUT / "F3_power_usable_per_class.csv", index=False)
CLASS = 40
