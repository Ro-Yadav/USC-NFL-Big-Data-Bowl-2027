# %% [markdown]
# # 09 · Reliability and drill checks added after the Dec 25 review
#
# Each part answers one point from the partner review and gives the number the deck now uses.
#
# | Part | Question | Deck |
# |---|---|---|
# | 1 | How reliable is a season of game breaks, with the same players in every row? | slides 11, 16, 21 |
# | 2 | Do today's Combine drills track a DB's game break shape? | slides 12, 20, 23 |
# | 3 | How sure is the one-break agreement borrowed from the W and box drills? | slides 14, 16 |
# | 4 | Do different break types measure the same thing, and what does that do to the 8-rep core? | slides 14–16 |
# | 5 | Does the 90° drill capture a 90° turn? | slide 14 |
# | 6 | How many DBs in the film labels T-step? | slide 4 |
#
# **Run** from `Ben_EDA/` after notebooks 01 and 02 (uses `outputs/cache/breaks_combine_all.parquet` and the game-break caches). A few minutes. Outputs go to `outputs/09_reliability/`.
#
# Parts 1–2 port the partner's reproduction checks (`test_english/07` and `08`) into this folder's code. Part 4's scenarios use the composite-reliability formula below; they are planning numbers, and the pilot measures the real ones.

# %%
import sys
sys.path.insert(0, "lib")
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display

import bdb_breaks as bb
import bdb_reps as br

pd.set_option("display.width", 200)
DATA, CACHE, OUT = Path("../data"), Path("outputs/cache"), Path("outputs/09_reliability")
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(2027)
N_REPEAT, N_BOOT = 500, 1000
sb = br.spearman_brown

games = pd.read_csv(DATA / "games.csv")
players = pd.read_csv(DATA / "players.csv").set_index("nfl_id")
GB = pd.concat([pd.read_parquet(p) for p in sorted(CACHE.glob("breaks_game_tracking_*.parquet"))], ignore_index=True)
GB = bb.wideness(GB.drop(columns=[c for c in GB if c.endswith("_w") or c == "wide"]), ["entry"]).merge(games[["game_id", "season"]], on="game_id")
GB = GB.dropna(subset=["wide"])
GB["ps"] = GB.nfl_id.astype(str) + "_" + GB.season.astype(str)
CB = pd.read_parquet(CACHE / "breaks_combine_all.parquet")
if "wide" not in CB:
    CB = bb.wideness(CB, ["drill"])
print(f"game breaks {len(GB)} ({GB.ps.nunique()} player-seasons); Combine breaks {len(CB)} ({CB.nfl_id.nunique()} players)")

# %% [markdown]
# ## 1. Game reliability with the same players in every row
#
# The earlier table (notebook 03) drew 100, 200 and 400 breaks from different sets of player-seasons, so its rows can't be compared. Here one set is fixed (at least `least` breaks each), k breaks are drawn per player, the two halves are correlated and stepped up to k with Spearman–Brown, averaged over 500 draws. Intervals resample players.

# %%
W = {p: g.wide.to_numpy() for p, g in GB.groupby("ps")}


def halves(ids, k, n=N_REPEAT):
    A = np.empty((n, len(ids))); Bm = A.copy()
    for j, p in enumerate(ids):
        w = W[p]
        for i in range(n):
            x = RNG.choice(w, k, replace=False)
            A[i, j], Bm[i, j] = x[: k // 2].mean(), x[k // 2:].mean()
    return A, Bm


def rowcorr(A, Bm):
    a = A - A.mean(1, keepdims=True); b = Bm - Bm.mean(1, keepdims=True)
    return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1))


res = []
for least, ks in [(400, [50, 100, 200, 400]), (200, [50, 100, 200]), (100, [50, 100])]:
    ids = [p for p, w in W.items() if len(w) >= least]
    if len(ids) < 10:
        print(f"fewer than 10 player-seasons with at least {least} breaks; skipped")
        continue
    pl = np.array([p.split("_")[0] for p in ids]); up = np.unique(pl)
    where = {u: np.flatnonzero(pl == u) for u in up}
    picks = [np.concatenate([where[u] for u in RNG.choice(up, len(up))]) for _ in range(N_BOOT)]
    for k in ks:
        A, Bm = halves(ids, k)
        bt = np.array([sb(rowcorr(A[:60][:, i], Bm[:60][:, i]).mean(), 2) for i in picks])
        res.append(dict(players_with_at_least=least, player_seasons=len(ids), breaks=k,
                        reliability=sb(rowcorr(A, Bm).mean(), 2), low=np.percentile(bt, 2.5), high=np.percentile(bt, 97.5)))
REL = pd.DataFrame(res); display(REL.round(3)); REL.to_csv(OUT / "1_game_reliability_fixed_players.csv", index=False)
top = REL[REL.breaks == REL.players_with_at_least].sort_values("breaks").iloc[-1]
r1 = br.single_rep_r(top.reliability, int(top.breaks))
print(f"one-break reliability implied by {int(top.breaks)} breaks: {r1:.4f}; breaks for 0.8: about {br.reps_for(r1):.0f}")
GB["half"] = GB.groupby("ps").game_id.rank(method="dense").astype(int) % 2
for least in [100, 200, 400]:
    d = GB[GB.groupby("ps").wide.transform("size") >= least]
    hh = d.groupby(["ps", "half"]).wide.mean().unstack().dropna()
    print(f"odd vs. even games, players with at least {least} breaks ({len(hh)}): reliability {sb(hh[0].corr(hh[1]), 2):.3f}")

# %% [markdown]
# ## 2. Do today's drills track game break shape?
#
# Rank correlation between each DB's Combine wideness and his mean game wideness (at least 50 breaks), 95% interval from resampling players. The ceiling is √(drill reliability × game reliability), with game reliability 0.4.

# %%
DR = {"W drill (breaks 1, 3)": ("W_DRILL", [1, 3], .47), "Box drill (corners 2, 3)": ("BOX_DRILL", [2, 3], .76),
      "90° drill (1 rep)": ("BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL", [1], .31)}
dy = players.draft_year
bp = GB[GB.entry == "backpedal"]
GAME = {"all breaks": GB, "backpedal breaks": bp, "rookie-year backpedal breaks": bp[bp.season == bp.nfl_id.map(dy)]}
rows = []
for gn, g in GAME.items():
    a = g.groupby("nfl_id").wide.agg(["mean", "size"]); a = a[a["size"] >= 50]["mean"]
    for dn, (d, brk, rel) in DR.items():
        m = pd.concat([CB[(CB.drill == d) & CB.break_no.isin(brk)].groupby("nfl_id").wide.mean().rename("a"), a.rename("b")], axis=1).dropna()
        f = lambda z: z.a.corr(z.b, method="spearman")
        lo, hi = np.percentile([f(m.iloc[RNG.integers(0, len(m), len(m))]) for _ in range(2000)], [2.5, 97.5])
        rows.append(dict(game=gn, drill=dn, players=len(m), correlation=f(m), low=lo, high=hi, ceiling=(rel * .4) ** .5))
DG = pd.DataFrame(rows); display(DG.round(2)); DG.to_csv(OUT / "2_drill_vs_game.csv", index=False)

# %% [markdown]
# ## 3. One-break agreement in today's drills, with intervals
#
# The deck's one-rep range (0.31–0.62) is borrowed from the W drill (breaks 1 and 3) and the box drill (corners 2 and 3); the 90° drill gives one break per rep, so its own value can't be estimated. Both pairs are breaks within the same rep, so they may run higher than separate reps would.

# %%
def pair_r(drill, b1, b2):
    w = CB[(CB.drill == drill) & CB.break_no.isin([b1, b2])].pivot_table(index=["nfl_id", "attempt"], columns="break_no", values="wide").dropna()
    w = w.groupby(level=0).first()
    r = w[b1].corr(w[b2])
    bt = [w.iloc[RNG.integers(0, len(w), len(w))].pipe(lambda z: z[b1].corr(z[b2])) for _ in range(2000)]
    return len(w), r, *np.percentile(bt, [2.5, 97.5])


rows = []
for name, (drill, b1, b2) in {"W drill, breaks 1 and 3": ("W_DRILL", 1, 3), "Box drill, corners 2 and 3": ("BOX_DRILL", 2, 3)}.items():
    n, r, lo, hi = pair_r(drill, b1, b2)
    rows.append(dict(pair=name, players=n, one_break_r=r, low=lo, high=hi,
                     eight_reps=sb(r, 8), eight_low=sb(max(lo, 0.001), 8), eight_high=sb(hi, 8)))
ONE = pd.DataFrame(rows); display(ONE.round(2)); ONE.to_csv(OUT / "3_one_break_agreement.csv", index=False)
print(f"one break must agree with the next at {0.8 / (8 - 7 * 0.8):.3f} or better for 8 reps to reach 0.8")

# %% [markdown]
# ## 4. Do break types measure the same thing?
#
# Correlations between break types within a drill (per player, first attempt). Then the reliability of an 8-rep core under three assumptions about how much the parts share (c = correlation of their true scores: 0 unrelated, 0.5 halfway, 1 one trait). For k parts each of reliability ρ, the composite's reliability is (kρ + k(k−1)cρ) / (k + k(k−1)cρ).

# %%
for drill in ["W_DRILL", "BOX_DRILL"]:
    w = CB[CB.drill == drill].pivot_table(index=["nfl_id", "attempt"], columns="break_no", values="wide").groupby(level=0).first()
    print(f"{drill}: correlations between break numbers (n = {len(w)})")
    display(w.corr().round(2))


def composite(rho_part, k, c):
    return (k * rho_part + k * (k - 1) * c * rho_part) / (k + k * (k - 1) * c * rho_part)


rows = []
for design, k, m in [("90° only: 4 left + 4 right", 2, 4), ("90° and 135°, both sides: 2 reps each", 4, 2)]:
    for c, cname in [(0, "unrelated"), (0.5, "halfway"), (1, "one trait")]:
        rows.append(dict(design=design, parts_share=cname,
                         worst=composite(sb(0.31, m), k, c), best=composite(sb(0.62, m), k, c)))
SC = pd.DataFrame(rows); display(SC.round(2)); SC.to_csv(OUT / "4_core_scenarios.csv", index=False)

# %% [markdown]
# ## 5. Does the 90° drill capture a 90° turn?
#
# Measured turn angle at each detected break: the 90° drill against backpedal breaks in games. A median well under 90° means players round the turn or the detector catches only part of it; check a few reps in `tools/bdb2027_play_viewer.ipynb` before saying the drill captures the movement.

# %%
d90 = CB[CB.drill == "BACK_PEDAL_AND_90_DEGREE_BREAK_TO_BALL"]
for name, s in {"90° drill": d90.turn_angle, "game backpedal breaks": bp.turn_angle}.items():
    s = s.dropna()
    print(f"{name:<22} n {len(s):>6}  median {s.median():5.1f}°  IQR {s.quantile(.25):5.1f}–{s.quantile(.75):5.1f}°  share ≥ 75°: {(s >= 75).mean():.0%}")

# %% [markdown]
# ## 6. T-step film labels
#
# All three label files merged by player (a player labelled twice keeps one label; disagreements are printed).

# %%
INP = Path("inputs")
src = []
if (INP / "film_labels_players.csv").exists():
    src.append(pd.read_csv(INP / "film_labels_players.csv")[["player", "label"]])
if (INP / "film_labels.csv").exists():
    src.append(pd.read_csv(INP / "film_labels.csv")[["player", "label"]])
if (INP / "db_w_drill_players.csv").exists():
    src.append(pd.read_csv(INP / "db_w_drill_players.csv").rename(columns={"film_label": "label"})[["player", "label"]])
L = pd.concat(src).dropna(subset=["label"])
per = L.groupby("player").label.agg(lambda s: "/".join(sorted(set(s))))
print(f"labelled DBs: {len(per)}; T-step: {(per == 'T').sum()}; other: {(per != 'T').sum()}")
if (per.str.contains('/')).any():
    print("disagreements:", per[per.str.contains('/')].to_dict())
per.rename("label").to_csv(OUT / "6_tstep_labels_merged.csv")
