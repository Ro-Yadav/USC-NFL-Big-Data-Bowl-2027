"""
event_study_backpedal.py: what happens to a DB's backpedal breaks in the games before an injury listing?

Lines up every injured DB on the week he was listed (one line per player), plots his backpedal break
wideness in each of the 6 games before it, relative to his own normal that season, and overlays the
average with a 95% band. The same profile is computed around every week that was NOT followed by a
listing, as the comparison ("what a normal stretch of games looks like").

Run from Ben_EDA/ after 02_break_shape_and_injury.ipynb (it reuses the game-break caches):
    python event_study_backpedal.py                      # lower-body listings (default)
    python event_study_backpedal.py --outcome any        # any new listing
    python event_study_backpedal.py --outcome onset      # start of missed time

Outputs (outputs/02_break_shape/): event_study_<outcome>_<corners|safeties|all_dbs>.png, event_study_<outcome>_profiles.csv,
event_study_<outcome>_summary.csv. The printout and the figure are the results.

Definitions (same as the corner run-up signal, wide_ba_chg):
- backpedal wideness of a game = median wideness of his backpedal breaks that game (3+ backpedal breaks needed)
- his normal = median over his earlier games that season, leaving out the last 2 games before the anchor week
  (as in the signal, so the run-up itself doesn't set the baseline); 2+ such games needed
- deviation = game value minus normal; negative = tighter than his normal
- lag k = the k-th game before the anchor week (by games played, so bye weeks don't leave gaps)
Events are the player-weeks the sweep counts as a new listing (label_lower / label_list / label_onset).
Comparison anchors are player-weeks with no new listing and no onset that week.
"""
import sys
sys.path.insert(0, "lib")
import argparse
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import bdb_core as bc
import bdb_sweep as bs
import bdb_breaks as bb

ap = argparse.ArgumentParser()
ap.add_argument("--outcome", default="lower", choices=["lower", "any", "onset", "joint"])
ap.add_argument("--lags", type=int, default=6)
ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args()
LABEL = {"lower": "label_lower", "any": "label_list", "onset": "label_onset", "joint": "label_joint"}[args.outcome]
NAME = {"lower": "lower-body listing", "any": "any new listing", "onset": "start of missed time", "joint": "lower-body joint listing"}[args.outcome]
L, SEED = args.lags, 0
rng = np.random.default_rng(SEED)

DATA, CACHE, OUT = Path("../data"), Path("outputs/cache"), Path("outputs/02_break_shape")
OUT.mkdir(parents=True, exist_ok=True)
games = pd.read_csv(DATA / "games.csv")
players = pd.read_csv(DATA / "players.csv").set_index("nfl_id")
caches = sorted(CACHE.glob("breaks_game_tracking_*.parquet"))
if not caches:
    sys.exit("No game-break caches in outputs/cache/. Run 02_break_shape_and_injury.ipynb first.")
GB = pd.concat([pd.read_parquet(p) for p in caches], ignore_index=True)
GB = bb.wideness(GB.drop(columns=[c for c in GB if c.endswith("_w") or c == "wide"]), ["entry"])
GB = GB.merge(games[["game_id", "season", "week"]], on="game_id")

# one value per player-game: median wideness of backpedal breaks
bp = (GB[GB.entry == "backpedal"].groupby(["nfl_id", "season", "week"]).wide.agg(["median", "size"]).reset_index())
bp = bp[bp["size"] >= 3].rename(columns={"nfl_id": "nflId", "median": "bp"})[["nflId", "season", "week", "bp"]]
BP = {k: g.sort_values("week") for k, g in bp.groupby(["nflId", "season"])}

# player-weeks and labels, exactly as in the sweep
P = bc.Project(data_dir=DATA)
F = P.family("db")
R = bb.player_weeks(F, GB, bs)
R["group"] = np.where(R.position == "CB", "Corners", "Safeties")


EXCL, MIN_NORMAL = 2, 2          # same as the wide_ba_chg signal: his normal leaves out the last 2 games


def profile(pid, season, week):
    """Deviation from his normal in each of the L games before `week` (lag 1 = last game), or a reason it can't be built."""
    g = BP.get((pid, season))
    if g is None:
        return "no game with 3+ backpedal breaks that season"
    prev = g[g.week < week]
    if len(prev) < MIN_NORMAL + EXCL:
        return f"fewer than {MIN_NORMAL + EXCL} games with 3+ backpedal breaks before the listing"
    normal = prev.bp.iloc[:-EXCL].median()
    last = prev.tail(L).bp.to_numpy()[::-1] - normal     # lag 1, 2, ...
    out = np.full(L, np.nan)
    out[:len(last)] = last
    return out


rows, dropped = [], []
for r in R.itertuples():
    ev = getattr(r, LABEL)
    if pd.isna(ev):
        continue
    is_event = ev == 1
    is_control = (ev == 0) and (r.label_list == 0) and (r.label_onset == 0)
    if not (is_event or is_control):
        continue
    pr = profile(r.nflId, r.season, r.week)
    if isinstance(pr, str):
        if is_event:
            dropped.append(dict(player=players.display_name.get(r.nflId, r.nflId), group=r.group, season=r.season, week=r.week, reason=pr))
        continue
    rows.append(dict(nflId=r.nflId, season=r.season, week=r.week, group=r.group, event=int(is_event),
                     **{f"lag{k}": pr[k - 1] for k in range(1, L + 1)}))
DROPPED = pd.DataFrame(dropped)
PR = pd.DataFrame(rows)
if PR.empty or PR.event.sum() == 0:
    sys.exit(f"No {NAME} events with enough backpedal games before them.")
PR["player"] = PR.nflId.map(players.display_name)
LAGS = [f"lag{k}" for k in range(1, L + 1)]
PR.to_csv(OUT / f"event_study_{args.outcome}_profiles.csv", index=False)


def boot_mean(df, col):
    """Mean and 95% interval, resampling players (a player can appear more than once)."""
    v = df[[col, "nflId"]].dropna()
    if len(v) < 2:
        return np.nan, np.nan, np.nan
    ids = v.nflId.unique()
    by = {i: v.loc[v.nflId == i, col].to_numpy() for i in ids}
    bm = [np.mean(np.concatenate([by[i] for i in rng.choice(ids, len(ids))])) for _ in range(args.boot)]
    return v[col].mean(), *np.percentile(bm, [2.5, 97.5])


summ = []
for grp in ["Corners", "Safeties", "All DBs"]:
    d = PR if grp == "All DBs" else PR[PR.group == grp]
    ev, co = d[d.event == 1], d[d.event == 0]
    for lag in LAGS:
        m, lo, hi = boot_mean(ev, lag)
        cm, clo, chi = boot_mean(co.sample(min(len(co), 4000), random_state=SEED), lag)
        # permutation p (one-sided: events tighter than comparison weeks)
        both = d[[lag, "event"]].dropna()
        if both.event.sum() == 0 or (both.event == 0).sum() == 0:
            summ.append(dict(group=grp, lag=int(lag[3:]), events=0)); continue
        obs = both.loc[both.event == 1, lag].mean() - both.loc[both.event == 0, lag].mean()
        vals, isev = both[lag].to_numpy(), both.event.to_numpy() == 1
        perm = []
        for _ in range(2000):
            sh = vals[rng.permutation(len(vals))]
            perm.append(sh[isev].mean() - sh[~isev].mean())
        p = (np.sum(np.array(perm) <= obs) + 1) / (len(perm) + 1)
        summ.append(dict(group=grp, lag=int(lag[3:]), events=int(ev[lag].notna().sum()), event_mean=m, event_lo=lo, event_hi=hi,
                         comparison_mean=cm, comparison_lo=clo, comparison_hi=chi, difference=m - cm, p_one_sided=p))
S = pd.DataFrame(summ)
S.to_csv(OUT / f"event_study_{args.outcome}_summary.csv", index=False)

# ---- figure: every injured player in grey, the average highlighted (one file per position group)
from scipy.interpolate import PchipInterpolator
ACCENT, GREY, MUTED, INK = "#b8233a", "#c9c9c9", "#7c8a99", "#1c2630"
x = np.arange(-L, 0)                      # -6 ... -1 (games before the listing)
xs = np.linspace(-L, -1, 200)


def smooth(y):
    ok = np.isfinite(y)
    if ok.sum() < 2:
        return None, None
    return xs[(xs >= x[ok].min()) & (xs <= x[ok].max())], PchipInterpolator(x[ok], y[ok])(xs[(xs >= x[ok].min()) & (xs <= x[ok].max())])


for grp in ["Corners", "Safeties", "All DBs"]:
    d = PR if grp == "All DBs" else PR[PR.group == grp]
    ev = d[d.event == 1]
    s_ = S[(S.group == grp) & (S.events > 0)].sort_values("lag", ascending=False)
    if ev.empty or s_.empty:
        continue
    fig, ax = plt.subplots(figsize=(11, 6.2))
    dip = ev.lag1 < 0                                    # tighter than his normal in the last game
    for (_, r), dp in zip(ev.iterrows(), dip):
        yv = r[LAGS].to_numpy(dtype=float)[::-1]          # oldest game first
        sx, sy = smooth(yv)
        if sx is not None:
            ax.plot(sx, sy, color="#e08a99" if dp else GREY, lw=2.0 if dp else 1.4, zorder=2 if dp else 1)
    co = d[(d.event == 0) & d.lag1.notna()]
    share_ev, share_co = dip.mean(), (co.lag1 < 0).mean()
    # comparison weeks, dashed
    cx_, cy_ = smooth(s_.comparison_mean.to_numpy(dtype=float))
    if cx_ is not None:
        ax.plot(cx_, cy_, color=MUTED, lw=2.2, ls=(0, (6, 4)), zorder=2)
        cy_lab = cy_[-1]
    # the average before a listing, highlighted
    ex_, ey_ = smooth(s_.event_mean.to_numpy(dtype=float))
    ax.plot(ex_, ey_, color=ACCENT, lw=4, zorder=3)
    ax.scatter(-s_.lag, s_.event_mean, s=90, color=ACCENT, zorder=4, edgecolor="white", linewidth=1.5)
    lo_, hi_ = ax.get_ylim(); gap = 0.14 * (hi_ - lo_)
    ey_lab = ey_[-1]
    if cx_ is not None and abs(ey_lab - cy_lab) < gap:      # keep the two end labels apart
        ey_lab, cy_lab = (cy_lab - gap, cy_lab) if ey_lab <= cy_lab else (cy_lab + gap, cy_lab)
    if cx_ is not None:
        ax.text(-0.85, cy_lab, "weeks with\nno listing", color=MUTED, fontsize=12, va="center", ha="left")
    ax.text(-0.85, ey_lab, f"average before\na listing\n({ev.nflId.nunique()} players)", color=ACCENT, fontsize=13,
            fontweight="bold", va="center", ha="left")
    ax.axhline(0, color=INK, lw=0.8, zorder=0)
    for yy in ax.get_yticks():
        ax.axhline(yy, color="#dddddd", lw=0.8, ls=(0, (1, 3)), zorder=0)
    ax.set_xlim(-L - 0.3, 0.6)
    ax.set_xticks(x); ax.set_xticklabels([f"{-k}" for k in x], fontsize=12)
    ax.set_xlabel("games before the listing", fontsize=12, color="#566170")
    ax.tick_params(axis="y", labelsize=12, colors="#566170"); ax.tick_params(axis="x", colors="#566170", length=0)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#dddddd")
    ax.set_title(f"{grp}: backpedal break shape vs. his own normal before an injury ({NAME})\n", loc="left", fontsize=15,
                 fontweight="bold", color=INK)
    ax.text(0, 1.02, f"each line is one injured player; pink = tighter than his normal in his last game "
            f"({int(dip.sum())} of {len(ev)}, {share_ev:.0%}; ordinary weeks: {share_co:.0%})", transform=ax.transAxes,
            fontsize=12, color="#566170")
    plt.tight_layout()
    tag = grp.lower().replace(" ", "_")
    plt.savefig(OUT / f"event_study_{args.outcome}_{tag}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

# ---- printout
pd.set_option("display.width", 200)
print(f"\nOutcome: {NAME}. Events with enough backpedal games before them:",
      PR[PR.event == 1].groupby("group").nflId.nunique().to_dict(), "players;",
      PR[PR.event == 1].groupby("group").size().to_dict(), "events.")
print("Comparison weeks:", PR[PR.event == 0].groupby("group").size().to_dict())
n_all = int(R[LABEL].sum())
print(f"\n{n_all} {NAME} events in the sweep; {int(PR.event.sum())} have a profile; {len(DROPPED)} dropped:")
if len(DROPPED):
    print(DROPPED.groupby(["group", "reason"]).size().rename("events").reset_index().to_string(index=False))
for grp in ["Corners", "Safeties", "All DBs"]:
    d = PR if grp == "All DBs" else PR[PR.group == grp]
    e1, c1_ = d[(d.event == 1) & d.lag1.notna()], d[(d.event == 0) & d.lag1.notna()]
    if len(e1):
        print(f"{grp}: tighter than normal in the last game before the listing: {int((e1.lag1 < 0).sum())} of {len(e1)} "
              f"({(e1.lag1 < 0).mean():.0%}); ordinary weeks {(c1_.lag1 < 0).mean():.0%}")
print("\nAverage deviation from his own normal (negative = tighter), by games before:")
print(S.round(3).to_string(index=False))
c1 = S[(S.group == "Corners") & (S.lag == 1)].iloc[0]
print(f"\nCorners, last game before the listing: {c1.event_mean:+.2f} (95% {c1.event_lo:+.2f} to {c1.event_hi:+.2f}) "
      f"vs. {c1.comparison_mean:+.2f} in comparison weeks; difference {c1.difference:+.2f}, one-sided p = {c1.p_one_sided:.3f}.")
print("\nInjured players, last game before the listing (most negative first):")
print(PR[PR.event == 1].sort_values("lag1")[["player", "group", "season", "week"] + LAGS[:3]].round(2).to_string(index=False))
print(f"\nSaved figures: {OUT}/event_study_{args.outcome}_<corners|safeties|all_dbs>.png")