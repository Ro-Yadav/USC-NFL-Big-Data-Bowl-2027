# Big Data Bowl 2027: Ben_EDA

**Question:** can repeated, tracked Combine reps measure the movement tendencies that game tracking links to injury, which one or two attempts can't?

**Argument in five steps**
1. Injury is the most valuable thing a scout could project (about 1 in 4 rookies who play 4+ games get hurt; 19–31% in every draft-round group).
2. The Combine can't provide it: one or two attempts don't measure movement reliably (attempt-to-attempt r = 0.18–0.32), and Combine results don't separate rookies who got hurt.
3. Game tracking shows where injury risk is visible (in-season signal sweeps).
4. More reps make measurement reliable, and reliable measurement makes the injury question answerable.
5. A drill for each position group built on repeated, tracked reps.

The running record of decisions, pre-registrations and results is the findings doc on claude.ai ("BDB 2027 — Combine Movement…").

## Layout

```
USC-NFL-Big-Data-Bowl-2027/
├── data/                         repo data (games, players, player_play, combine and game tracking)
└── Ben_EDA/
    ├── README.md                 this file
    ├── bdb_core.py               shared code: loading, tracking measures, injury definition, controls, Combine measures
    ├── bdb2027_main.ipynb        MAIN: Steps 1–5 in one place (ledger, themes, 0.8 argument, reps per theme, drills) -> outputs/main/
    ├── bdb_reps.py               measurement math for the main notebook: reliability, why 0.8, split-half curves, theme scores, themes map
    ├── bdb_sweep.py              shared sweep machinery: injury labels, player-weeks, the seven checks, tiers
    ├── bdb2027_signal_sweep3.ipynb  in-season signal sweep, all groups (Step 3 evidence) -> outputs/sweep3/
    ├── bdb2027_db_wr_deep_dive.ipynb  DB and receiver deep dive, predictability, Combine drill reliability -> outputs/dbwr/
    ├── bdb2027_dbwr_robustness.ipynb  robustness checks of reaction time and catch-point braking -> outputs/robust/
    ├── bdb2027_reps_evidence.ipynb    reps as the predictor: preseason profiles, rep-dose curve, standardized reps, measurement error, Combine dose -> outputs/reps_evidence/
    ├── bdb_evidence.py           shared code for the reps notebook: rep features for any game type, per-season injury outcomes, profiles, statistics
    ├── check_preseason.py        quick check that each game_tracking file holds preseason plays, and of their quality
    ├── organize_project.py       one-time tidy script (plan first, then --apply)
    ├── external/                 nflverse snapshots (injuries, players)
    ├── tools/                    play viewer and play animation (not used by the analysis; paths need ../../data)
    ├── synthetic/                synthetic data generators (demo/testing only)
    ├── archive/                  everything superseded, kept for the record (notebooks won't run from here)
    │   ├── db_v1/  ol_v1/  early_exploration/
    │   ├── main_v1/              the first main notebook (superseded by the unified bdb2027_main.ipynb)
    │   ├── sweeps/               signal sweep v1 and v2, with their outputs (outputs_sweep_v1, outputs_sweep_v2)
    │   └── outputs/              outputs of other superseded notebooks (cross_position, definitive_checks, ...)
    └── outputs/
        ├── cache/                tracking caches (rebuilt automatically if deleted; slow)
        ├── main/                 tables and figures from bdb2027_main
        ├── sweep3/               signal ledger, heatmaps, forest plot, drill map, case examples
        └── pitch_figures/        figures used in the deck and pitch
```

## Notebooks

| Notebook | Answers | Status |
|---|---|---|
| `bdb2027_main.ipynb` | **Main.** Steps 1–5: injury burden; why the Combine can't provide it (attempts, results vs. injury, reliability); one ledger of every in-season test with tiers, roles and themes; why 0.8, Spearman–Brown on game reps, attenuation on real injuries; reps per theme; existing drill support; proposed drills | Built Nov 23; tested on 2023 tracking + full Combine. Full run pending |
| `bdb2027_signal_sweep3.ipynb` | Evidence: every in-season tracking signal × group × outcome, seven checks (read by main) | Run on real data (2 Verified, 9 Near-verified) |
| `bdb2027_db_wr_deep_dive.ipynb` | Evidence: new DB/receiver measures, triangulation, predictability (read by main) | Run on real data (11 Verified, 24 Near-verified) |
| `bdb2027_dbwr_robustness.ipynb` | Evidence: reaction-time and catch-point robustness (read by main) | Run on real data |
| `bdb2027_reps_evidence.ipynb` | Tier 1: does a measure built from more reps predict injury better? Preseason profiles → that season's injuries (A2), the rep-dose curve (A3), Combine vs. preseason agreement (A4), standardized game reps (B), measurement-error correction (C), dose inside the Combine (D), specification curve, verdicts against the Nov 29 pre-registration | Built Nov 29; tested on 2023. Full run pending |
| `archive/main_v1/…main.ipynb` | First main notebook | Superseded by the unified main |
| `archive/sweeps/…sweep.ipynb`, `…sweep2.ipynb` | Earlier sweeps (v1: 115 tests; v2: 821 tests) | Superseded by v3 |
| `archive/db_v1`, `ol_v1`, `early_exploration` | First DB and OL analyses, exploration | Superseded |

## Running

From `Ben_EDA/`, with `../data/` in place and internet access for nflverse:
- Evidence notebooks first (they build the caches and ledgers): `bdb2027_signal_sweep3.ipynb`, `bdb2027_db_wr_deep_dive.ipynb`, `bdb2027_dbwr_robustness.ipynb`.
- `bdb2027_reps_evidence.ipynb` builds its own caches (`ev_v1_*`); it reads the sweep and deep-dive ledgers only to compare rebuilt signals. First run: about an hour.
- Then `bdb2027_main.ipynb` (a few minutes once the caches exist). It reads `outputs/sweep3/`, `outputs/dbwr/`, `outputs/robust/` and the rep caches; it never changes a tier.
- First runs build caches in `outputs/cache/` (the sweep reads each season's raw tracking once); later runs reuse them.
- Each notebook's last cell prints what to send back for review.

## Conventions

- **Injury (onset):** snap-share change point confirmed on the injury report within a week; illness, rest, personal, non-football and concussion/head excluded. **New listing:** on the report (game status or limited/no practice) with a football injury, not listed in the 2 weeks before; **lower-body listing** is the main test for movement signals.
- **Tests are written down before running** (findings doc), and nulls are reported.
- **Sweep tiers:** Verified (every applicable check passes) > Near-verified (p < 0.05, fails exactly one check, named) > Supported > Exploratory > null. Groups with under 10 injuries are capped at Exploratory.
- **Preseason** (reps notebook): preseason tracking (weeks 0–3, August) is used only in `bdb2027_reps_evidence.ipynb`; `bdb_core` keeps regular season only. nflverse has no preseason injury reports or snaps, and `coverage_assignment` is empty in preseason.
- **Season outcome** (`bdb_evidence.season_outcomes`): games missed with a football injury in a regular season, the same rule as the rookie outcome in `bdb_core` (checked identical on all 392 rookie seasons).
- **Themes** (main notebook): Fade, Consistency across reps, Left/right balance, Break mechanics, Reaction to the ball (drill-measurable); Speed and break exposure, Contact-point braking (game only); line play. Map in `bdb_reps.THEME_OF`.
- **Reps per theme:** one-rep reliability of the base measure from the Combine (attempt 1 vs. 2) × how many more reps the theme score needs than a plain average, from game reps; left/right balance from the Combine directly.
- Units: yards, seconds, yd/s, yd/s², degrees/s. Tracking is 10 frames per second.
