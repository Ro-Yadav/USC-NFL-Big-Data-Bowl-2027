# Big Data Bowl 2027: Ben_EDA

**Question:** can repeated, tracked Combine reps measure the movement traits that game tracking links to injury, when one or two attempts can't? The worked example is break shape in defensive backs: DBs who break tighter than usual get hurt more, and the Combine can't measure it today.

**The argument, one notebook per part**

| Notebook | Step | What it shows | Outputs |
|---|---|---|---|
| `01_injury_and_combine.ipynb` | 1–2 | Injury burden for rookies; the Combine gives 1–2 attempts, its results don't separate rookies who got hurt, one attempt isn't reliable; break shape in Combine drills (survey, same-type agreement, cross-drill) and Combine break shape vs. NFL injury | `outputs/01_injury_and_combine/` |
| `02_break_shape_and_injury.ipynb` | 3 | Every DB game break; in-season sweep with seven checks and tiers; robustness (role, leave one out, like with like, rank); generalization (13 definitions, positions and receivers, seasons, GEE, dose, reps, mechanism); season carry-over; case studies | `outputs/02_break_shape/` |
| `03_reps_and_drill.ipynb` | 4–5 | Why 0.8; the Combine's break-shape reliability today; game breaks vs. Spearman–Brown (they stall); better measurement → better injury prediction (signals rebuilt from k breaks per game); breaks needed for 0.8; the tracked break-shape block; the argument in numbers | `outputs/03_reps_and_drill/` |
| `04_appendix_tstep.ipynb` | appendix | Can tracking spot the T-step? (No.) Film-label workflow | `outputs/04_tstep/` |

The running record of decisions, pre-registrations and results is the findings doc on claude.ai; the write-up is the report "Break shape and injury in defensive backs".

## Layout

```
USC-NFL-Big-Data-Bowl-2027/
├── data/                          repo data (games, players, player_play, combine and game tracking)
└── Ben_EDA/
    ├── README.md
    ├── 01_injury_and_combine.ipynb
    ├── 02_break_shape_and_injury.ipynb
    ├── 03_reps_and_drill.ipynb
    ├── 04_appendix_tstep.ipynb
    ├── lib/                       shared code (each notebook adds lib/ to the import path)
    │   ├── bdb_core.py            loading, tracking measures, injury definitions, controls, Combine measures
    │   ├── bdb_sweep.py           player-weeks, injury labels, the seven checks, tiers
    │   ├── bdb_reps.py            reliability math: Spearman–Brown, why 0.8, split-half curves, Combine attempt reliability
    │   ├── bdb_breaks.py          break detection, wideness, game-level measures, break signals, models, case-study paths
    │   └── bdb_tstep.py           resampling, break features, split-half, small stats helpers (and the T-step work)
    ├── inputs/                    hand-made inputs: film_labels_players.csv, film_labels.csv
    ├── outputs/
    │   ├── cache/                 tracking caches (rebuilt automatically if deleted; slow)
    │   ├── 01_injury_and_combine/  02_break_shape/  03_reps_and_drill/  04_tstep/
    │   └── pitch_figures/         figures used in the deck
    ├── external/  tools/  synthetic/
    └── archive/                   everything superseded, kept for the record (won't run from there)
        └── 2026-12-08_before_reorg/   bdb2027_main, _breaks, _breaks_general, _tstep notebooks, their modules and outputs
```

## Running

From `Ben_EDA/`, with `../data/` in place:
1. `01_injury_and_combine.ipynb`: a few minutes; builds the Combine break cache.
2. `02_break_shape_and_injury.ipynb`: about half an hour on the full data (the first run extracts DB and receiver game breaks, several minutes per season each, then reuses `outputs/cache/`).
3. `03_reps_and_drill.ipynb`: 15–30 minutes (Section 4d rebuilds the signals many times; lower `N_DRAWS` to speed it up). Reads the summaries of 01 and 02.
4. `04_appendix_tstep.ipynb`: only when film labels change.

Each notebook's last cell prints what to send back.

## Where the old notebooks went

| Old | Now |
|---|---|
| `bdb2027_main.ipynb` Steps 1–2 | 01 |
| `bdb2027_main.ipynb` Step 4a–4b (why 0.8, Spearman–Brown on game reps) | 03 (4a, 4f) |
| `bdb2027_main.ipynb` Step 3 (all-group ledger and themes), 4c–4d, 5 (themes per group) | archived: built on the earlier all-position sweeps; 03's 4d replaces 4c with the break-shape signals |
| `bdb2027_breaks.ipynb` Sections 1, 2, 6 | 01 (2d, 2e) |
| `bdb2027_breaks.ipynb` Sections 3–5, 8 | 02 (1–3, 5) |
| `bdb2027_breaks_general.ipynb` | 02 (4, 6) and 03 (4c, 4e, 5) |
| `bdb2027_tstep.ipynb` | 04 |
| `bdb2027_reps_evidence.ipynb`, sweep and deep-dive notebooks | already in `archive/` |

## Conventions

- **Injury (onset):** snap-share change point confirmed on the injury report within a week; illness, rest, personal, non-football and concussion/head excluded. **New listing:** on the report with a football injury, not listed in the 2 weeks before; lower-body, lower-body joint, soft-tissue and knee listings are subsets.
- **Break:** a swing of at least 45° in direction of travel within about a second, entered at 1.5 yd/s or more, found from turning-rate peaks. **Wideness:** tightest radius (log) and corner rounding, each adjusted for entry speed and turn angle (within entry type in games, within drill and break position at the Combine), z-scored and averaged. Positive = wider.
- **Tests are written down before running** (findings doc), and nulls are reported. Sweep tiers: Verified > Near-verified > Supported > Exploratory.
- Units: yards, seconds, yd/s, degrees. Tracking is 10 frames per second.
