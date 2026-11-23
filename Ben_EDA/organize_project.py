"""
organize_project.py: tidy Ben_EDA/ into the layout described in README.md.

Run from Ben_EDA/:
    python organize_project.py            # show the plan, change nothing
    python organize_project.py --apply    # do it

Safe by design: it only moves files (never deletes), never overwrites (a clash gets a "_2" suffix),
skips anything that isn't there, and leaves the active notebooks, bdb_core.py, data paths and caches where
the code expects them. Archived notebooks are kept for the record; they won't run from archive/ without
fixing their relative paths, and they don't need to.
"""
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
APPLY = "--apply" in sys.argv

# (source, destination) relative to Ben_EDA/
MOVES = [
    # superseded sweep notebooks and their outputs -> archive/sweeps (v3 replaces both)
    ("bdb2027_signal_sweep.ipynb", "archive/sweeps/bdb2027_signal_sweep.ipynb"),
    ("bdb2027_signal_sweep2.ipynb", "archive/sweeps/bdb2027_signal_sweep2.ipynb"),
    ("outputs/sweep", "archive/sweeps/outputs_sweep_v1"),
    ("outputs/sweep2", "archive/sweeps/outputs_sweep_v2"),
    # play tools: not part of the analysis right now (fix "../data" -> "../../data" inside them before using from tools/)
    ("bdb2027_play_viewer.ipynb", "tools/bdb2027_play_viewer.ipynb"),
    ("play_viz.ipynb", "tools/play_viz.ipynb"),
    # helper module next to the other synthetic generators (bdb_core already puts synthetic/ on the import path)
    ("synthetic_projection.py", "synthetic/synthetic_projection.py"),
    # outputs from superseded notebooks -> archive/outputs
    ("outputs/cross_position", "archive/outputs/cross_position"),
    ("outputs/definitive_checks", "archive/outputs/definitive_checks"),
    ("outputs/injury_prediction", "archive/outputs/injury_prediction"),
    ("outputs/projection", "archive/outputs/projection"),
    ("outputs/rookie_injury", "archive/outputs/rookie_injury"),
]

# outputs/cross_position used to hold the game-rep caches; bdb_core now reads outputs/cache first.
CACHE_FILES = {"db_cutting_reps.parquet": "db_reps.parquet", "receivers_cutting_reps.parquet": "receivers_reps.parquet",
               "ol_burst_reps.parquet": "ol_reps.parquet", "front7_burst_reps.parquet": "front7_reps.parquet"}


def free(dst: Path) -> Path:
    if not dst.exists():
        return dst
    i = 2
    while (dst.with_name(f"{dst.stem}_{i}{dst.suffix}")).exists():
        i += 1
    return dst.with_name(f"{dst.stem}_{i}{dst.suffix}")


def main():
    print(("APPLYING" if APPLY else "PLAN ONLY (run with --apply to move files)") + f" in {HERE}\n")
    # 1. make sure the rep caches live in outputs/cache before cross_position is archived
    cache, old = HERE / "outputs/cache", HERE / "outputs/cross_position"
    for new_name, old_name in CACHE_FILES.items():
        if not (cache / new_name).exists() and (old / old_name).exists():
            print(f"copy  outputs/cross_position/{old_name} -> outputs/cache/{new_name}  (keeps bdb_core from rebuilding it)")
            if APPLY:
                cache.mkdir(parents=True, exist_ok=True)
                shutil.copy2(old / old_name, cache / new_name)
    # 2. moves
    for src, dst in MOVES:
        s, d = HERE / src, HERE / dst
        if not s.exists():
            print(f"skip  {src}  (not found)")
            continue
        d2 = free(d)
        print(f"move  {src} -> {d2.relative_to(HERE)}")
        if APPLY:
            d2.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(s), str(d2))
    # 3. housekeeping
    gi = HERE.parent / ".gitignore"
    want = ["__pycache__/"]
    have = gi.read_text().splitlines() if gi.exists() else []
    add = [w for w in want if w not in have]
    if add:
        print(f"add to .gitignore: {add}")
        if APPLY:
            with open(gi, "a") as f:
                f.write("\n" + "\n".join(add) + "\n")
    print("\nActive files left in Ben_EDA/: bdb_core.py, bdb2027_main.ipynb, bdb2027_signal_sweep3.ipynb, README.md "
          "(and this script, which can be deleted once applied)")
    if not APPLY:
        print("\nNothing was changed. Run `python organize_project.py --apply` to do it.")


if __name__ == "__main__":
    main()
