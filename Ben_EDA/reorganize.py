"""
reorganize.py: tidy Ben_EDA/ into the four-notebook layout described in README.md (Dec 8, 2026).

Run from Ben_EDA/ after copying the update in (01–04 notebooks, lib/, inputs/, README.md, this file):
    python reorganize.py            # show the plan, change nothing
    python reorganize.py --apply    # do it

What it does
- Old notebooks (bdb2027_*.ipynb and other top-level notebooks) -> archive/2026-12-08_before_reorg/notebooks/
- Old top-level modules (bdb_*.py; fresh copies now live in lib/) -> archive/2026-12-08_before_reorg/modules/
- Old output folders (breaks, breaks_general, main, reps_evidence, robust, tstep, sweep3, dbwr, ...) -> archive/2026-12-08_before_reorg/outputs/
- Your film labels (outputs/tstep/film_labels*.csv, or top level) -> inputs/ (yours replace the copies shipped with the update)
- db_w_drill_players.csv -> outputs/04_tstep/
- Keeps outputs/cache/ (every notebook reuses it) and outputs/pitch_figures/ where they are.
- Removes only __pycache__ folders. Everything else is moved, never deleted, and a name clash gets a "_2" suffix.
Git sees the moves as renames: afterwards run `git add -A` and commit.
"""
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
APPLY = "--apply" in sys.argv
ARCH = HERE / "archive" / "2026-12-08_before_reorg"
NEW_NOTEBOOKS = {"01_injury_and_combine.ipynb", "02_break_shape_and_injury.ipynb", "03_reps_and_drill.ipynb", "04_appendix_tstep.ipynb"}
LIB = {"bdb_core.py", "bdb_sweep.py", "bdb_reps.py", "bdb_breaks.py", "bdb_tstep.py"}
KEEP_OUTPUTS = {"cache", "pitch_figures", "01_injury_and_combine", "02_break_shape", "03_reps_and_drill", "04_tstep"}
OLD_SCRIPTS = {"organize_project.py", "check_preseason.py", "bdb_evidence.py"}
plan = []


def free(dst: Path) -> Path:
    if not dst.exists():
        return dst
    i = 2
    while dst.with_name(f"{dst.stem}_{i}{dst.suffix}").exists():
        i += 1
    return dst.with_name(f"{dst.stem}_{i}{dst.suffix}")


def move(src: Path, dst: Path, overwrite=False):
    if not src.exists():
        return
    dst = dst if overwrite else free(dst)
    plan.append(f"move  {src.relative_to(HERE)}  ->  {dst.relative_to(HERE)}" + ("  (replaces the shipped copy)" if overwrite and dst.exists() else ""))
    if APPLY:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and dst.exists():
            dst.unlink()
        shutil.move(str(src), str(dst))


def main():
    missing = [n for n in NEW_NOTEBOOKS if not (HERE / n).exists()] + [f"lib/{m}" for m in LIB if not (HERE / "lib" / m).exists()]
    if missing:
        sys.exit(f"Copy the update into Ben_EDA/ first. Missing: {missing}")
    print(("APPLYING" if APPLY else "PLAN ONLY (run with --apply to make these changes)") + f" in {HERE}\n")

    # 1. film labels first, before outputs/tstep is archived (yours win over the shipped copies)
    for name in ["film_labels_players.csv", "film_labels.csv"]:
        for src in [HERE / "outputs" / "tstep" / name, HERE / name]:
            if src.exists():
                move(src, HERE / "inputs" / name, overwrite=True)
                break
        else:
            plan.append(f"note  no {name} of yours found; using the copy shipped in inputs/")
    move(HERE / "db_w_drill_players.csv", HERE / "outputs" / "04_tstep" / "db_w_drill_players.csv")
    move(HERE / "outputs" / "tstep" / "w_drill_watch_list.csv", HERE / "outputs" / "04_tstep" / "w_drill_watch_list.csv")

    # 2. old notebooks and modules
    for p in sorted(HERE.glob("*.ipynb")):
        if p.name not in NEW_NOTEBOOKS:
            move(p, ARCH / "notebooks" / p.name)
    for p in sorted(HERE.glob("*.py")):
        if p.name in LIB or p.name in OLD_SCRIPTS:
            move(p, ARCH / "modules" / p.name)

    # 3. old output folders
    out = HERE / "outputs"
    if out.exists():
        for p in sorted(out.iterdir()):
            if p.is_dir() and p.name not in KEEP_OUTPUTS:
                move(p, ARCH / "outputs" / p.name)

    # 4. bytecode caches
    for p in [HERE / "__pycache__"] + list((HERE / "lib").glob("__pycache__")):
        if p.exists():
            plan.append(f"remove {p.relative_to(HERE)}  (bytecode cache, rebuilt automatically)")
            if APPLY:
                shutil.rmtree(p)
    if APPLY:
        for d in ["01_injury_and_combine", "02_break_shape", "03_reps_and_drill", "04_tstep"]:
            (out / d).mkdir(parents=True, exist_ok=True)

    print("\n".join(plan) if plan else "Nothing to do: already organized.")
    if not APPLY:
        print("\nNothing changed. Rerun with --apply.")
    else:
        print("\nDone. Next: `git add -A`, commit, then run the notebooks in order (README.md).")


if __name__ == "__main__":
    main()
