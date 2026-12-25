"""
_repro.py: small shared helpers for the reproduction (not Ben's code).
- Points to Ben's lib (read only; none of his files are changed) and to the local data
- nflverse injury and snap data are downloaded once and saved; after that everything runs offline on the same copy
- check(): puts the report number next to the reproduced number and compares them at the report's decimal places
"""
import sys
import warnings
from pathlib import Path

sys.dont_write_bytecode = True                       # do not write __pycache__ into Ben's folder
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent               # .../ben-injury/test_english
BEN = HERE.parent / "USC-NFL-Big-Data-Bowl-2027" / "Ben_EDA"
LIB = BEN / "lib"
DATA = HERE.parent.parent / "data" / "nfl-big-data-bowl-2027"
CACHE = HERE / "outputs" / "cache"
CHECKS = HERE / "outputs" / "checks"
for p in (CACHE, CHECKS):
    p.mkdir(parents=True, exist_ok=True)
assert (LIB / "bdb_core.py").exists(), f"Ben's lib not found: {LIB}"
assert (DATA / "games.csv").exists(), f"data not found: {DATA}"
sys.path.insert(0, str(LIB))

import numpy as np
import pandas as pd
import bdb_core as bc

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

# ---- nflverse snapshot: the first call uses Ben's download function and saves the result; later calls read from disk
_orig = bc.Project._nflverse


def _nflverse_snapshot(self, seasons):
    names = ["snaps", "injuries", "id_map", "schedule"]
    files = {n: CACHE / f"nflverse_{n}.parquet" for n in names}
    if not all(f.exists() for f in files.values()):
        for n, df in _orig(self, seasons).items():
            df.to_parquet(files[n])
    return {n: pd.read_parquet(f) for n, f in files.items()}


bc.Project._nflverse = _nflverse_snapshot

# ---- comparison table
_rows = []


def check(page, item, report, ours, dec=0, pct=False, note=""):
    """report: the number printed in the report; ours: the reproduced number (multiplied by 100 if pct=True); dec: decimal places in the report."""
    v = float(ours) * (100 if pct else 1) if ours is not None else np.nan
    ok = bool(np.isfinite(v) and abs(v - float(report)) <= 0.5 * 10 ** (-dec) + 1e-9)
    unit = "%" if pct else ""
    _rows.append(dict(page=page, item=item, report=f"{report:.{dec}f}{unit}", reproduced=f"{v:.{dec + 2}f}{unit}",
                      match="✓" if ok else "✗", note=note))


def check_text(page, item, report, ours, ok, note=""):
    _rows.append(dict(page=page, item=item, report=str(report), reproduced=str(ours), match={True: "✓", False: "✗"}.get(ok, "—"), note=note))


def show_checks(page):
    d = pd.DataFrame([r for r in _rows if r["page"] == page])
    n, k = len(d), int((d.match == "✓").sum())
    print(f"Page {page}: {k}/{n} items match the report")
    return d.drop(columns="page").style.hide(axis="index").map(
        lambda v: "color:#b8233a;font-weight:bold" if v == "✗" else ("color:#1a7f37;font-weight:bold" if v == "✓" else ""), subset=["match"])


def save_checks(name):
    pd.DataFrame(_rows).to_csv(CHECKS / f"{name}.csv", index=False, encoding="utf-8-sig")
