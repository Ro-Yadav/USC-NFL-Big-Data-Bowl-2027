"""Paths and season identifiers shared by the reproduction workflow."""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PACKAGE_DIR / "results"
CACHE = PACKAGE_DIR / ".cache"
MEASUREMENTS_DIR = RESULTS_DIR / "refinement"
ARCHIVE_PREFIX = "nfl-big-data-bowl-2027/"
KEY = ["game_id", "play_id", "nfl_id"]
SEASONS = (2023, 2024, 2025)
