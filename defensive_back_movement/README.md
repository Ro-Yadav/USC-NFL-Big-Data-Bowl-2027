# Defensive back movement at the Combine

This folder reproduces the analysis behind the team presentation *Defensive back movement at the Combine*. It links organizer Combine records to regular-season NFL tracking from 2023–2025 by player ID and compares recorded coverage assignments and movement by position.

## Run from the repository root

Use Python 3.14 and the original `nfl-big-data-bowl-2027.zip` from the competition. The ZIP can stay outside the repository.

```sh
python3.14 -m venv defensive_back_movement/.venv
source defensive_back_movement/.venv/bin/activate
python -m pip install -r defensive_back_movement/requirements.txt
python -m defensive_back_movement.run --archive /path/to/nfl-big-data-bowl-2027.zip
```

The workflow extracts tracking, resolves play clocks, fits the models, and writes the tables. It needs no files from the original workspace. It rebuilds local intermediates in `defensive_back_movement/.cache/` and writes results to `defensive_back_movement/results/`. The archive, cache, and generated tables are ignored by Git.

```sh
python -m pip install pytest==9.1.1 ruff==0.17.2
python -m pytest defensive_back_movement/tests -q
ruff check --select F,I defensive_back_movement
ruff format --check defensive_back_movement
```

## Find the presentation evidence

Paths in the Output column are relative to `defensive_back_movement/results/`.

| Presentation evidence | Analysis code | Output |
| --- | --- | --- |
| Observed rookie turn and measurement windows | `measure.py`, `clocks.py`, `presentation_data.py` | `presentation/nfl_turn_example.csv` |
| Same-play comparison of CB and safety movement | `role_reanalysis.py` | `role_reanalysis/same_play_demand_comparisons.csv` |
| Starting posture by recorded coverage assignment | `sequence_discovery.py` | `focused_discovery/posture_by_assignment.csv` |
| Matched shallow opening and braking comparisons | `stage1_validation.py`, `transition_cost.py`, `transition_validation.py` | `staged_validation/stage1_opening_sensitivity.csv`, `staged_validation/stage1_braking_sensitivity.csv`, `staged_validation/stage1_role_difference.csv` |
| Box-drill scatter, game-group checks and held-out-player models | `position_followup.py`, `predict_exit.py`, `presentation_data.py` | `presentation/box_exit_scatter.csv`, `movement_profile/position_followup/box_exit_by_game_group.csv`, `movement_profile/position_followup/box_exit_model_comparison.csv` |
| Associations fit separately in rookie and later games | `combine_phase_discovery.py`, `focused_validation.py` | `focused_discovery/focused_associations.csv` |
| Box and W turn chronology, window completeness and phase models | `stage2_validation.py` | `staged_validation/stage2_phase_support.csv`, `staged_validation/stage2_phase_geometry_audit.csv`, `staged_validation/stage2_incremental_skill.csv` |

## Review the analysis

- The movement detector uses body facing and the tracked path. Analysts should review the geometry labels and confirm the physical units for Combine tracking.
- The same-play comparison uses eligible pre-throw defender tracks on plays where both positions were observed. The matched comparisons use distinct snaps from the same athlete and summarize at the player level. Separate rookie and later period models can include some of the same athletes.
- The Box feature was selected during exploration. The held-out splits evaluate that selected feature within the available cohort. Independent samples and a second code review are still needed.
- The archive has no direct Nordic force measurements or joint kinematics. The proposed Nordic assessment would require its own data and validation.
