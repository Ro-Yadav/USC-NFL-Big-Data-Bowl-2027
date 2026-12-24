import numpy as np
import pandas as pd
from defensive_back_movement.predict_exit import TARGET, targets


def test_heldout_outcomes_do_not_change_training_context_adjustment():
    rows = []
    for player in range(10):
        for game in range(2):
            for event in range(3):
                rows.append(
                    {
                        "nfl_id": player,
                        "game_id": game,
                        "entry_speed": 2 + event * 0.2,
                        "turn_angle": 10 + event,
                        "body_rotation": 60 + event,
                        "facing_field": 90,
                        "nfl_position": "CB",
                        "season": 2025,
                        "mode": "body only",
                        TARGET: 1 + player * 0.1 + event * 0.04,
                    }
                )
    data = pd.DataFrame(rows)
    train_ids = np.arange(8)
    test_ids = np.arange(8, 10)
    initial = targets(data, train_ids, test_ids)
    data.loc[data.nfl_id.isin(test_ids), TARGET] += 100
    changed = targets(data, train_ids, test_ids)
    for name in initial:
        train_y, test_y = initial[name]
        changed_train, changed_test = changed[name]
        assert np.allclose(train_y, changed_train)
        assert np.allclose(changed_test - test_y, 100)
