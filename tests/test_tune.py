import optuna
import pytest

import tracking
from tune import DEFAULTS, FITTERS, suggest


@pytest.mark.parametrize("model", sorted(FITTERS))
def test_defaults_lie_inside_the_search_space(model):
    study = optuna.create_study()
    study.enqueue_trial(DEFAULTS[model])
    sampled = suggest(model, study.ask())
    assert sampled == DEFAULTS[model]


def test_tracking_logging_is_safe_without_an_active_run():
    tracking.log_metrics({"x": 1.0})
    assert tracking.git_commit()
