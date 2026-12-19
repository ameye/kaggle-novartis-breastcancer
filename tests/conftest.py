import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture
def survival_data():
    """Synthetic survival data with tied times, ties in predictions and both STUDYTYPE strata."""
    rng = np.random.default_rng(0)
    n = 200
    time = rng.integers(100, 1500, n).astype(float)
    event = rng.integers(0, 2, n)
    study = np.where(rng.random(n) < 0.4, 1, 2)
    pred = np.round(-time / 1500 + rng.normal(0, 0.5, n), 1)
    return pred, time, event, study
