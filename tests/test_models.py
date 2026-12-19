import numpy as np
import pytest

from metrics import _c_index_one
from models import XGB_FITTERS, coxnet_fit, rsf_fit


@pytest.fixture
def signal_data():
    """Risk driven by the first feature: higher x0 -> earlier progression."""
    rng = np.random.default_rng(3)
    n = 240
    X = rng.normal(size=(n, 5))
    time = np.exp(6.5 - 0.8 * X[:, 0] + rng.normal(0, 0.4, n))
    event = (rng.random(n) < 0.8).astype(int)
    split = 160
    return X[:split], time[:split], event[:split], X[split:], time[split:], event[split:]


@pytest.mark.parametrize("objective", ["cox", "aft"])
def test_xgb_fitters_return_higher_score_for_higher_risk(signal_data, objective):
    Xtr, ttr, etr, Xva, tva, eva = signal_data
    pred = XGB_FITTERS[objective](Xtr, ttr, etr, Xva, rounds=150, eta=0.1)
    assert pred.shape == (len(Xva),)
    assert _c_index_one(pred, tva, eva) > 0.7


@pytest.mark.parametrize("fitter", [rsf_fit, coxnet_fit])
def test_sksurv_fitters_return_higher_score_for_higher_risk(signal_data, fitter):
    pytest.importorskip("sksurv")
    Xtr, ttr, etr, Xva, tva, eva = signal_data
    Xtr = Xtr.copy()
    Xtr[::7, 1] = np.nan  # fitters must handle missing values
    pred = fitter(Xtr, ttr, etr, Xva)
    assert pred.shape == (len(Xva),)
    assert _c_index_one(pred, tva, eva) > 0.65
