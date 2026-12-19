"""Checks against the real competition data; skipped when ``data/`` has not been downloaded."""
import numpy as np
import pandas as pd
import pytest
from lifelines.utils import concordance_index

from common import ROOT, trial_proxy_mask
from cv import make_folds
from design_v3 import build_design_v3
from metrics import _c_index_one

pytestmark = pytest.mark.skipif(not (ROOT / "data" / "train.csv").exists(),
                                reason="competition data not downloaded")


@pytest.fixture(scope="module")
def design():
    return build_design_v3(str(ROOT / "data"), use_clinical=True, use_physio=True, use_ordinal=True)


def test_train_table_matches_documented_shape():
    train = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False)
    assert train.shape == (1146, 295)
    assert train["PROGRESS"].sum() == 606


def test_metric_matches_lifelines_on_real_labels():
    train = pd.read_csv(ROOT / "data" / "train.csv", low_memory=False)
    pred = np.random.default_rng(0).normal(size=len(train)) - train["PROGRESSDAY"].to_numpy() / 1000
    expected = concordance_index(train["PROGRESSDAY"], -pred, train["PROGRESS"])
    assert np.isclose(_c_index_one(pred, train["PROGRESSDAY"], train["PROGRESS"]), expected, atol=1e-12)


def test_design_is_aligned_and_finite_where_required(design):
    X, y, Xte, info = design
    assert list(X.columns) == list(Xte.columns)
    assert len(X) == len(y) == 1146
    assert not np.isinf(X.to_numpy(float)).any()


def test_trial_proxy_slice_and_folds(design):
    X, y, _, _ = design
    proxy = trial_proxy_mask(X.index)
    assert proxy.sum() == 818
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    assert e[proxy].sum() == 453
    validation = np.concatenate([va for _, va in make_folds(t, e, 5, 42)])
    assert sorted(validation) == list(range(len(t)))
