import numpy as np
from lifelines.utils import concordance_index

from metrics import _c_index_one, domain_stratified_c_index


def test_matches_lifelines(survival_data):
    pred, time, event, _ = survival_data
    expected = concordance_index(time, -pred, event)
    assert np.isclose(_c_index_one(pred, time, event), expected, atol=1e-12)


def test_perfect_and_inverted_ranking():
    time = np.array([1.0, 2.0, 3.0, 4.0])
    event = np.ones(4, dtype=int)
    assert _c_index_one(-time, time, event) == 1.0
    assert _c_index_one(time, time, event) == 0.0


def test_constant_prediction_scores_half(survival_data):
    _, time, event, _ = survival_data
    assert _c_index_one(np.zeros(len(time)), time, event) == 0.5


def test_no_permissible_pairs_is_nan():
    assert np.isnan(_c_index_one([1.0, 2.0], [5.0, 6.0], [0, 0]))


def test_domain_stratified_is_mean_of_strata(survival_data):
    pred, time, event, study = survival_data
    score, per_stratum = domain_stratified_c_index(pred, time, event, study)
    for s in (1, 2):
        m = study == s
        assert np.isclose(per_stratum[s], _c_index_one(pred[m], time[m], event[m]))
    assert np.isclose(score, np.mean(list(per_stratum.values())))


def test_domain_stratified_skips_missing_stratum(survival_data):
    pred, time, event, _ = survival_data
    score, per_stratum = domain_stratified_c_index(pred, time, event, np.full(len(time), 2))
    assert list(per_stratum) == [2]
    assert np.isclose(score, _c_index_one(pred, time, event))
