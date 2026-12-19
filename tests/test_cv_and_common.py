import numpy as np

from common import blend_per_seed, oof_predictions, rank01, repeated_oof, seed_scores, zscore
from cv import make_folds


def test_folds_partition_rows_and_are_reproducible(survival_data):
    _, time, event, _ = survival_data
    folds = make_folds(time, event, 5, 42)
    validation = np.concatenate([va for _, va in folds])
    assert sorted(validation) == list(range(len(time)))
    for tr, va in folds:
        assert not set(tr) & set(va)
    again = make_folds(time, event, 5, 42)
    assert all(np.array_equal(a[1], b[1]) for a, b in zip(folds, again))


def test_folds_keep_event_rate_balanced(survival_data):
    _, time, event, _ = survival_data
    rates = [event[va].mean() for _, va in make_folds(time, event, 5, 42)]
    assert max(rates) - min(rates) < 0.1


def test_rank_and_zscore():
    a = np.array([10.0, 30.0, 20.0, 40.0])
    assert np.allclose(rank01(a), [0.25, 0.75, 0.5, 1.0])
    z = zscore(a)
    assert abs(z.mean()) < 1e-9 and np.isclose(z.std(), 1.0, atol=1e-6)


def test_oof_predictions_fill_every_row_from_held_out_fold(survival_data):
    _, time, event, _ = survival_data
    X = np.arange(len(time), dtype=float).reshape(-1, 1)
    folds = make_folds(time, event, 5, 1)

    def fit_predict(Xtr, ttr, etr, Xva):
        assert len(Xtr) + len(Xva) == len(time)
        return Xva[:, 0]

    assert np.array_equal(oof_predictions(fit_predict, X, time, event, folds), X[:, 0])


def test_repeated_oof_shape_and_seed_scores(survival_data):
    pred, time, event, _ = survival_data
    X = pred.reshape(-1, 1)
    per_seed = repeated_oof(lambda a, b, c, d: d[:, 0], X, time, event, seeds=[1, 2, 3])
    assert per_seed.shape == (3, len(time))
    proxy = np.arange(len(time)) % 2 == 0
    full, prox = seed_scores(per_seed, time, event, proxy)
    assert len(full) == len(prox) == 3
    assert seed_scores(per_seed, time, event)[1] is None


def test_blend_per_seed_equal_and_weighted_agree():
    rng = np.random.default_rng(1)
    store = {"a": rng.normal(size=(2, 30)), "b": rng.normal(size=(2, 30))}
    equal = blend_per_seed(store, ["a", "b"], "rank")
    weighted = blend_per_seed(store, {"a": 0.5, "b": 0.5}, "rank")
    assert equal.shape == (2, 30)
    assert np.allclose(equal, weighted)
    assert not np.allclose(equal, blend_per_seed(store, ["a", "b"], "z"))
