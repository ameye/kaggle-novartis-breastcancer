# Survival model CV results (train, STUDYTYPE = 2, 5-fold stratified on event × time quartile)

| model                         |   cv_c_index |   fold_mean |   fold_sd | notes                                    |
|:------------------------------|-------------:|------------:|----------:|:-----------------------------------------|
| blend_coxnet+xgb_cox+rsf+gbsa |       0.6221 |      0.6227 |    0.0278 | rank average                             |
| gbsa                          |       0.6213 |      0.6229 |    0.0312 | 150 comps, lr .05, depth 2               |
| blend_coxnet+xgb_cox+rsf      |       0.6191 |      0.6192 |    0.0276 | rank average                             |
| xgb_cox                       |       0.6128 |      0.6124 |    0.0217 | eta .03, depth 3, 400 rounds             |
| xgb_aft                       |       0.6122 |      0.6133 |    0.0201 | eta .03, depth 3, 400 rounds             |
| rsf                           |       0.6081 |      0.6099 |    0.0305 | 400 trees, leaf 15                       |
| coxnet                        |       0.5994 |      0.6045 |    0.0274 | l1_ratio=0.5, inner-CV alpha             |
| single_prior                  |       0.5735 |      0.5742 |    0.0233 | PM_first_start_day, no-prior=lowest risk |

Metric: Harrell's C (higher = better), pooled out-of-fold predictions; fold_mean/sd across 5 folds.
