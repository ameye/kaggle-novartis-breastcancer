"""Optuna hyperparameter search for one model family, logged to MLflow.

    python src/tune.py rsf --trials 30

The objective is mean - 0.5 * SD of the pooled OOF Harrell's C over the search seeds (a penalty for
unstable settings). The default parameters are enqueued as trial 0 so every run has a baseline under
the identical objective. After the search the best parameters and the defaults are re-scored on
different, unseen seeds: that confirmation, not the search score, is the number to trust.
Results go to ``reports/models/tune_<model>.json`` and, when installed, MLflow.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
import optuna

import models
import tracking
from common import OUT, ROOT, repeated_oof, seed_scores, trial_proxy_mask
from design_v3 import build_design_v3

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEARCH_SEEDS = [42, 7, 2025]
CONFIRM_SEEDS = [101, 314, 11, 29, 53]
SD_PENALTY = 0.5

FITTERS = {"xgb_cox": models.xgb_cox, "xgb_aft": models.xgb_aft, "cat_aft": models.cat_aft,
           "rsf": models.rsf_fit, "coxnet": models.coxnet_fit}

# Current production settings; each lies inside its search range below.
DEFAULTS = {
    "xgb_cox": dict(max_depth=3, subsample=0.9, colsample_bytree=0.2, min_child_weight=5,
                    reg_lambda=1.0, rounds=800),
    "xgb_aft": dict(max_depth=2, subsample=0.7, colsample_bytree=0.2, min_child_weight=15,
                    reg_lambda=10.0, rounds=800),
    "cat_aft": dict(depth=4, learning_rate=0.05, l2_leaf_reg=8.0, iters=300),
    "rsf": dict(min_samples_leaf=15, max_features="sqrt", n_estimators=500),
    "coxnet": dict(l1_ratio=0.5, alpha_min_ratio=0.02),
}


def suggest(model, trial):
    if model in ("xgb_cox", "xgb_aft"):
        return dict(max_depth=trial.suggest_int("max_depth", 2, 6),
                    subsample=trial.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.05, 0.6),
                    min_child_weight=trial.suggest_float("min_child_weight", 1, 40, log=True),
                    reg_lambda=trial.suggest_float("reg_lambda", 0.1, 100, log=True),
                    rounds=trial.suggest_int("rounds", 200, 1500, step=100))
    if model == "cat_aft":
        return dict(depth=trial.suggest_int("depth", 3, 6),
                    learning_rate=trial.suggest_float("learning_rate", 0.02, 0.1, log=True),
                    l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1, 30, log=True),
                    iters=trial.suggest_int("iters", 150, 600, step=50))
    if model == "rsf":
        return dict(min_samples_leaf=trial.suggest_int("min_samples_leaf", 5, 40),
                    max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.1, 0.2, 0.3]),
                    n_estimators=trial.suggest_int("n_estimators", 300, 800, step=100))
    return dict(l1_ratio=trial.suggest_float("l1_ratio", 0.1, 1.0),
                alpha_min_ratio=trial.suggest_float("alpha_min_ratio", 0.005, 0.1, log=True))


def evaluate(model, params, Xv, t, e, proxy, seeds):
    fitter = FITTERS[model]
    per_seed = repeated_oof(lambda a, b, c, d: fitter(a, b, c, d, **params), Xv, t, e, seeds)
    return seed_scores(per_seed, t, e, proxy)


def summary(full, prox):
    return {"full_mean": round(float(np.mean(full)), 4), "full_sd": round(float(np.std(full)), 4),
            "proxy_mean": round(float(np.mean(prox)), 4), "proxy_sd": round(float(np.std(prox)), 4),
            "full_per_seed": [round(v, 4) for v in full], "proxy_per_seed": [round(v, 4) for v in prox]}


def done_trials(study):
    return [tr for tr in study.trials if tr.state == optuna.trial.TrialState.COMPLETE]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=sorted(FITTERS))
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--storage", default=None, help="Optuna storage URL (default: SQLite in the tracking dir)")
    args = parser.parse_args()

    os.chdir(ROOT)
    X, y, _, _ = build_design_v3(use_clinical=True, use_physio=True, use_ordinal=True)
    t = y["PROGRESSDAY"].to_numpy(float)
    e = y["PROGRESS"].to_numpy(int)
    Xv = X.to_numpy(float)
    proxy = trial_proxy_mask(X.index)

    tracking.TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    storage = args.storage or f"sqlite:///{(tracking.TRACKING_DIR / 'optuna.db').as_posix()}"
    study = optuna.create_study(study_name=f"tune_{args.model}", storage=storage, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=0), load_if_exists=True)
    if not study.trials:
        study.enqueue_trial(DEFAULTS[args.model])

    t0 = time.time()
    experiment = "novartis-tuning"
    with tracking.run(experiment, f"tune_{args.model}", tags={"model": args.model, "stage": "search"},
                      params={"search_seeds": SEARCH_SEEDS, "sd_penalty": SD_PENALTY}):

        def objective(trial):
            params = suggest(args.model, trial)
            start = time.time()
            with tracking.run(experiment, f"{args.model}_trial{trial.number}", params=params, nested=True,
                              tags={"model": args.model, "stage": "trial"}):
                try:
                    full, prox = evaluate(args.model, params, Xv, t, e, proxy, SEARCH_SEEDS)
                except ArithmeticError as err:  # e.g. Coxnet diverging with a too-weak penalty
                    print(f"trial {trial.number:3d} pruned: {err}", flush=True)
                    raise optuna.TrialPruned() from err
                score = float(np.mean(full) - SD_PENALTY * np.std(full))
                tracking.log_metrics({"score": score, "full_mean": float(np.mean(full)),
                                      "full_sd": float(np.std(full)), "proxy_mean": float(np.mean(prox)),
                                      "seconds": time.time() - start})
            trial.set_user_attr("full_mean", float(np.mean(full)))
            trial.set_user_attr("proxy_mean", float(np.mean(prox)))
            print(f"trial {trial.number:3d} score {score:.4f} full {np.mean(full):.4f} proxy {np.mean(prox):.4f} "
                  f"[{time.time() - t0:5.0f}s] {params}", flush=True)
            return score

        done = done_trials(study)
        if args.trials > len(done):
            study.optimize(objective, n_trials=args.trials - len(done))

        best_params = {**DEFAULTS[args.model], **study.best_trial.params}
        print("best", study.best_trial.number, round(study.best_value, 4), best_params, flush=True)
        baseline = summary(*evaluate(args.model, DEFAULTS[args.model], Xv, t, e, proxy, CONFIRM_SEEDS))
        tuned = summary(*evaluate(args.model, best_params, Xv, t, e, proxy, CONFIRM_SEEDS))
        result = {"model": args.model, "trials": len(done_trials(study)), "best_trial": study.best_trial.number,
                  "search_score": round(study.best_value, 4), "best_params": best_params,
                  "defaults": DEFAULTS[args.model], "confirm_seeds": CONFIRM_SEEDS,
                  "baseline_confirm": baseline, "tuned_confirm": tuned,
                  "delta_full": round(tuned["full_mean"] - baseline["full_mean"], 4),
                  "delta_proxy": round(tuned["proxy_mean"] - baseline["proxy_mean"], 4)}
        tracking.log_metrics({"confirm_full_tuned": tuned["full_mean"], "confirm_full_baseline": baseline["full_mean"],
                              "confirm_proxy_tuned": tuned["proxy_mean"],
                              "confirm_proxy_baseline": baseline["proxy_mean"]})
        out = OUT / f"tune_{args.model}.json"
        out.write_text(json.dumps(result, indent=2))
        tracking.log_artifact(out)

    print(f"confirm (unseen seeds {CONFIRM_SEEDS}):")
    print(f"  baseline full {baseline['full_mean']:.4f} proxy {baseline['proxy_mean']:.4f}")
    print(f"  tuned    full {tuned['full_mean']:.4f} proxy {tuned['proxy_mean']:.4f}")
    print(f"  delta    full {result['delta_full']:+.4f} proxy {result['delta_proxy']:+.4f} -> {out}")


if __name__ == "__main__":
    main()
