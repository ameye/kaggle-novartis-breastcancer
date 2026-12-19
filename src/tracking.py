"""Optional MLflow logging for experiments.

Uses a local SQLite store, so no server is needed. Every helper is a no-op when MLflow is not
installed, which keeps Kaggle notebooks and the experiment scripts independent of it. Set
``NOVARTIS_TRACKING_DIR`` to keep the store outside a synced folder (OneDrive can lock SQLite files).
View runs with ``mlflow ui --backend-store-uri <TRACKING_URI>``.
"""
from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

from common import ROOT

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

TRACKING_DIR = Path(os.environ.get("NOVARTIS_TRACKING_DIR", ROOT / "mlruns"))
TRACKING_URI = f"sqlite:///{(TRACKING_DIR / 'mlflow.db').as_posix()}"


def _mlflow():
    try:
        import mlflow
    except ImportError:
        return None
    return mlflow


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


@contextmanager
def run(experiment, run_name, params=None, tags=None, nested=False):
    """Start an MLflow run (or do nothing without MLflow). Yields the mlflow module or None."""
    mlflow = _mlflow()
    if mlflow is None:
        yield None
        return
    TRACKING_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.MlflowClient().get_experiment_by_name(experiment) is None:
        mlflow.MlflowClient().create_experiment(
            experiment, artifact_location=(TRACKING_DIR / "artifacts" / experiment).as_uri())
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=run_name, nested=nested, tags={"git_commit": git_commit(), **(tags or {})}):
        if params:
            mlflow.log_params(params)
        yield mlflow


def log_metrics(metrics, step=None):
    mlflow = _mlflow()
    if mlflow is not None and mlflow.active_run() is not None:
        mlflow.log_metrics(metrics, step=step)


def log_artifact(path):
    mlflow = _mlflow()
    if mlflow is not None and mlflow.active_run() is not None:
        mlflow.log_artifact(str(path))
