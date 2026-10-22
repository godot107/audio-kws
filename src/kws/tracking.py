"""MLflow tracking: per-epoch train loss, val loss and val accuracy for every training run.

One local store per repo: mlflow.db (runs, params, metrics) and mlruns/ (artifacts), both gitignored.
View with:  .venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db   ->  http://127.0.0.1:5000
models/<run>/config.json stays the record the evaluation reads; MLflow only mirrors it.
Tracking never stops a run: on any MLflow error it warns and carries on untracked.
"""
from __future__ import annotations

import contextlib
import math
import os
import warnings
from pathlib import Path

from . import config

EXPERIMENT = "audio-kws"
DEFAULT_URI = f"sqlite:///{config.ROOT / 'mlflow.db'}"


def _warn(what: str, e: Exception) -> None:
    warnings.warn(f"MLflow {what} failed, continuing untracked: {e}", stacklevel=3)


def _setup():
    try:
        import mlflow
    except ImportError:
        return None
    try:
        uri = os.environ.setdefault("MLFLOW_TRACKING_URI", DEFAULT_URI)
        mlflow.set_tracking_uri(uri)
        if mlflow.get_experiment_by_name(EXPERIMENT) is None:
            # artifacts next to the store's database, so a throwaway store never writes into this repo's mlruns/
            loc = (Path(uri.removeprefix("sqlite:///")).parent / "mlruns").as_uri() if uri.startswith("sqlite:///") else None
            mlflow.create_experiment(EXPERIMENT, artifact_location=loc)
        mlflow.set_experiment(EXPERIMENT)
        return mlflow
    except Exception as e:  # noqa: BLE001
        _warn("setup", e)
        return None


class Run:
    def __init__(self, mlflow=None):
        self.mlflow = mlflow

    def metrics(self, values: dict, step: int | None = None) -> None:
        if self.mlflow:
            clean = {k: float(v) for k, v in values.items() if v is not None and math.isfinite(float(v))}
            try:
                self.mlflow.log_metrics(clean, step=step)
            except Exception as e:  # noqa: BLE001
                _warn("log_metrics", e)

    def params(self, values: dict) -> None:
        if self.mlflow:
            try:
                self.mlflow.log_params({k: v for k, v in values.items() if not isinstance(v, (dict, list))})
            except Exception as e:  # noqa: BLE001
                _warn("log_params", e)


@contextlib.contextmanager
def run(name: str, tags: dict):
    """Context manager yielding a Run; a no-op Run when MLflow is unavailable."""
    mlflow = _setup()
    if mlflow is None:
        yield Run()
        return
    try:
        active = mlflow.start_run(run_name=name, tags={k: str(v) for k, v in tags.items()})
    except Exception as e:  # noqa: BLE001
        _warn("start_run", e)
        yield Run()
        return
    status = "FINISHED"
    try:
        yield Run(mlflow)
    except BaseException:
        status = "FAILED"
        raise
    finally:
        try:
            mlflow.end_run(status=status)
        except Exception as e:  # noqa: BLE001
            _warn("end_run", e)
        del active
