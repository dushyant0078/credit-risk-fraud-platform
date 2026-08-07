"""Hydra-driven end-to-end training pipeline.

load -> preprocess -> feature engineer -> train all nine models ->
log every run to MLflow -> register the best model and promote it to
the 'champion' alias.

This is the production orchestration entrypoint, composed from
configs/config.yaml + configs/data/*.yaml + configs/model/*.yaml —
the Hydra configs that have been sitting in the repo since Milestone 2
finally get wired to something. The scripts/*.py CLIs from earlier
milestones remain as lighter, single-purpose tools for iterating on
one stage without paying for the whole pipeline.

Usage (from the repo root):
    python -m src.pipelines.train_pipeline data=fraud
    python -m src.pipelines.train_pipeline data=credit
    python -m src.pipelines.train_pipeline data=fraud mlflow.tracking_uri=sqlite:///mlflow.db
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import hydra  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

from src.feature_engineering.fraud_features import build_fraud_features  # noqa: E402
from src.models.train import train_all  # noqa: E402
from src.pipelines.mlflow_utils import log_training_run, promote_to_champion, set_tracking_uri  # noqa: E402
from src.preprocessing.loaders import load_credit_data, load_fraud_data  # noqa: E402
from src.preprocessing.pipeline import build_credit_preprocessing, build_fraud_preprocessing  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.sample_data import make_synthetic_credit_df, make_synthetic_fraud_df  # noqa: E402

logger = get_logger(__name__)


def run_pipeline(cfg: DictConfig) -> str:
    """The actual pipeline logic, factored out from `main` so tests can
    call it directly without going through Hydra's CLI/decorator layer.
    Returns the name of the best model.
    """
    set_tracking_uri(cfg.mlflow.tracking_uri)
    is_fraud = "fraud" in cfg.data.name

    raw_dir = Path(cfg.paths.raw_data)
    if is_fraud:
        try:
            df = load_fraud_data(raw_dir)
        except FileNotFoundError:
            logger.warning("Real data not found under %s — using synthetic sample data", raw_dir)
            df = make_synthetic_fraud_df()
        df = build_fraud_features(df)
        result = build_fraud_preprocessing(df)
        dataset_key = "fraud"
    else:
        try:
            df = load_credit_data(raw_dir)
        except FileNotFoundError:
            logger.warning("Real data not found under %s — using synthetic sample data", raw_dir)
            df = make_synthetic_credit_df()
        result = build_credit_preprocessing(df)
        dataset_key = "credit"

    comparison, fitted = train_all(result.X_train, result.y_train, result.X_test, result.y_test)
    logger.info("\n%s", comparison.to_string(index=False))

    best_row = comparison.sort_values("test_auc", ascending=False).iloc[0]
    best_name = best_row["model"]
    registered_model_name = f"{dataset_key}_champion"

    best_version: int | None = None
    for _, row in comparison.iterrows():
        name = row["model"]
        is_best = name == best_name
        _run_id, version = log_training_run(
            experiment_name=cfg.mlflow.experiment_name,
            dataset=dataset_key,
            model_name=name,
            params={"model": name},
            metrics={
                "train_auc": float(row["train_auc"]),
                "test_auc": float(row["test_auc"]),
                "overfit_gap": float(row["overfit_gap"]),
            },
            trained_model=fitted[name] if is_best else None,
            register_as=registered_model_name if is_best else None,
        )
        if is_best:
            best_version = version

    if best_version is not None:
        promote_to_champion(registered_model_name, best_version)

    logger.info(
        "Best model: %s (test_auc=%.4f), registered as %s v%s -> alias 'champion'",
        best_name,
        best_row["test_auc"],
        registered_model_name,
        best_version,
    )
    return best_name


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
