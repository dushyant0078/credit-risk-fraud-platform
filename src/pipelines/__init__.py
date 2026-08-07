"""End-to-end orchestration. mlflow_utils.py wraps experiment tracking
and model registration; train_pipeline.py is the Hydra-driven
production entrypoint that ties preprocessing through MLflow logging
together. The scripts/*.py CLIs from earlier milestones remain as
lighter single-stage tools for iterating on one part of the pipeline.
"""
