# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [1.0.0] — complete through Milestone 12 (final documentation)

### Added
- Repository polish: `LICENSE` (MIT), `CODE_OF_CONDUCT.md`,
  `CONTRIBUTING.md`, `SECURITY.md`, this changelog, README badges, and
  Mermaid architecture/sequence diagrams embedded directly in the
  README (Milestone 11).
- `docs/results.md`: full comparison tables for both datasets, a
  why-the-best-model-wins analysis, a genuine error analysis (not just
  metrics — actual false-negative/false-positive characterization),
  and the business-impact numbers from cost-matrix threshold
  optimization. README rewritten into the complete spec'd structure —
  overview, business problem, dataset, architecture, installation,
  training, evaluation, inference/API usage, deployment, example
  output, folder structure, future scope, contributors (Milestone 12).

## [0.1.0] — first end-to-end platform (Milestones 2–10)

### Added
- **Project scaffold**: Poetry, Docker/Docker Compose, GitHub Actions
  CI, Hydra configs, pytest wired up with real (not stub) tests from
  the first commit.
- **Preprocessing**: leakage-safe pipelines for both datasets — WOE,
  K-fold target, and frequency encoders fit on the training split
  only; chronological split for fraud (respects `TransactionDT`
  ordering), stratified split for credit.
- **EDA**: 57 charts across both datasets via a reusable Plotly chart
  library, not one-off scripts.
- **Feature engineering**: rolling/lag/frequency features for fraud
  (leakage-checked — a card's first transaction has no history by
  construction); full 5-table aggregation (bureau, previous
  application, POS/credit-card balances, installments) for credit;
  mutual information, RFE, and a from-scratch Boruta implementation
  for feature selection.
- **Models**: all nine models from the spec (Logistic Regression
  through TabNet), trained and compared by ROC-AUC with an overfit-gap
  column.
- **Evaluation**: full metric suite (accuracy/precision/recall/F1/MCC/
  balanced accuracy/ROC-AUC/PR-AUC), confusion matrix, ROC/PR/
  calibration/lift/gain curves, and business cost-matrix threshold
  optimization.
- **Explainability**: SHAP (TreeExplainer — global bar/beeswarm,
  dependence, waterfall, force plots) for the best tree-based model per
  dataset; LIME for the actual best-overall model regardless of type
  (covers TabNet, which SHAP's fast path can't reach).
- **MLOps**: MLflow experiment tracking + alias-based model registry
  (`champion`), a Hydra-driven training pipeline
  (`src/pipelines/train_pipeline.py`), a DVC pipeline definition
  (`dvc.yaml`), and Evidently-based drift monitoring with a
  retrain-trigger decision function.
- **API**: FastAPI service with `/health`, `/model-info`, and
  `/predict` wired to the live MLflow registry (not stubs) — see
  `api/main.py` for why `/train`/`/retrain` are deliberately still not
  wired for synchronous HTTP triggering.
- **Deployment**: `docker-compose.yml` (API, dashboard, MLflow,
  Postgres), `render.yaml`, `railway.toml`, and `docs/deployment.md`
  covering Docker Compose, Render, Railway, AWS EC2, and Azure
  Container Apps.

### Fixed
Real bugs caught by actually running the code and inspecting output,
not just by it executing without an exception — documented in detail
in the corresponding milestone summaries and commit messages:
- Target-encoder pipeline leaked the raw label column into `X_train`/
  `X_test`, which silently made feature-selection rank the label as
  the top "feature."
- Neural network scored exactly 0.5 AUC on both datasets from
  unscaled features saturating the MLP's weights, compounded by
  early stopping halting training after ~15–30 iterations on this
  imbalance level.
- `TrainedModel` fit a scaler internally but never returned it, so any
  inference after training would have silently fed unscaled data to
  scale-sensitive models.
- SHAP force plot rendered as a blank image (figure created before the
  call was saved, not the one the call actually drew on); a separate
  `TypeError` crashed the fraud explainability report entirely because
  sklearn tree ensembles return a differently-shaped `base_values`
  array than LightGBM/XGBoost/CatBoost.
- `pyproject.toml` pinned `mlflow`/`evidently`/`shap` to major versions
  whose APIs didn't match what Milestones 9–10 were actually built and
  tested against — a fresh install would have broken immediately.
- `docker-compose.yml`'s `POSTGRES_MULTIPLE_DATABASES` did nothing on
  the stock `postgres` image without an init script; the MLflow
  server's backend database would never have been created.
- `/predict` and `/model-info` were still returning Milestone 2's 501
  stubs despite Milestone 9 building the registry they were meant to
  use.

### Known gaps
Stated here rather than left for someone to discover:
- The credit-side demo scripts (Milestones 6–9) don't wire in the
  Milestone 5 five-table feature aggregation — only
  `tests/test_feature_engineering.py` exercises that path in full.
- No `poetry.lock` committed; installs resolve dependencies fresh.
- The Streamlit dashboard is still Milestone 2's page-routing shell —
  it doesn't call the API yet.
- Real Kaggle data was never available in the build environment;
  every milestone was validated against schema-accurate synthetic
  data instead (see each module's docstring for the fallback logic).
