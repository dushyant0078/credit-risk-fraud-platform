# AI-Powered Credit Risk & Fraud Detection Platform

![CI](https://github.com/your-username/credit-risk-fraud-platform/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)
![Test coverage](https://img.shields.io/badge/coverage-96%25-brightgreen.svg)

> Replace `your-username` in the CI badge URL above with the actual
> GitHub path once this is pushed.

## Project overview

A production-shaped ML platform for two related, severe-class-imbalance
problems: **credit default risk** (Home Credit Default Risk) and
**transaction fraud detection** (IEEE-CIS Fraud Detection). Nine models
trained and compared per dataset, full evaluation with business
cost-matrix threshold optimization, SHAP/LIME explainability, MLflow
tracking + registry, and a FastAPI service serving real predictions
from the registry — not a notebook, a system with tests at every stage
(96% coverage, 63 tests, all run against real output rather than
"doesn't raise an exception").

**Status:** complete through Milestone 12 (final documentation).
`CHANGELOG.md` has the full build history, including every real bug
each stage caught along the way — that list is longer and more useful
than a simple feature log would be.

## Business problem

Both problems are asymmetric-cost, severe-imbalance binary
classification, but the asymmetry runs differently:

- **Fraud**: a missed fraudulent transaction (false negative) is close
  to a full loss; a false decline (false positive) costs conversion
  and customer trust, but far less per instance. Needs a real-time
  decision (low latency) and its own leakage discipline —
  `TransactionDT` is relative time, so training/evaluation must respect
  chronological order or the reported performance is fiction.
- **Credit default**: a missed default (false negative) is a loan
  loss; a false decline (false positive) is forgone interest margin on
  a loan that would have performed fine. Needs to be *explainable*, not
  just accurate — a real credit model has to support adverse-action
  reasoning under fair-lending regulation, which is why SHAP/LIME
  (Milestone 8) isn't polish, it's a requirement.

The throughline in the results (see `docs/results.md`): **the decision
threshold is as much a deliverable as the model.** At the textbook
default of 0.5, every model in this repo is close to useless on both
datasets — 0% to 20% recall. Cost-matrix threshold optimization is what
turns a well-ranked model into a usable one.

## Dataset

| | Fraud (IEEE-CIS) | Credit (Home Credit) |
|---|---|---|
| Source | [Kaggle: IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) | [Kaggle: Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk) |
| Scale | ~590K transactions | ~307K applications + 5 auxiliary tables |
| Target | `isFraud` (~3.5% positive) | `TARGET` (~8% positive) |
| Key features | `TransactionAmt`, `card1-6`, `addr1-2`, `C1-14`, `D1-15`, `M1-9`, `V1-339` (anonymized), identity table | `EXT_SOURCE_1/2/3` (bureau scores), income/credit amounts, + bureau/previous-application/POS/credit-card/installments history |

Full column-level definitions live as code, not just prose — see
`src/preprocessing/schema.py`. Neither dataset was available in the
build environment (no Kaggle credentials); every stage was built and
tested against schema-accurate synthetic data instead
(`src/utils/sample_data.py`) and falls back to it automatically when
`data/raw/` is empty.

## Architecture

```mermaid
flowchart TD
    User([User]) --> Dashboard[Streamlit Dashboard]
    Dashboard --> API[FastAPI Backend]
    API --> Predictor[Prediction Service]
    Predictor <--> Registry[(MLflow Model Registry<br/>champion alias)]
    Predictor --> Models[Model Ensemble<br/>LightGBM + XGBoost + CatBoost + TabNet + ...]

    subgraph mlops["MLOps & infrastructure"]
        Registry
        Monitoring[Evidently Drift Monitoring]
        DB[(Postgres)]
        CI[GitHub Actions CI/CD]
        Docker[Docker Compose]
    end

    Models -.feeds.-> Monitoring
```

### Prediction request flow

```mermaid
sequenceDiagram
    participant U as User
    participant D as Streamlit Dashboard
    participant A as FastAPI /predict
    participant R as MLflow Registry
    participant M as Champion Model

    U->>D: Enter transaction / application data
    D->>A: POST /predict
    A->>R: load_model("champion" alias)
    R-->>A: model artifact (cached after first call)
    A->>M: predict_proba(features)
    M-->>A: probability
    A-->>D: PredictionResponse
    D-->>U: Risk score + decision
```

## Installation

```bash
git clone <your-fork-url>
cd credit-risk-fraud-platform
make install          # poetry install
cp .env.example .env  # fill in real values
```

No Kaggle data required to develop against this repo — see **Dataset**
above. Run `bash scripts/download_data.sh` to fetch the real datasets
(needs `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`).

## Training

```bash
# Full nine-model pipeline with MLflow tracking + registry promotion
python -m src.pipelines.train_pipeline data=fraud
python -m src.pipelines.train_pipeline data=credit

# Or a lighter single-purpose CLI, one stage at a time:
python scripts/train_models.py --dataset fraud
```

Config is Hydra-driven (`configs/config.yaml` + `configs/data/*.yaml` +
`configs/model/*.yaml`), overridable from the CLI —
`mlflow.tracking_uri=http://localhost:5000` to point at the
docker-compose MLflow server instead of a local SQLite file, for
example.

## Evaluation

```bash
python scripts/run_evaluation.py --dataset fraud
```

Produces a full metrics table (accuracy/precision/recall/F1/MCC/
balanced accuracy/ROC-AUC/PR-AUC for every model) plus a deep-dive HTML
report (ROC/PR/calibration/lift/gain curves, confusion matrix, and
cost-matrix threshold optimization) for the best one. See
**[`docs/results.md`](docs/results.md)** for the actual numbers,
error analysis, and business-impact discussion — that's the
"RESULTS" deliverable in full, not duplicated here.

## Inference / API usage

```bash
uvicorn api.main:app --reload   # or docker compose up
```

```bash
curl http://localhost:8000/health

curl "http://localhost:8000/model-info?problem_type=credit_default"

curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "record_id": "A1",
        "problem_type": "credit_default",
        "features": {"AMT_INCOME_TOTAL": 180000, "EXT_SOURCE_2": 0.65, "...": "..."}
      }'
```

`/predict` and `/model-info` serve real predictions from whichever
model holds the MLflow registry's `champion` alias — see
`api/main.py`'s module docstring for exactly what "real" means here
(and for why `/train`/`/retrain` are deliberately still 501s, not
faked). Full interactive docs at `/docs` once the server's running.

## Deployment

See **[`docs/deployment.md`](docs/deployment.md)** — Docker Compose
(local), Render (`render.yaml`), Railway (`railway.toml`), AWS EC2,
and Azure Container Apps, with real commands for each and an explicit
list of what's *not* hardened yet (TLS, auth on the training
endpoints, a committed lockfile).

## Example output

Real rendered output from this repo's own code, not mockups — SHAP
explainability for the credit model (`src/explainability/`, full
reports in `reports/*_explainability_report.html`):

![SHAP summary plot](docs/images/shap_summary_credit_lightgbm.png)
![SHAP waterfall plot](docs/images/shap_waterfall_credit_lightgbm.png)

No dashboard/API UI screenshots — the Streamlit app (`dashboard/app.py`)
is still Milestone 2's page-routing shell and was never run behind a
browser in the build environment. The EDA, evaluation, and
explainability HTML reports in `reports/` are real and worth opening
directly if you want to see the full interactive output.

## Folder structure

```
credit-risk-fraud-platform/
├── api/                  FastAPI service (main.py, schemas.py)
├── dashboard/            Streamlit app
├── configs/              Hydra configs (data/, model/, root config.yaml)
├── data/                 raw/ processed/ external/ (gitignored except .gitkeep)
├── docker/               Dockerfiles + docker-compose.yml + postgres-init/
├── docs/                 deployment.md, results.md, images/
├── notebooks/            (empty scaffold — CLI/pipeline-first workflow instead)
├── reports/              Generated EDA/evaluation/explainability HTML + metrics CSVs
├── scripts/               Single-stage CLIs: download_data.sh, run_eda.py,
│                          train_models.py, run_evaluation.py, run_explainability.py
├── src/
│   ├── preprocessing/    Leakage-safe cleaning, encoding, splitting
│   ├── feature_engineering/  Fraud rolling/lag features; credit 5-table aggregation
│   ├── models/            Model registry + training orchestration
│   ├── evaluation/        Metrics, cost matrix, diagnostic plots
│   ├── explainability/    SHAP + LIME
│   ├── eda/                Reusable Plotly chart library
│   ├── monitoring/        Evidently drift detection
│   ├── pipelines/          MLflow utils + the Hydra-driven end-to-end pipeline
│   ├── deployment/        (placeholder — see docker/ and docs/deployment.md)
│   └── utils/              Logging, synthetic sample-data generators
├── tests/                  63 tests, 96% coverage, real assertions on real output
├── dvc.yaml, .dvc/          DVC pipeline definition
├── render.yaml, railway.toml  Deployment blueprints
└── pyproject.toml           Poetry, tool config (black/isort/ruff/mypy/pytest)
```

## Future scope

Stated plainly rather than left implicit — see `CHANGELOG.md`'s
*Known gaps* section for the full list, and the highlights:

- Validate every result in `docs/results.md` against the real
  590K-row / 307K-row Kaggle data — everything here was built and
  tested against synthetic data.
- Wire the Streamlit dashboard to the API (it currently doesn't call
  it) and the credit-side demo scripts to the full Milestone 5
  five-table feature aggregation (currently only the test suite
  exercises that path).
- Turn `/train`/`/retrain` into real endpoints backed by a job queue
  (Celery, SQS, a Cloud Run job) instead of leaving them unwired.
- Calibrate `src/evaluation/cost_matrix.py`'s FN:FP ratios against real
  unit economics (chargeback amounts, loss-given-default) instead of
  the current illustrative 10:1 / 5:1 placeholders.
- Commit a `poetry.lock` for reproducible builds.
- Add authentication/TLS in front of the API before any real deployment.

## Contributing

See `CONTRIBUTING.md` for dev setup and conventions,
`CODE_OF_CONDUCT.md` for community standards, and `SECURITY.md` for
reporting vulnerabilities.

## Contributors

Built by Dushyant ([GitHub profile link — add yours here]) as a
portfolio project. Issues and PRs welcome — see `CONTRIBUTING.md`.

## License

MIT — see `LICENSE`.
