# AI-Powered Credit Risk & Fraud Detection Platform

![CI](https://github.com/dushyant0078/credit-risk-fraud-platform/actions/workflows/ci.yml/badge.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)
![Test coverage](https://img.shields.io/badge/coverage-96%25-brightgreen.svg)

An end-to-end ML platform for two classic fintech problems: **credit default risk** (Home Credit Default Risk) and **transaction fraud detection** (IEEE-CIS Fraud Detection). Nine models trained and compared per dataset, SHAP/LIME explainability, MLflow tracking and model registry, and a FastAPI service that actually serves predictions from the registry.

63 tests, 96% coverage. `CHANGELOG.md` has the full build log if you want the details.

## Why these two problems

Fraud and credit default are both severely imbalanced classification problems, but the cost of getting it wrong is different for each:

- **Fraud** — missing a fraudulent transaction is basically a full loss. A false decline just annoys a customer. Needs to run in real time, and `TransactionDT` is relative time (not a real timestamp), so training/eval has to respect chronological order or the numbers are meaningless.
- **Credit default** — missing a default is a loan loss; wrongly declining a good applicant is lost interest margin. This one also has to be explainable, not just accurate — credit decisions need to support adverse-action reasoning, so SHAP/LIME aren't optional extras here.

Biggest lesson from the results (`docs/results.md`): the decision threshold matters as much as the model. At the default 0.5 cutoff, basically every model here has near-zero recall on both datasets. Tuning the threshold against a real cost matrix is what makes any of this usable.

## Dataset

|              | Fraud (IEEE-CIS)                                                                                        | Credit (Home Credit)                                                                                                      |
| ------------ | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Source       | [Kaggle: IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection)            | [Kaggle: Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk)                          |
| Size         | ~590K transactions                                                                                      | ~307K applications + 5 related tables                                                                                     |
| Target       | `isFraud` (~3.5% positive)                                                                              | `TARGET` (~8% positive)                                                                                                   |
| Key features | `TransactionAmt`, `card1-6`, `addr1-2`, `C1-14`, `D1-15`, `M1-9`, `V1-339` (anonymized), identity table | `EXT_SOURCE_1/2/3` bureau scores, income/credit amounts, bureau/previous-application/POS/credit-card/installments history |

Column definitions live in `src/preprocessing/schema.py`, not just in this README.

I didn't have Kaggle credentials in my build environment, so everything here was built and tested against synthetic data that matches the real schema (`src/utils/sample_data.py`). The pipeline falls back to it automatically whenever `data/raw/` is empty — swap in the real CSVs via `scripts/download_data.sh` and it just works.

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

### Prediction flow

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

## Getting started

```bash
git clone https://github.com/dushyant0078/credit-risk-fraud-platform.git
cd credit-risk-fraud-platform
make install
cp .env.example .env
```

You don't need Kaggle data to run this — see the Dataset section above. If you want the real datasets, run `bash scripts/download_data.sh` (needs `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`).

## Training

```bash
# Full pipeline: trains all 9 models, logs to MLflow, promotes the best one
python -m src.pipelines.train_pipeline data=fraud
python -m src.pipelines.train_pipeline data=credit

# Or just one stage at a time:
python scripts/train_models.py --dataset fraud
```

Config is Hydra-based (`configs/config.yaml` + `configs/data/*.yaml` + `configs/model/*.yaml`), so you can override anything from the CLI — e.g. `mlflow.tracking_uri=http://localhost:5000` to point at the docker-compose MLflow server instead of a local SQLite file.

## Evaluation

```bash
python scripts/run_evaluation.py --dataset fraud
```

This spits out a full metrics table (accuracy, precision, recall, F1, MCC, balanced accuracy, ROC-AUC, PR-AUC) for every model, plus an HTML report with ROC/PR/calibration/lift/gain curves and cost-based threshold optimization for the top one. Actual numbers, error analysis, and the business-impact writeup are in **[`docs/results.md`](docs/results.md)**.

## API usage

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

`/predict` and `/model-info` pull from whichever model currently holds the `champion` alias in the MLflow registry. `/train` and `/retrain` are still 501s on purpose — training can take minutes with TabNet in the mix, and I didn't want to fake a synchronous endpoint for something that really needs a job queue behind it. See `api/main.py` if you're curious. Full interactive docs at `/docs` once it's running.

## Deployment

Docker Compose (local), Render, Railway, AWS EC2, and Azure Container Apps are all covered in **[`docs/deployment.md`](docs/deployment.md)**, with real commands for each. Also lists what's not hardened yet — no TLS, no auth on the training endpoints, no committed lockfile.

## Example output

SHAP explainability for the credit model, straight from `src/explainability/`:

![SHAP summary plot](docs/images/shap_summary_credit_lightgbm.png)
![SHAP waterfall plot](docs/images/shap_waterfall_credit_lightgbm.png)

No dashboard screenshots — the Streamlit app is still just a page-routing shell and isn't wired to the API yet. The full interactive EDA/evaluation/explainability reports are in `reports/` if you want to poke around.

## Folder structure

```
credit-risk-fraud-platform/
├── api/                       FastAPI service
├── dashboard/                 Streamlit app
├── configs/                   Hydra configs
├── data/                      raw/ processed/ external/
├── docker/                    Dockerfiles + docker-compose.yml
├── docs/                      deployment.md, results.md, images/
├── reports/                   Generated HTML reports + metrics CSVs
├── scripts/                   download_data.sh, run_eda.py, train_models.py, ...
├── src/
│   ├── preprocessing/         Leakage-safe cleaning, encoding, splitting
│   ├── feature_engineering/   Fraud rolling/lag features, credit table aggregation
│   ├── models/                Model registry + training
│   ├── evaluation/            Metrics, cost matrix, diagnostic plots
│   ├── explainability/        SHAP + LIME
│   ├── eda/                   Plotly chart library
│   ├── monitoring/            Evidently drift detection
│   ├── pipelines/             MLflow utils + end-to-end training pipeline
│   └── utils/                 Logging, synthetic data generators
├── tests/                     63 tests, 96% coverage
├── dvc.yaml, .dvc/            DVC pipeline
├── render.yaml, railway.toml  Deployment configs
└── pyproject.toml
```

## What's next

- Run everything against the real Kaggle data — this was all built and validated on synthetic data.
- Wire the Streamlit dashboard up to the API.
- Turn `/train` and `/retrain` into real async endpoints behind a job queue.
- Replace the illustrative cost-matrix ratios with real unit economics.
- Commit a `poetry.lock`.
- Add auth/TLS before this goes anywhere near production.

Full list in `CHANGELOG.md`.

## Contributing

See `CONTRIBUTING.md` for setup and conventions, `CODE_OF_CONDUCT.md` for community standards, `SECURITY.md` for reporting issues.

## Contributor

Built by [Dushyant](https://github.com/dushyant0078). Issues and PRs welcome.

## License

MIT — see `LICENSE`.
