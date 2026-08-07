# Deployment guide

Every command below is real and runnable — none of it was executed from
inside the environment that built this repo, since that sandbox has no
Docker daemon and no access to Render/Railway/AWS/Azure. Run these
yourself; where something needs your own credentials or account, that's
called out explicitly rather than glossed over.

## 0. Prerequisites

- Docker and Docker Compose installed locally.
- `data/raw/` populated (`bash scripts/download_data.sh`) if you want to
  train on the real datasets rather than the synthetic fallback the
  pipeline uses automatically when `data/raw/` is empty.
- Copy `.env.example` to `.env` and fill in real values before deploying
  anywhere that isn't purely local.

## 1. Local: Docker Compose

```bash
docker compose -f docker/docker-compose.yml up --build
```

This starts four services: `postgres` (backing both the MLflow tracking
store and, in principle, an application audit DB — see
`docker/postgres-init/init-multiple-dbs.sh` for how both databases
actually get created, since the plain `postgres` image only creates one
by default), `mlflow` (the tracking server + registry UI at
`http://localhost:5000`), `api` (FastAPI at `http://localhost:8000`,
docs at `/docs`), and `dashboard` (Streamlit at `http://localhost:8501`).

Train and register a champion model against the running stack:

```bash
python -m src.pipelines.train_pipeline data=fraud mlflow.tracking_uri=http://localhost:5000
python -m src.pipelines.train_pipeline data=credit mlflow.tracking_uri=http://localhost:5000
```

Then `/predict` and `/model-info` on the `api` service will serve real
predictions instead of a 503.

## 2. Render

`render.yaml` at the repo root is a Blueprint — Render reads it
automatically when you connect the repo.

1. Push this repo to GitHub (see Milestone 11 for the repo polish —
   functionally, any GitHub remote works for this step today).
2. In the Render dashboard: **New > Blueprint**, connect the repo.
   Render will read `render.yaml` and propose the `credit-risk-fraud-api`
   and `credit-risk-fraud-dashboard` web services plus the
   `credit-risk-fraud-db` Postgres database.
3. `MLFLOW_TRACKING_URI` is marked `sync: false` in the blueprint — Render
   will prompt you to set it manually. For a single-instance deployment
   without a separate MLflow service, `sqlite:///mlflow.db` works but
   won't persist across deploys (Render's filesystem is ephemeral) —
   point it at a real MLflow server, or at `postgresql://` credentials
   from the provisioned database, for anything you care about keeping.
4. Deploy. Render builds both Dockerfiles and wires the dashboard's
   `API_BASE_URL` to the API service's internal hostname automatically
   (the `fromService` reference in `render.yaml`).

## 3. Railway

`railway.toml` at the repo root configures the **API** service.

1. `railway login`, then `railway init` from the repo root (or connect
   the GitHub repo from the Railway dashboard instead — either works).
2. `railway up` deploys the API using `docker/Dockerfile.api`, per
   `railway.toml`.
3. Add the dashboard as a **second Railway service** pointed at the same
   repo: in the Railway dashboard, **New Service > GitHub Repo** (same
   repo again), then under that service's **Settings > Build**, set
   *Dockerfile Path* to `docker/Dockerfile.dashboard`. Railway doesn't
   have a stable multi-service single-TOML syntax as of writing this, so
   this one step is UI-driven rather than declared in `railway.toml`.
4. Add a Postgres plugin from the Railway dashboard (**New > Database >
   PostgreSQL**) if you want a managed Postgres instead of running one
   in a container; set `MLFLOW_TRACKING_URI` and `DATABASE_URL` as
   environment variables on the relevant services under each service's
   **Variables** tab.

## 4. AWS EC2

No CloudFormation/Terraform here — this is a straightforward
single-instance Docker Compose deployment, appropriate for a portfolio
project's actual budget:

1. Launch an EC2 instance (Ubuntu 24.04 LTS, `t3.medium` or larger — the
   TabNet/XGBoost/CatBoost training step benefits from more than the
   `t3.micro` free-tier RAM). Open inbound ports 8000 (API), 8501
   (dashboard), and 5000 (MLflow UI) in the security group — or put a
   reverse proxy in front of just port 443 for anything beyond your own
   testing.
2. SSH in and install Docker:
   ```bash
   ssh -i your-key.pem ubuntu@<ec2-public-ip>
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker $USER
   sudo apt-get install -y docker-compose-plugin
   # log out and back in for the group change to apply
   ```
3. Clone the repo and bring the stack up:
   ```bash
   git clone <your-repo-url>
   cd credit-risk-fraud-platform
   cp .env.example .env  # edit with real values
   docker compose -f docker/docker-compose.yml up -d --build
   ```
4. Point a domain at the instance's Elastic IP and put nginx or Caddy in
   front for TLS if this needs to be reachable outside your own testing
   — not included here since it's identical to any other Dockerized
   app on EC2, not specific to this project.

## 5. Azure (Container Apps)

Azure Container Apps is the closer equivalent to Render/Railway (managed,
no VM to patch) versus EC2's raw-VM approach:

```bash
az login
az group create --name credit-risk-fraud-rg --location eastus

az acr create --resource-group credit-risk-fraud-rg \
  --name creditriskfraudacr --sku Basic

az acr build --registry creditriskfraudacr \
  --image credit-risk-fraud-api:latest \
  --file docker/Dockerfile.api .

az acr build --registry creditriskfraudacr \
  --image credit-risk-fraud-dashboard:latest \
  --file docker/Dockerfile.dashboard .

az containerapp env create --name credit-risk-fraud-env \
  --resource-group credit-risk-fraud-rg --location eastus

az containerapp create --name credit-risk-fraud-api \
  --resource-group credit-risk-fraud-rg \
  --environment credit-risk-fraud-env \
  --image creditriskfraudacr.azurecr.io/credit-risk-fraud-api:latest \
  --target-port 8000 --ingress external \
  --env-vars MLFLOW_TRACKING_URI=<your-mlflow-url>
```

Repeat the last `az containerapp create` command for the dashboard image
on port 8501. Azure Database for PostgreSQL (`az postgres flexible-server
create`) is the managed equivalent of the `postgres` container for
anything beyond local testing.

## What's genuinely not done here

- No TLS/reverse-proxy config — every target above assumes you'll put
  one in front before this is public.
- No `poetry.lock` committed (see Milestone 9's summary) — builds above
  resolve dependencies fresh each time rather than from a pinned lock
  file, which is slower and technically less reproducible.
- `/train` and `/retrain` are still not wired for synchronous HTTP
  triggering anywhere above (see `api/main.py`'s module docstring) — none
  of these deployment targets change that.
