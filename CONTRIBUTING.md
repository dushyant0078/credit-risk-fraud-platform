# Contributing

## Setup

```bash
git clone <your-fork-url>
cd credit-risk-fraud-platform
make install          # poetry install
cp .env.example .env  # fill in real values
```

No Kaggle data required to develop against this repo — every pipeline
stage falls back to schema-accurate synthetic data
(`src/utils/sample_data.py`) when `data/raw/` is empty, and the whole
test suite runs against that synthetic data. Run
`bash scripts/download_data.sh` only when you want to validate against
the real datasets (needs your own Kaggle API credentials).

## Before opening a PR

```bash
make format   # black + isort
make lint     # ruff + mypy
make test     # pytest, with coverage
```

CI (`.github/workflows/ci.yml`) runs the same four checks on every push
and PR — a green `make test` locally doesn't guarantee a green CI run
(different Python patch version, fresh dependency resolution), but it
catches the overwhelming majority of issues before you push.

## Conventions

- **Leakage safety is non-negotiable.** Any new feature or encoder must
  be fit on the training split only (see `src/preprocessing/encoding.py`
  and `src/feature_engineering/fraud_features.py`'s docstrings for the
  pattern) and covered by a test that would fail if it leaked — see
  `test_pipeline_output_never_contains_the_raw_target_column` and
  `test_fraud_rolling_features_exclude_current_row` for the shape those
  tests take.
- **New code needs a real, executed test**, not just a plausible one —
  several bugs in this repo's own history (documented in commit
  messages and milestone summaries) were caught specifically because a
  test asserted on actual output shape/content rather than "runs
  without raising."
- **Type hints on public functions**, checked by `mypy` per
  `pyproject.toml`'s `[tool.mypy]` config.
- Formatting is `black` + `isort`, both enforced by CI — run `make
  format` rather than hand-formatting.
- Config changes (new model hyperparameters, new dataset paths) belong
  in `configs/`, not hardcoded in `src/` — see the existing
  `configs/model/*.yaml` files for the pattern.

## Project structure

See `README.md`'s repository layout section, or `docs/deployment.md`
for anything deployment-related. Milestone-by-milestone build notes
live in `CHANGELOG.md`.
