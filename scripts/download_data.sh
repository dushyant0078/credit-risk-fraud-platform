#!/usr/bin/env bash
# Downloads the two Kaggle datasets used by this project.
# Requires the Kaggle CLI (`pip install kaggle`) and a valid
# ~/.kaggle/kaggle.json (or KAGGLE_USERNAME/KAGGLE_KEY env vars).
set -euo pipefail

RAW_DIR="data/raw"
mkdir -p "$RAW_DIR"

echo "Downloading IEEE-CIS Fraud Detection..."
kaggle competitions download -c ieee-fraud-detection -p "$RAW_DIR"
unzip -o "$RAW_DIR/ieee-fraud-detection.zip" -d "$RAW_DIR"

echo "Downloading Home Credit Default Risk..."
kaggle competitions download -c home-credit-default-risk -p "$RAW_DIR"
unzip -o "$RAW_DIR/home-credit-default-risk.zip" -d "$RAW_DIR"

echo "Done. Raw files are in $RAW_DIR/"
