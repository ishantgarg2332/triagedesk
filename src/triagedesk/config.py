"""Settings shared by training and the API."""
import os
from pathlib import Path

# MLflow sends usage data home by default. Must be set before importing mlflow.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

# Default: a local SQLite file, so there is nothing to install or start.
# Docker Compose sets this to the MLflow server instead.
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{ROOT / 'mlflow.db'}"

EXPERIMENT = "triagedesk"
CATEGORY_MODEL = "ticket-category"
ALIAS = "champion"   # "the version production should use"
