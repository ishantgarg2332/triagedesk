"""Train the category classifier, record the run, promote it if it's better.

    PYTHONPATH=src python -m triagedesk.train
    PYTHONPATH=src python -m triagedesk.train --C 0.01
"""
import argparse
import sys

from triagedesk.config import ALIAS, CATEGORY_MODEL, DATA_DIR, EXPERIMENT, TRACKING_URI  # first: sets MLflow options

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def build_pipeline(C: float = 1.0) -> Pipeline:
    """Text -> numbers -> category.

    Both steps are saved as ONE object. If the API had its own copy of the
    text step, the two could drift apart ("training-serving skew").
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        # pyrefly: ignore[unexpected-keyword]
        ("model", LogisticRegression(alpha=1 / C, max_iter=1000)),
    ])


def macro_f1(model, df: pd.DataFrame) -> float:
    """F1 averaged over categories, so rare ones count as much as common ones."""
    return float(f1_score(df["category"], model.predict(df["text"]), average="macro"))


def split(df: pd.DataFrame):
    return train_test_split(df, test_size=0.2, random_state=42, stratify=df["category"])


def champion_f1(test: pd.DataFrame) -> float | None:
    """Score the current champion on the same test set, or None if there isn't one."""
    try:
        MlflowClient().get_model_version_by_alias(CATEGORY_MODEL, ALIAS)
    except MlflowException as e:
        # Only "there is no champion yet" is expected. A server that's down
        # must stop the run, or a worse model could be promoted by accident.
        if e.error_code in ("RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"):
            return None
        raise
    return macro_f1(mlflow.sklearn.load_model(f"models:/{CATEGORY_MODEL}@{ALIAS}"), test)


def train(C: float = 1.0) -> dict:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)

    data = pd.read_csv(DATA_DIR / "tickets.csv")
    handwritten = pd.read_csv(DATA_DIR / "handwritten_tickets.csv")
    train_df, test_df = split(data)

    with mlflow.start_run():
        model = build_pipeline(C).fit(train_df["text"], train_df["category"])
        f1 = macro_f1(model, test_df)
        f1_handwritten = macro_f1(model, handwritten)

        mlflow.log_params({"C": C, "train_rows": len(train_df), "test_rows": len(test_df)})
        mlflow.log_metrics({"f1_macro": f1, "f1_handwritten": f1_handwritten})

        previous = champion_f1(test_df)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=CATEGORY_MODEL,
            serialization_format="skops",
        )
        version = info.registered_model_version

    promoted = f1 >= 0.80 and (previous is None or f1 > previous)
    if promoted:
        MlflowClient().set_registered_model_alias(CATEGORY_MODEL, ALIAS, version)

    return {"version": version, "f1_macro": f1, "f1_handwritten": f1_handwritten,
            "champion_f1": previous, "promoted": promoted}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, default=1.0,
                        help="Lower = simpler model, higher = fits training data harder")
    r = train(parser.parse_args().C)
    print(f"\nVersion {r['version']}")
    print(f"  F1 on generated test tickets: {r['f1_macro']:.3f}")
    print(f"  F1 on handwritten tickets:    {r['f1_handwritten']:.3f}")
    if r["champion_f1"] is not None:
        print(f"  Previous champion:            {r['champion_f1']:.3f}")
    print("  Promoted to champion" if r["promoted"] else "  Not promoted: below 0.80 or no better than the champion")

    if r["f1_macro"] < 0.80:
        sys.exit(f"Quality gate failed: F1 is {r['f1_macro']:.3f}, needs 0.80")
