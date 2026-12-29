"""Train a real model in a temporary folder, then call the real API with it."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from data.generate_tickets import CATEGORIES, generate
from triagedesk import api, config, train


@pytest.fixture(scope="module")
def first_run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("triagedesk")
    pd.DataFrame(generate(1500)).to_csv(tmp / "tickets.csv", index=False)
    pd.read_csv(config.DATA_DIR / "handwritten_tickets.csv").to_csv(
        tmp / "handwritten_tickets.csv", index=False)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(tmp)   # MLflow writes its model files to the current folder
        uri = f"sqlite:///{tmp / 'mlflow.db'}"
        mp.setattr(train, "DATA_DIR", tmp)
        mp.setattr(train, "TRACKING_URI", uri)
        mp.setattr(api, "TRACKING_URI", uri)
        yield train.train()


@pytest.fixture(scope="module")
def client(first_run):
    with TestClient(api.app) as c:
        yield c


def test_first_model_is_promoted(first_run):
    assert first_run["promoted"]
    assert first_run["f1_macro"] > 0.80


def test_worse_model_is_not_promoted(first_run):
    worse = train.train(C=0.0001)
    assert worse["f1_macro"] < first_run["f1_macro"]
    assert not worse["promoted"]


def test_classify(client):
    r = client.post("/classify", json={"text": "I was charged twice this month"})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == "billing"
    assert body["category"] in CATEGORIES
    assert 0 < body["confidence"] <= 1
    assert body["model_version"] == "1"


def test_empty_ticket_is_rejected(client):
    assert client.post("/classify", json={"text": ""}).status_code == 422
