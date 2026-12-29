# TriageDesk

A support-ticket assistant. Week 1 is the MLOps layer: a small trained model
sorts tickets into five categories, MLflow records every training run, and a
FastAPI service answers with whichever model version is currently the champion.

```
generate_tickets.py -> train.py -> MLflow (runs + model registry) -> FastAPI /classify
```

## Run it

You need Python 3.11 or newer (`python3 --version`). CI and Docker use 3.13.

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest -q                                   # 8 tests
python data/generate_tickets.py             # makes data/tickets.csv
export PYTHONPATH=src
python -m triagedesk.train                  # trains, records, promotes
uvicorn triagedesk.api:app --reload         # http://localhost:8000/docs
```

In a second terminal:

```sh
curl -s localhost:8000/classify -H 'Content-Type: application/json' \
  -d '{"text": "I was charged twice this month"}'
```

To see your training runs, from the project folder with `.venv` active:

```sh
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```

Or run everything in containers: `docker compose up --build`
(API on port 8000, MLflow on 5001).

## Read the code in this order

1. `data/generate_tickets.py`: where the tickets come from
2. `src/triagedesk/train.py`: train, score, record, promote
3. `src/triagedesk/api.py`: load the champion and serve it
4. `tests/`: what is guaranteed to work

## About the scores

| Test set | Macro F1 |
|---|---|
| Generated tickets | 0.927 |
| 25 handwritten tickets | 0.357 |

The generated test tickets use the same sentence templates as the training
tickets, so the first number mostly shows the model learned the templates.
The handwritten tickets use fresh wording, and there the model does badly.
The set is small, so treat 0.357 as a rough signal. All of this data is
synthetic; none of it comes from real customers.

## Your tasks

- [ ] **CI quality gate.** Fail the build if `f1_macro` is below 0.80.
      Hint: `train()` already returns the score, so exit with an error when it's low.
      Test it with `--C 0.0001`. Then decide: which of the two scores should the gate use?
- [ ] **Priority model.** Train a second model called `ticket-priority` and return both
      fields from `/classify`. Should the two be promoted together or separately?
- [ ] **Drift report.** Run `python data/generate_tickets.py --shift`, then compare the two
      files with [Evidently](https://docs.evidentlyai.com) and save an HTML report.
- [ ] **Request logs.** Log latency in ms and the predicted category for every `/classify`
      call as one JSON line. Don't log the ticket text: it can contain personal data.

Stretch: raise the handwritten score. Try more varied templates or a public dataset,
but don't train on the handwritten tickets, or they stop being a fair test.

## Be ready to explain

- Why the text step and the model are saved as one object
- Why the API asks for `@champion` instead of loading a file
- Why every answer includes `model_version`
- Why the new model and the champion are scored on the same test set
- Why 0.927 is misleading, and how you found out
