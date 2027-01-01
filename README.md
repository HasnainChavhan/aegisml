# AegisML — Reproducible MLOps & Churn Modeling

An end-to-end XGBoost workflow for synthetic customer churn, with reproducible data generation, stratified model evaluation, Optuna tuning, MLflow tracking, and a FastAPI inference dashboard.

**Current status:** Live synthetic-data inference workspace; not a real-world customer decision system.

[Deployment and verification map](https://github.com/HasnainChavhan/HasnainChavhan.github.io/blob/main/docs/DEPLOYMENT_STATUS.md)

A portfolio engineering project that trains an XGBoost classifier on **fictional, generated** customer records. The model learns the synthetic data generator, not verified real-world purchasing behavior. It is not a production customer decision system.

## Live interactive workspace

[Launch AegisML](https://aegisml-churn.onrender.com/) · [OpenAPI documentation](https://aegisml-churn.onrender.com/docs)

Hosted verification: sample inference completed and model metadata displayed a held-out synthetic test ROC AUC of 0.730, F1 of 0.563, accuracy of 0.720 and 800 training records. These are measured synthetic-data results, not real-world validation. Free hosting may have a cold start.

## Architecture

```mermaid
flowchart LR
 A[Seeded synthetic data] --> B[Stratified train/validation/test split]
 B --> C[Fit preprocessing on train only]
 C --> D[SMOTE on training rows]
 D --> E[Optuna tunes on validation]
 E --> F[Refit on development data]
 F --> G[Evaluate held-out test once]
 G --> H[Model, pipeline and measured metadata]
 H --> I[FastAPI inference]
```

## Run

```bash
python -m venv .venv
# Activate the environment
pip install -r requirements.txt
make data
make features
make train
make test
make run-api
```

Open http://localhost:8000/ for the inference workspace, or http://localhost:8000/docs for the API. Training defaults to local MLflow tracking in `mlruns/`; override `MLFLOW_TRACKING_URI` for your own server. The API loads the exact paths produced by training and reports recorded validation metadata, not fixed numbers. The test set is not used during hyperparameter selection.

| Endpoint | Purpose |
|---|---|
| GET /health | Readiness of model and preprocessing artifacts |
| GET /model/info | Measured held-out synthetic metrics when present |
| POST /predict | One fictional customer inference |
| POST /predict/batch | Bounded batch of up to 1,000 examples |

### Prediction inputs

Send the six features listed by `GET /model/info` to `POST /predict`. For `POST /predict/batch`, put one or more of these objects in the `customers` array.

```json
{
  "tenure": 24,
  "monthly_charges": 65.5,
  "total_charges": 1572.0,
  "contract_type": "Month-to-month",
  "internet_service": "Fiber optic",
  "tech_support": "No"
}
```

Existing clients can still send `online_security`, `payment_method`, `senior_citizen`, `partner` and `dependents`. These fields are optional and do not affect predictions.

Both prediction endpoints accept `"Yes"` or `"No"` for `tech_support`, the two values in the synthetic training data. Use `"internet_service": "No"` to indicate no internet access. An unsupported `tech_support` value returns HTTP 422 before inference. For a batch, the error identifies the invalid customer by its zero-based index and the entire batch is rejected.

## Deployment

The Docker build installs dependencies, trains using only generated data, and packages the resulting model artifacts. Run:

```bash
docker build -t aegisml .
docker run --rm -p 8000:8000 aegisml
```

The image is a reproducible **demo**. Do not serve real customer data without authentication, privacy safeguards, robust model validation, monitoring, load testing and a deployment approval. Free hosting may not have enough memory for training or inference.

## Results and limitations

Metric values are generated when the pipeline runs and stored in `models/xgboost_model.metrics.json`. Do not claim a fixed AUC on resumes unless a completed experiment with data provenance verifies it. SMOTE affects training data only; test data retains its original distribution. The probability is not calibrated to real-world churn. The API returns the six trained feature fields; additional accepted fields are retained for compatibility and are not used by the fitted pipeline.

[Portfolio](https://hasnainchavhan.github.io/).

The root web interface calls the same trained-model endpoints and reports measured metadata. No mocked model results are used in the UI.
