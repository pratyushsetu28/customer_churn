![Customer Churn ML Service architecture banner](docs/assets/banner.svg)

# Customer Churn ML Service

A tabular classification notebook connected to a Django model registry and prediction API.

[Source](https://github.com/pratyushsetu28/customer_churn) · [Portfolio](https://pratyushsetu28.github.io/pratyushsetu28/)

## Purpose and current scope

This project connects an offline telecom-customer churn experiment to a small model-serving application. The research notebook trains Random Forest and Extra Trees classifiers. The Django application loads the **Random Forest** artifact, registers its metadata and status, accepts JSON customer features, and records prediction requests and feedback.

The API is a legacy prototype built around Django 2.2-era code. Its notebook, feature encoders and saved artifacts are tightly coupled. The repository does not establish a current accuracy score or a production deployment.

## Architecture

```mermaid
flowchart TD
  CSV["Telecom customer CSV"] --> Notebook["research/Untitled.ipynb"]
  Notebook --> Artifacts["Mode values / label encoders / 100-tree models"]
  Artifacts --> Wrapper["RandomForestClassifier wrapper"]
  WSGI["WSGI startup"] --> Registry["MLRegistry + database metadata"]
  Wrapper --> Registry
  JSON["Customer JSON"] --> API["POST /api/v1/churn_classifier/predict"]
  Registry --> API
  API --> Prep["Encode categorical columns"] --> RF["predict_proba"]
  RF --> Response["Probability / label / request_id"]
  API --> Log["MLRequest records + feedback"]
```

## Read the implementation

| Path | Responsibility |
| --- | --- |
| `research/Untitled.ipynb` | Feature preparation, train/test split, training and joblib exports |
| `research/*.joblib` | Saved preprocessing objects and Random Forest / Extra Trees models |
| `backend/server/apps/ml/churn_classifier/random_forest.py` | Categorical encoding, prediction and label postprocessing |
| `backend/server/apps/ml/registry.py` | Register an endpoint, algorithm and initial status; map database IDs to live model objects |
| `backend/server/server/wsgi.py` | Instantiate the model and register `churn_classifier`, version `0.0.1`, status `production` |
| `backend/server/apps/endpoints/` | Metadata serializers, REST views, status management and request logging |

The notebook uses a 70/30 split (`random_state=1234`), mode imputation and `LabelEncoder` mappings for categorical features. Both ensembles are configured with `n_estimators=100`. The wrapper loads `train_mode.joblib`, `encoders.joblib` and `random_forest.joblib` relative to the current working directory. Extra Trees is trained/exported by the notebook but is not registered by the checked-in WSGI startup.

## Input/output contract

The existing test supplies these fields:

```json
{
  "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
  "Dependents": "No", "tenure": 1, "PhoneService": "No",
  "MultipleLines": "No phone service", "InternetService": "DSL",
  "OnlineSecurity": "No", "OnlineBackup": "Yes", "DeviceProtection": "No",
  "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
  "Contract": "Month-to-month", "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85,
  "TotalCharges": 29.85
}
```

A successful response has `probability`, `label`, `status` and an added `request_id`. Errors from preprocessing return `status: "Error"` and a message. Categories and feature order must match the training artifacts. There is no unknown-category fallback or robust input schema.

**Verify the label mapping before interpreting a response:** postprocessing returns `"No"` when `predict_proba()[1] > 0.5`, otherwise `"Yes"`. Inspect the trained estimator's `classes_` and target encoding to determine which class column 1 represents. The README does not assume that this probability means churn.

## Recreate the research environment

There is no checked-in dependency lock or verified modern bootstrap. Work in an isolated environment and record the compatible versions you establish. The old `django.conf.urls.url` imports require Django below 4 unless migrated; Django 2.2 is unsupported and must not be internet-facing.

A **legacy compatibility starting point**, not a tested lock:

```sh
git clone https://github.com/pratyushsetu28/customer_churn.git
cd customer_churn
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'Django>=2.2,<3' 'djangorestframework<3.13' pandas numpy scikit-learn joblib jupyter
jupyter notebook research/Untitled.ipynb
```

Use a Python interpreter compatible with the chosen old packages. The notebook contains an absolute Windows dataset path; replace it with `research/dataset.csv` or your own schema-compatible dataset. Retrain/re-export the mode, encoders and model together. Only load joblib files you trust; they are executable serialization, not inert data. Old sklearn artifacts may not load with a newer sklearn version.

## Run the API after compatibility repairs

Run from `backend/server`, because `../../research/` is interpreted relative to that directory:

```sh
cd backend/server
python manage.py migrate
python manage.py runserver 127.0.0.1:8000
```

For a persistent local signing key set `DJANGO_SECRET_KEY` outside Git. The current settings generate a temporary key if it is absent. Prior committed settings contain an old key; do not reuse it.

Save the sample JSON as `sample.json`, then:

```sh
curl -X POST http://127.0.0.1:8000/api/v1/churn_classifier/predict \
  -H 'Content-Type: application/json' --data-binary @sample.json
```

Optional query parameters are `status` (default `production`) and `version`. Metadata resources are `/api/v1/endpoints`, `/mlalgorithms`, `/mlalgorithmstatuses` and `/mlrequests` under the same `/api/v1` prefix. The request resource supports updating feedback. The prototype also has an `ab_testing` branch that randomly selects index 0 or 1; it needs explicit validation that exactly two eligible algorithms exist.

## Known gaps and verification

- Loaded mode-fill values are not applied by the inference wrapper; missing-value behavior differs from training.
- The notebook infers categoricals dynamically while the wrapper hardcodes a categorical list. Align these and preserve an explicit feature order.
- Status creation references `transaction` and `APIException` without importing them in the reviewed view file.
- Startup catches artifact/registry errors and prints them; a running HTTP server does not prove a model registered successfully.
- The source includes legacy generated files and an SQLite database. Create a fresh local database for experiments and do not reuse archived records as production data.
- Version selection and a metadata registry exist; automated rollout, monitoring, authorization and deployment are not established by this source.

This README is based on the notebook, wrapper, registry, views, routes, WSGI and existing tests. No model training, API integration run or saved-artifact deserialization was performed during this documentation update.

## Papers and implementation references

- Breiman (2001), [Random Forests](https://doi.org/10.1023/A:1010933404324) — ensemble method used by the registered estimator.
- Geurts, Ernst & Wehenkel (2006), [Extremely randomized trees](https://doi.org/10.1007/s10994-006-6226-1) — the notebook's second estimator family.
- [scikit-learn model persistence](https://scikit-learn.org/stable/model_persistence.html) — version and deserialization considerations.
- [Django REST Framework](https://www.django-rest-framework.org/) — API framework.
- [ML with Django](https://www.deploymachinelearning.com/) — related model-registry tutorial pattern. The checked-in source retains tutorial metadata such as the owner name `Piotr`; the serving scaffold should not be read as a novel model-serving research contribution.
