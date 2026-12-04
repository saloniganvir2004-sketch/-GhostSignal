# GhostSignal

GhostSignal is an experimental equipment-sensor analysis application built around a sequence reconstruction model and sensor-baseline deviation analysis.

## Project Creator & Ownership

**Created and developed by Saloni Ganvir**
GitHub: [saloniganvir2004-sketch](https://github.com/saloniganvir2004-sketch)
Project: GhostSignal — Predictive Equipment Maintenance and Anomaly Detection.

GhostSignal is an independently developed AI/ML engineering project. The project design, implementation, model integration, and deployment workflow are documented in this repository.

## Deploy free with Streamlit Community Cloud

1. Push this repository to GitHub.
2. Open https://share.streamlit.io/ and connect your GitHub account.
3. Select this repository and branch.
4. Set the main file path to `frontend/app.py`.
5. Select **Python 3.12** in the deployment advanced settings.
6. Deploy. Streamlit installs the dependencies from the root `requirements.txt`.

The deployment uses CPU-only PyTorch. The model, scaler, threshold, configuration and healthy reference profile are included under `models/`.

## Run locally

Python 3.12 is recommended.

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-local.txt
streamlit run frontend/app.py
```

Open http://localhost:8501.

The optional FastAPI development API and its tests use development-only dependencies:

```bash
python -m pip install -r requirements-dev.txt
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

The FastAPI service is not required by the deployed Streamlit application.

## Pages

- **Dashboard:** starts empty and displays only data analysed in the current browser session.
- **Equipment Monitoring:** per-engine results from the current session's uploaded dataset.
- **Sensor Forensics:** deviations against the configured NASA C-MAPSS healthy reference profile.
- **Equipment Health Analytics:** experimental health-indicator and anomaly-score views; it does not predict RUL.
- **CSV Upload:** runs the Generator model on compatible uploaded data.
- **Model Performance:** runs a separate NASA C-MAPSS FD001 benchmark when explicitly requested. Benchmark data never populates the customer dashboard.

## CSV format and compatibility

The current model expects `engine_id`, `cycle`, and the 15 sensor columns listed in `models/config.json`. Each engine must contain at least 30 consecutive cycle records. The uploaded sensor definitions, units, operating conditions and sampling cadence must be compatible with the NASA C-MAPSS FD001 training data. Matching column names alone does not establish compatibility.

Maximum upload size is 25 MB.

## Data handling

Customer upload results are held in Streamlit session state and are not written to project files or a shared database. They are cleared when the browser session ends or the user selects **Clear this session's results**. This is appropriate for a public demonstration, not for confidential customer data or guaranteed long-term storage.

Streamlit Community Cloud is a shared free hosting service. Do not upload sensitive, confidential, regulated or safety-critical industrial data.

## Model limitations

- The anomaly detector uses Generator reconstruction error and a threshold derived from the project's validation process.
- The health indicator is a mathematical transformation of anomaly score, not a calibrated probability of failure or a certified health score.
- Sensor Forensics compares readings with a reference profile derived from NASA C-MAPSS FD001 training records; it is not a customer-specific baseline unless separately established.
- Benchmark metrics are research evaluation results and do not demonstrate reliability on arbitrary industrial machinery.
- Outputs are experimental decision-support information, not confirmed fault diagnoses or maintenance instructions.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

## Project structure

```text
backend/       Model, inference, data loading, optional FastAPI API
frontend/      Streamlit application
models/        Generator weights, scaler, threshold, configuration, baseline
data/          NASA C-MAPSS benchmark data
tests/         Automated tests
```
