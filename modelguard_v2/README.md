# ModelGuard 2.0 — ML Model Risk Auditor

ModelGuard is rebuilt as a clean **FastAPI backend + simple interactive web frontend**. The audit engine is a deterministic pipeline rather than business logic embedded in the UI.

## Why API + pipeline?

Use **both**:
- The **pipeline** is the actual audit engine and guarantees that validation, data quality, model evaluation, leakage, fairness and reproducibility run in a controlled order.
- **FastAPI** exposes the pipeline as a reusable API. This gives you automatic interactive API documentation at `/docs`, ReDoc at `/redoc`, and OpenAPI at `/openapi.json`.
- The frontend is only a presentation layer and calls the API. This separation makes the project easier to test, explain and extend.

## Pipeline

`Upload → Validate → Profile → Data Quality → Baseline Model → Leakage Screen → Fairness Screen → Reproducibility → Risk Findings → Score → Report`

## Run

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.api.main:app --reload
```

Open:
- http://127.0.0.1:8000/ — frontend
- http://127.0.0.1:8000/docs — Swagger UI
- http://127.0.0.1:8000/redoc — ReDoc

## Supported files

CSV, XLSX and XLS.

## Important audit behaviour

All risk outputs are **screening indicators**, not proof of a production defect. The baseline model uses preprocessing inside a scikit-learn Pipeline to reduce leakage during preprocessing. Rare target classes are handled safely by disabling stratification when a class cannot support a stratified split. ROC-AUC is only reported when it can be computed safely.
