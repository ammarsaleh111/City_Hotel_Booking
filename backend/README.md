# City Hotel Booking Dashboard

The dashboard uses React, Vite, and Recharts for the UI, and FastAPI, Pandas, and Joblib for the API. Use Python 3.10+ and Node.js 22.12+.

## Run locally

From the repository root, set up and start the API:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r backend/requirements.txt
uvicorn backend.main:app --reload --port 8000
```

On Windows PowerShell, activate the virtual environment with `.venv\Scripts\Activate.ps1`.

In a second terminal, from the repository root:

```bash
cd frontend
npm ci
npm run dev
```

Open [the dashboard](http://localhost:5173) or [the API documentation](http://localhost:8000/docs). Vite forwards relative `/api` requests to FastAPI. Set `DASHBOARD_API_PROXY` to use a different upstream in Vite. For a build served separately from the API, set `VITE_API_URL` to the backend origin before running `npm run build` and set `DASHBOARD_ORIGINS` on the backend to the comma-separated frontend origins. The defaults allow direct requests from `localhost:5173` and `127.0.0.1:5173`.

## Project inputs

| Dashboard data | Existing source |
| --- | --- |
| Dataset totals and historical cancellation share | `data/raw/H2.csv` via the project loader. Feature count excludes the two targets `ADR` and `IsCanceled`. |
| Regression and classification comparisons | `outputs/<task>/comparison.csv` and `outputs/<task>/tuning/comparison.csv`, plus neighboring `metadata.json` when present. Current classification files use the legacy names `tuning/comparison_classification.csv`, `baseline/baseline_comparison_classification.csv`, and `tuning/search_trials_searchtrials.csv`. |
| Clustering comparisons, search trials, profiles, and plots | Saved CSV and PNG files in `outputs/clustering/`. K-Means supplies the project’s saved booking profiles. |
| ADR prediction | `artifacts/adr_best_pipeline.joblib` |
| Cancellation prediction | `artifacts/classification_best_pipeline.joblib` |

Refresh data rereads the experiment reports. The dataset summary is refreshed when the source file changes. The API loads trusted supervised artifacts once per server process. Restart the backend after adding or replacing an artifact. Use the package versions recorded by the originating experiment when loading an artifact.

Predictions call the original task-specific input preparation and fitted pipeline. The cancellation request leaves `DepositType` missing for the pipeline’s fitted imputer because the repository flags its booking-time provenance for verification. Derived totals come from the original preparation helpers.

The current repository checkout contains clustering and classification reports. There are no saved regression reports or fitted supervised artifacts. The API returns HTTP 503 for a valid prediction request while its artifact is unavailable. Validation errors return HTTP 422.

## API routes

| Method | Route |
| --- | --- |
| GET | `/api/health` |
| GET | `/api/dataset/summary` |
| GET | `/api/dashboard/summary` |
| GET | `/api/models/comparison` |
| GET | `/api/models/tuning` |
| GET | `/api/regression/results` |
| POST | `/api/regression/predict` |
| GET | `/api/classification/results` |
| POST | `/api/classification/predict` |
| GET | `/api/clustering/results` |
| GET | `/api/clustering/visualization` |
| GET | `/api/clustering/visualization/{filename}` |
