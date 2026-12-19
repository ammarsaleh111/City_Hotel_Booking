import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from .schemas import Booking, ClassificationBooking, ClassificationPrediction, RegressionPrediction
from .services.data_service import dataset_summary
from .services.prediction_service import load_pca_pipelines, load_pipelines, predict
from .services.results_service import OUTPUT, PLOTS, TASKS, task_results, tuning_results, visualization


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.pipelines = load_pipelines()
    app.state.pca_pipelines = load_pca_pipelines()
    yield


app = FastAPI(title="City Hotel Booking API", lifespan=lifespan)
local_origins = "http://localhost:5173,http://127.0.0.1:5173"
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("DASHBOARD_ORIGINS", local_origins).split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def invalid_booking(_request: Request, exc: RequestValidationError):
    errors = [
        {"field": str(error["loc"][-1]), "message": error["msg"]}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": errors})


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/models/artifacts")
def model_artifacts(request: Request):
    return {
        "production": {
            task: saved.status(task)
            for task, saved in request.app.state.pipelines.items()
        },
        "pca": {
            task: saved.status(task)
            for task, saved in request.app.state.pca_pipelines.items()
        },
    }


@app.get("/api/dataset/summary")
def dataset():
    return dataset_summary()


@app.get("/api/dashboard/summary")
def dashboard():
    return {
        "dataset": dataset_summary(),
        "task_count": len(TASKS),
        "tasks": {task: task_results(task)["selection"] for task in TASKS},
    }


@app.get("/api/models/comparison")
def comparison():
    return {task: task_results(task) for task in TASKS}


@app.get("/api/models/tuning")
def tuning():
    return tuning_results()


@app.get("/api/regression/results")
def regression_results(request: Request):
    return {
        **task_results("regression"),
        "prediction": request.app.state.pipelines["regression"].status("regression"),
    }


@app.post("/api/regression/predict")
def regression_predict(booking: Booking, request: Request) -> RegressionPrediction:
    return predict("regression", request.app.state.pipelines["regression"], booking)


@app.get("/api/classification/results")
def classification_results(request: Request):
    return {
        **task_results("classification"),
        "prediction": request.app.state.pipelines["classification"].status("classification"),
    }


@app.post("/api/classification/predict")
def classification_predict(booking: ClassificationBooking, request: Request) -> ClassificationPrediction:
    return predict("classification", request.app.state.pipelines["classification"], booking)


@app.get("/api/clustering/results")
def clustering_results():
    return task_results("clustering")


@app.get("/api/clustering/visualization")
def clustering_visualization():
    return visualization()


@app.get("/api/clustering/visualization/{filename}")
def clustering_image(filename: str):
    path = OUTPUT / "clustering" / filename
    if filename not in PLOTS or not path.is_file():
        raise HTTPException(status_code=404, detail="Saved figure is unavailable.")
    return FileResponse(path, media_type="image/png")
