from __future__ import annotations

from contextlib import asynccontextmanager
import os
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.benchmarks import run_benchmarks
from app.graph_engine import BASE_DATA, EDGE_DATA, DEVICE, HIST_DATA, MODEL_PATH, GraphRuntime

runtime = GraphRuntime()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runtime.load()
    yield


app = FastAPI(
    title="Edunexus GCN Inference API",
    version="1.1.0",
    lifespan=lifespan,
)

cors_origins = [
    o.strip()
    for o in os.getenv("CORS_ORIGINS", "http://localhost:5000,http://127.0.0.1:5000").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


class PredictRequest(BaseModel):
    student: dict[str, Any]
    community_students: list[dict[str, Any]] = []
    edges: list[dict[str, str]] = []
    kind: str = "baseline"


@app.get("/health")
def health():
    ckpt = runtime.checkpoint or {}
    in_dim = int(ckpt.get("input_features", 287))
    hid_dim = int(ckpt.get("hidden_features", 48))
    out_dim = len(runtime.class_names) or int(ckpt.get("num_classes", 3))
    arch = str(ckpt.get("architecture", "InductiveTwoHopGCN"))
    return {
        "status": "ok",
        "model_loaded": runtime.model is not None,
        "load_error": runtime.load_error,
        "base_dataset_present": BASE_DATA.exists(),
        "base_edges_present": EDGE_DATA.exists(),
        "historical_predictions_present": HIST_DATA.exists(),
        "base_node_count": len(runtime.base_ids),
        "base_edge_count": len(runtime.base_edges),
        "historical_prediction_count": runtime.hist_count,
        "historical_prediction_distribution": runtime.hist_class_distribution,
        "device": str(DEVICE),
        "checkpoint": MODEL_PATH.name,
        "architecture": f"{arch} ({in_dim}->{hid_dim}->{hid_dim}->{out_dim})",
        "layer_dimensions": [in_dim, hid_dim, hid_dim, out_dim],
        "classes": runtime.class_names,
        "class_to_index": runtime.class_to_index,
        "target_column": runtime.target_column,
        "model_metadata": runtime.model_metadata,
    }


@app.get("/model-info")
def model_info():
    if runtime.model is None:
        raise HTTPException(503, f"Model unavailable: {runtime.load_error}")
    return runtime.model_metadata


@app.get("/historical-predictions")
def historical_predictions(limit: int = Query(default=300, ge=1, le=1000)):
    if not HIST_DATA.exists():
        raise HTTPException(503, "Missing historical_predictions.csv")
    return runtime.get_historical_predictions(limit=limit)


@app.post("/reload")
def reload_model():
    runtime.load()
    if runtime.model is None:
        raise HTTPException(500, runtime.load_error)
    return {
        "loaded": True,
        "base_node_count": len(runtime.base_ids),
        "base_edge_count": len(runtime.base_edges),
        "historical_prediction_count": runtime.hist_count,
        "classes": runtime.class_names,
        "has_ground_truth_labels": runtime.has_ground_truth_labels,
    }


@app.post("/predict")
def predict(req: PredictRequest):
    if runtime.model is None:
        raise HTTPException(503, f"Model unavailable: {runtime.load_error}")
    if not BASE_DATA.exists():
        raise HTTPException(
            503,
            "Missing original training feature dataset. Place the original CSV at ml-service/data/base_students.csv.",
        )
    try:
        return runtime.predict(req.student, req.community_students, req.edges, req.kind)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.post("/explain")
def explain(req: PredictRequest):
    if runtime.model is None:
        raise HTTPException(503, f"Model unavailable: {runtime.load_error}")
    if not BASE_DATA.exists():
        raise HTTPException(503, "Missing base_students.csv")
    try:
        return runtime.explain(req.student, req.community_students, req.edges, req.kind)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:
        raise HTTPException(400, str(exc))


@app.get("/graph/summary")
def graph_summary(limit: int = Query(default=120, ge=20, le=600)):
    try:
        return runtime.graph_summary(limit=limit)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))


@app.get("/benchmarks")
def benchmarks(refresh: bool = False):
    try:
        return run_benchmarks(runtime, force=refresh)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc))
    except Exception as exc:
        raise HTTPException(500, str(exc))
