import io
import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from app.model import RetinaModel
from app.schemas import HealthResponse, PredictionResponse

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg", "image/png"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at startup
    app.state.model = RetinaModel(os.getenv("MODEL_PATH", "/models/model.pt"))
    yield


app = FastAPI(title="AI Eye Screening - Inference API", version="0.1.0", lifespan=lifespan)


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    return HealthResponse(status="ok", weights_loaded=request.app.state.model.weights_loaded)


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...)) -> PredictionResponse:
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail="Only JPEG and PNG images are accepted")

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File larger than 10 MB")

    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Invalid image file")

    start = time.perf_counter()
    # Run CPU-bound inference outside the event loop
    prediction = await run_in_threadpool(request.app.state.model.predict, image)
    inference_ms = round((time.perf_counter() - start) * 1000, 1)

    return PredictionResponse(
        grade=prediction.grade,
        label=prediction.label,
        confidence=prediction.confidence,
        is_urgent=prediction.is_urgent,
        inference_ms=inference_ms,
    )
