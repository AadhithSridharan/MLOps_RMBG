import base64
import binascii
import io
import logging
import threading
import time
from contextlib import asynccontextmanager
from enum import StrEnum

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from app import __version__
from app.config import get_settings
from app.download import ensure_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("rmbg")

settings = get_settings()
state: dict = {"model": None, "error": None}


def _load_model() -> None:
    try:
        from app.model import BackgroundRemover  # heavy import (torch)

        model_dir = ensure_model(
            settings.model_dir, settings.model_id, settings.hf_token, settings.model_revision
        )
        state["model"] = BackgroundRemover(model_dir, settings.device, settings.image_size)
    except Exception as e:  # keep the server up so /ready can report the failure
        log.exception("Model failed to load")
        state["error"] = str(e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load in the background so /health answers immediately (liveness probes)
    # while /ready returns 503 until the model is usable (readiness probes).
    threading.Thread(target=_load_model, name="model-loader", daemon=True).start()
    yield
    state["model"] = None


app = FastAPI(
    title="RMBG-2.0 Background Removal API",
    version=__version__,
    lifespan=lifespan,
)


class OutputType(StrEnum):
    rgba = "rgba"  # transparent PNG cut-out
    mask = "mask"  # grayscale alpha mask


class PredictRequest(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded image (PNG/JPEG/WebP)")
    output: OutputType = OutputType.rgba


class PredictResponse(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded PNG result")
    width: int
    height: int
    inference_ms: float


def _get_model():
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return state["model"]


def _decode_image(data: bytes) -> Image.Image:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"File larger than {settings.max_upload_mb} MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=415, detail="Could not decode image") from None
    return ImageOps.exif_transpose(img)  # respect phone camera orientation


def _run(image: Image.Image, output: OutputType) -> tuple[bytes, float]:
    model = _get_model()
    t0 = time.perf_counter()
    cutout, mask = model.remove_background(image)
    ms = (time.perf_counter() - t0) * 1000
    buf = io.BytesIO()
    (cutout if output == OutputType.rgba else mask).save(buf, format="PNG")
    return buf.getvalue(), ms


@app.get("/", include_in_schema=False)
def root():
    return {"service": "rmbg-api", "version": __version__, "docs": "/docs"}


@app.get("/health", tags=["ops"])
def health():
    """Liveness: the process is up."""
    return {"status": "ok"}


@app.get("/ready", tags=["ops"])
def ready():
    """Readiness: the model is loaded and can serve requests."""
    if state["model"] is not None:
        return {"status": "ready"}
    if state["error"]:
        raise HTTPException(status_code=503, detail=f"Model failed to load: {state['error']}")
    raise HTTPException(status_code=503, detail="Model loading")


@app.get("/info", tags=["ops"])
def info():
    """Model and runtime details."""
    body = {
        "service_version": __version__,
        "git_sha": settings.git_sha,
        "model_id": settings.model_id,
        "model_revision": settings.model_revision,
        "model_dir": str(settings.model_dir),
        "loaded": state["model"] is not None,
        "error": state["error"],
    }
    if state["model"] is not None:
        body.update(state["model"].info())
    return body


@app.post(
    "/remove-background",
    tags=["inference"],
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
async def remove_background(
    file: UploadFile = File(..., description="Image file"),
    output: OutputType = Query(OutputType.rgba),
):
    """Upload an image, get back a PNG (transparent cut-out or mask)."""
    image = _decode_image(await file.read())
    png, ms = await run_in_threadpool(_run, image, output)
    return Response(
        content=png,
        media_type="image/png",
        headers={"X-Inference-Time-Ms": f"{ms:.1f}"},
    )


@app.post("/predict", tags=["inference"], response_model=PredictResponse)
async def predict(req: PredictRequest):
    """JSON version for programmatic clients: base64 image in, base64 PNG out."""
    try:
        raw = base64.b64decode(req.image_base64, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="image_base64 is not valid base64") from None
    image = _decode_image(raw)
    png, ms = await run_in_threadpool(_run, image, req.output)
    return PredictResponse(
        image_base64=base64.b64encode(png).decode(),
        width=image.width,
        height=image.height,
        inference_ms=round(ms, 1),
    )
