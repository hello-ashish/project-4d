import asyncio
import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from .depth_estimator import DEPTH_MODEL_ID, DEPTH_QUALITY_SIZES, estimator
from .video_processor import process_video

MAX_UPLOAD_BYTES = 250 * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp4", ".webm", ".mov"}

app = FastAPI(title="FOURTH Monocular Depth API")
origins = [
    origin.strip()
    for origin in os.environ.get(
        "FOURTH_FRONTEND_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

jobs: dict[str, dict[str, Any]] = {}
job_tasks: dict[str, asyncio.Task[None]] = {}
jobs_lock = threading.Lock()
processing_lock = threading.Lock()


def _set_job(job_id: str, **values: Any) -> None:
    with jobs_lock:
        jobs[job_id].update(values)


async def _run_job(job_id: str, input_path: Path, work_dir: Path, settings: dict[str, Any]) -> None:
    result_path = work_dir / "point-cloud.bin"

    def update(stage: str, progress: int) -> None:
        _set_job(job_id, stage=stage, progress=progress)

    try:
        with processing_lock:
            await asyncio.to_thread(
                process_video,
                input_path,
                result_path,
                settings,
                update,
            )
        _set_job(job_id, status="completed", stage="rendering_completed_scene", progress=100, result_path=result_path)
    except Exception as error:
        _set_job(job_id, status="failed", stage="failed", error=str(error))
        shutil.rmtree(work_dir, ignore_errors=True)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "online",
        "dependenciesAvailable": estimator.dependencies_available,
        "modelLoaded": estimator.model_loaded,
        "loadedModelId": estimator.loaded_model_id,
        "device": estimator.device_name,
        "modelId": DEPTH_MODEL_ID,
        "qualityOptions": DEPTH_QUALITY_SIZES,
        "depthType": "relative monocular depth",
    }


@app.post("/api/process")
async def create_processing_job(
    video: UploadFile = File(...),
    quality: str = Form("small"),
    point_density: str = Form("medium"),
    depth_intensity: float = Form(1.0),
    near_depth: float = Form(1.5),
    far_depth: float = Form(-1.5),
    invert_depth: bool = Form(False),
) -> dict[str, str]:
    extension = Path(video.filename or "").suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Upload an MP4, WebM, or MOV file.")
    if quality not in DEPTH_QUALITY_SIZES:
        raise HTTPException(status_code=422, detail="Unknown depth model quality.")
    if point_density not in {"low", "medium", "high"}:
        raise HTTPException(status_code=422, detail="Point density must be low, medium, or high.")
    if not 0 <= depth_intensity <= 4:
        raise HTTPException(status_code=422, detail="Depth intensity must be between 0 and 4.")
    if not -10 <= far_depth < near_depth <= 10:
        raise HTTPException(status_code=422, detail="Depth range must satisfy -10 ≤ far < near ≤ 10.")

    work_dir = Path(tempfile.mkdtemp(prefix="fourth-depth-"))
    input_path = work_dir / f"input{extension}"
    total_bytes = 0
    try:
        with input_path.open("wb") as target:
            while chunk := await video.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Video exceeds the 250 MB upload limit.")
                target.write(chunk)
    except Exception:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise
    finally:
        await video.close()

    job_id = uuid.uuid4().hex
    settings = {
        "quality": quality,
        "point_density": point_density,
        "depth_intensity": depth_intensity,
        "near_depth": near_depth,
        "far_depth": far_depth,
        "invert_depth": invert_depth,
    }
    with jobs_lock:
        jobs[job_id] = {
            "id": job_id,
            "status": "processing",
            "stage": "extracting_frames",
            "progress": 0,
            "error": None,
            "work_dir": work_dir,
            "result_path": None,
        }
    job_tasks[job_id] = asyncio.create_task(_run_job(job_id, input_path, work_dir, settings))
    return {"jobId": job_id}


@app.get("/api/process/{job_id}")
def get_processing_job(job_id: str) -> dict[str, Any]:
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Processing job not found.")
        return {
            "jobId": job["id"],
            "status": job["status"],
            "stage": job["stage"],
            "progress": job["progress"],
            "error": job["error"],
        }


@app.get("/api/process/{job_id}/result")
def get_processing_result(job_id: str) -> FileResponse:
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Processing job not found.")
        if job["status"] != "completed" or not job["result_path"]:
            raise HTTPException(status_code=409, detail="Processing result is not ready.")
        result_path: Path = job["result_path"]
        work_dir: Path = job["work_dir"]
        jobs.pop(job_id, None)
        job_tasks.pop(job_id, None)

    return FileResponse(
        result_path,
        media_type="application/octet-stream",
        filename="fourth-point-cloud.bin",
        background=BackgroundTask(shutil.rmtree, work_dir, ignore_errors=True),
    )
