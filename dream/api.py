"""Dream's HTTP API — bound to 127.0.0.1 only, bearer token on every endpoint.

A thin layer over the engine: each endpoint validates the bearer token, calls
one engine method and serialises the result. Submitting returns the job id at
once (202); the image is made later by the engine's processing thread.

The API token and the oMLX key never appear in logs, error messages or
replies — only the job's own fields are serialised.
"""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel

from dream.engine import (
    DreamEngine,
    DreamError,
    JobActiveError,
    JobNotFound,
    JobSavedError,
)
from dream.models import Job
from dream.settings import SettingsError


class SubmitRequest(BaseModel):
    description: str = ""
    prompt: str = ""
    mode: str | None = None
    seed: int | None = None
    width: int | None = None
    height: int | None = None
    negative_prompt: str | None = None


class ChangeRequest(BaseModel):
    instruction: str


class UpscaleRequest(BaseModel):
    factor: int = 2


class ReferenceRequest(BaseModel):
    prompt: str = ""
    reference_paths: list[str] = []
    seed: int | None = None
    width: int | None = None
    height: int | None = None


class Model3dRequest(BaseModel):
    image_path: str = ""
    from_job: str = ""
    description: str = ""
    texture: bool = True
    seed: int | None = None
    polygons: int = 0


class AnswerRequest(BaseModel):
    answers: list[str] = []


def _job_to_dict(job: Job) -> dict:
    """Serialise a job. Never includes the API token or the oMLX key."""
    return {
        "id": job.id,
        "kind": job.kind.value,
        "state": job.state.value,
        "prompt": job.prompt,
        "description": job.description,
        "mode": job.mode,
        "seed": job.seed,
        "width": job.width,
        "height": job.height,
        "saved": job.saved,
        "path": job.path,
        "error": job.error,
        "step": job.step,
        "total_steps": job.total_steps,
        "eta_seconds": job.eta_seconds,
        "source_job_id": job.source_job_id,
        "factor": job.factor,
        "started_at": job.started_at,
        "peak_memory_gb": job.peak_memory_gb,
        "questions": job.questions,
        "answers": job.answers,
        "questions_asked": job.questions_asked,
        "reference_paths": job.reference_paths,
        "input_image_path": job.input_image_path,
        "asset_format": job.asset_format,
        "texture": job.texture,
        "followup_model3d": job.followup_model3d,
        "polygons": job.polygons,
        "full_path": job.full_path,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
    }


def create_app(engine: DreamEngine, settings) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Startup: the engine is started by cmd_serve; nothing to do here.
        yield
        # Shutdown: stop the engine (cancel/force-kill the worker, restore the
        # recorded models) before the process exits. The ASGI lifespan runs on
        # SIGTERM/Ctrl-C regardless of uvicorn re-raising the signal, and it
        # completes before the process exits — code after uvicorn.run() may
        # never run, so this is the safe place to shut the engine down.
        engine.stop()

    # Issue #1 item 10: the docs routes answered without a token although the
    # docs say every endpoint needs one. The swagger UI cannot present a
    # bearer header from a browser, so /docs and /redoc are disabled; the
    # OpenAPI schema is served below, behind the same bearer dependency.
    app = FastAPI(
        title="Dream",
        version="0.1.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    async def require_auth(request: Request) -> None:
        # Refuse everything when no credential is configured, rather than
        # accepting an empty one.
        if not settings.api_token:
            raise HTTPException(status_code=401, detail="API token is not configured")
        incoming = request.headers.get("Authorization", "")
        if not incoming.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="missing bearer token")
        presented = incoming[len("Bearer "):]
        # Encode to bytes so a non-ASCII bearer header cannot raise TypeError
        # (which would surface as a 500 instead of a 401). m12.
        if not hmac.compare_digest(
            presented.encode("utf-8", errors="surrogateescape"),
            settings.api_token.encode("utf-8", errors="surrogateescape"),
        ):
            raise HTTPException(status_code=401, detail="invalid token")

    auth = [Depends(require_auth)]

    @app.get("/openapi.json", dependencies=auth, include_in_schema=False)
    def protected_openapi() -> dict:
        # Issue #1 item 10: the schema stays available, but only to clients
        # that present the bearer token like every other endpoint.
        return app.openapi()

    @app.post("/jobs", status_code=202, dependencies=auth)
    def submit(req: SubmitRequest) -> dict:
        try:
            job = engine.submit(
                prompt=req.prompt,
                description=req.description,
                mode=req.mode,
                seed=req.seed,
                width=req.width,
                height=req.height,
                negative_prompt=req.negative_prompt,
            )
        except (DreamError, SettingsError) as exc:
            # Issue #1 item 10: an unknown mode raised SettingsError, which
            # is not a DreamError and surfaced as a 500. It is bad input.
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job_id": job.id, "state": job.state.value}

    @app.get("/jobs", dependencies=auth)
    def list_jobs(limit: int = 100) -> dict:
        return {"jobs": [_job_to_dict(j) for j in engine.list(limit=limit)]}

    @app.get("/jobs/{job_id}", dependencies=auth)
    def get_job(job_id: str) -> dict:
        job = engine.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return _job_to_dict(job)

    @app.post("/jobs/{job_id}/cancel", dependencies=auth)
    def cancel_job(job_id: str) -> dict:
        cancelled = engine.cancel(job_id)
        if not cancelled:
            raise HTTPException(status_code=409, detail="job is not cancellable")
        return {"job_id": job_id, "cancelled": True}

    @app.post("/jobs/{job_id}/answers", dependencies=auth)
    def answer_job(job_id: str, req: AnswerRequest) -> dict:
        try:
            job = engine.answer(job_id, req.answers)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc
        except DreamError as exc:
            # Not waiting for answers, or became terminal in the meantime: a
            # state conflict, mirroring how cancel answers 409.
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return _job_to_dict(job)

    @app.post("/jobs/{job_id}/save", dependencies=auth)
    def save_job(job_id: str) -> dict:
        try:
            job = engine.save(job_id)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc
        except DreamError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return _job_to_dict(job)

    @app.post("/jobs/{job_id}/change", status_code=202, dependencies=auth)
    def change_job(job_id: str, req: ChangeRequest) -> dict:
        try:
            job = engine.change(job_id, req.instruction)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc
        except DreamError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job_id": job.id, "state": job.state.value}

    @app.post("/jobs/{job_id}/upscale", status_code=202, dependencies=auth)
    def upscale_job(job_id: str, req: UpscaleRequest | None = None) -> dict:
        try:
            job = engine.upscale(job_id, (req or UpscaleRequest()).factor)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc
        except DreamError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job_id": job.id, "state": job.state.value}

    @app.post("/reference", status_code=202, dependencies=auth)
    def submit_reference(req: ReferenceRequest) -> dict:
        try:
            job = engine.reference(
                req.prompt,
                req.reference_paths,
                seed=req.seed,
                width=req.width,
                height=req.height,
            )
        except (DreamError, SettingsError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job_id": job.id, "state": job.state.value}

    @app.post("/model3d", status_code=202, dependencies=auth)
    def submit_model3d(req: Model3dRequest) -> dict:
        try:
            job = engine.model3d(
                image_path=req.image_path,
                from_job=req.from_job,
                description=req.description,
                texture=req.texture,
                seed=req.seed,
                polygons=req.polygons,
            )
        except (DreamError, SettingsError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"job_id": job.id, "state": job.state.value}

    @app.delete("/jobs/{job_id}", dependencies=auth)
    def delete_job(job_id: str) -> dict:
        try:
            engine.delete(job_id)
        except JobNotFound as exc:
            raise HTTPException(status_code=404, detail="job not found") from exc
        except JobSavedError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        except JobActiveError as exc:
            # Issue #1 item 9: the engine is working on this job; deleting it
            # would not stop the worker. Cancel first, then delete.
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"job_id": job_id, "deleted": True}

    @app.get("/health", dependencies=auth)
    def health() -> dict:
        return engine.health()

    return app