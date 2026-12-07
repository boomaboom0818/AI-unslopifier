"""Serve the local browser UI and keep one paraphraser resident on the configured device."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import secrets
import socket
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Callable, Literal, Protocol

import torch
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StrictInt, field_validator

from .config import ParaphraserConfig
from .evasion import DetectorEvasionParaphraser, EvasionConfig, EvasionResult
from .paraphraser import LowStakesParaphraser, ParaphraseResult
from .syntax import NeuralSyntaxRewriter
from .scorers import resolve_device

INDEX = Path(__file__).with_name("web") / "index.html"
logger = logging.getLogger(__name__)


class ParaphraseRequest(BaseModel):
    text: str = Field(min_length=1)
    mode: Literal["synthid", "detector_evasion"] = "synthid"
    effort: Literal["fast", "balanced", "thorough"] | None = None
    seed: StrictInt | None = None
    custom_locked_terms: list[str] | None = None
    max_edit_fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    sampling_strategy: Literal["uniform", "weighted"] | None = None

    @field_validator("text")
    @classmethod
    def validate_text(cls, text: str) -> str:
        if not text.strip():
            raise ValueError("Text must contain a non-whitespace character")
        return text


class Paraphraser(Protocol):
    config: ParaphraserConfig

    def paraphrase(self, text: str, seed: int | None = None) -> ParaphraseResult: ...


class EvasionParaphraser(Protocol):
    config: EvasionConfig

    def paraphrase(self, text: str, seed: int | None = None) -> EvasionResult: ...


@dataclass
class ModelState:
    status: Literal["loading", "ready", "error"] = "loading"
    error: str | None = None
    device: torch.device | None = None
    gpu_name: str | None = None
    paraphraser: Paraphraser | None = None
    evasion_paraphraser: EvasionParaphraser | None = None
    pending: int = 0


def _device_info(preference: str) -> tuple[torch.device, str | None]:
    device = resolve_device(preference)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else None
    return device, gpu_name


def _run_paraphrase(
    state: ModelState,
    evasion_factory: Callable[[EvasionConfig], EvasionParaphraser],
    body: ParaphraseRequest,
    device: torch.device,
    include_all_decisions: bool,
) -> JSONResponse:
    seed = body.seed if body.seed is not None else secrets.randbits(32)

    if body.mode == "detector_evasion":
        if state.evasion_paraphraser is None:
            e_cfg = EvasionConfig(device=str(device))
            if evasion_factory is DetectorEvasionParaphraser and state.paraphraser is not None:
                shared = {
                    "nlp": getattr(state.paraphraser, "nlp", None),
                    "mlm": getattr(state.paraphraser, "mlm", None),
                    "embedder": getattr(state.paraphraser, "embedder", None),
                    "nli": getattr(state.paraphraser, "nli", None),
                    "causal": getattr(state.paraphraser, "causal", None),
                }
                state.evasion_paraphraser = DetectorEvasionParaphraser(e_cfg, shared_components=shared)
            else:
                state.evasion_paraphraser = evasion_factory(e_cfg)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        ep = state.evasion_paraphraser
        config = ep.config
        overrides: dict = {}
        if body.effort is not None:
            overrides["effort"] = body.effort
        if body.custom_locked_terms is not None:
            overrides["custom_locked_terms"] = {term.strip() for term in body.custom_locked_terms if term.strip()}
        previous = {name: getattr(config, name) for name in overrides}
        start = perf_counter()
        try:
            for name, value in overrides.items():
                setattr(config, name, value)
            result = ep.paraphrase(body.text, seed=seed)
        finally:
            for name, value in previous.items():
                setattr(config, name, value)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        elapsed = perf_counter() - start
        payload = result.to_dict()
        payload.pop("elapsed_seconds", None)
        return JSONResponse({
            "original": payload.pop("original_text"),
            "paraphrased": payload.pop("paraphrased_text"),
            "seed": seed,
            "elapsed_seconds": elapsed,
            **payload,
        })

    paraphraser = state.paraphraser
    assert paraphraser is not None
    config = paraphraser.config
    if (
        isinstance(paraphraser, LowStakesParaphraser)
        and paraphraser.neural_syntax is None
        and config.enable_syntax_variation
        and config.neural_syntax_model
    ):
        paraphraser.neural_syntax = NeuralSyntaxRewriter(
            config.neural_syntax_model, device=str(paraphraser.causal.device),
        )
    overrides = body.model_dump(
        include={"custom_locked_terms", "max_edit_fraction", "sampling_strategy"},
        exclude_none=True,
    )
    if body.custom_locked_terms is not None:
        overrides["custom_locked_terms"] = {term.strip() for term in body.custom_locked_terms if term.strip()}

    previous = {name: getattr(config, name) for name in overrides}
    start = perf_counter()
    try:
        for name, value in overrides.items():
            setattr(config, name, value)
        result = paraphraser.paraphrase(body.text, seed=seed)
    finally:
        for name, value in previous.items():
            setattr(config, name, value)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    elapsed = perf_counter() - start
    if not include_all_decisions:
        result = replace(result, decisions=[decision for decision in result.decisions if decision.status == "EDITED"])
    payload = result.to_dict()
    return JSONResponse({
        "original": payload.pop("original_text"),
        "paraphrased": payload.pop("paraphrased_text"),
        "mode": "synthid",
        "seed": seed,
        "elapsed_seconds": elapsed,
        **payload,
    })


def create_app(
    *,
    device: str | None = None,
    paraphraser_factory: Callable[[ParaphraserConfig], Paraphraser] = LowStakesParaphraser,
    evasion_factory: Callable[[EvasionConfig], EvasionParaphraser] = DetectorEvasionParaphraser,
) -> FastAPI:
    config = ParaphraserConfig(device=device or os.environ.get("LOWSTAKES_DEVICE", "auto"))
    hostname = socket.gethostname()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = ModelState()
        worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="lowstakes-model")
        app.state.model = state
        app.state.worker = worker
        loop = asyncio.get_running_loop()

        def load_paraphraser(resolved_device: torch.device) -> Paraphraser:
            if paraphraser_factory is LowStakesParaphraser and config.neural_syntax_model:
                # Defer loading the 8 heavy `human_first` seq2seq/MT models (~7 GB RAM)
                # until a SynthID-mode request actually arrives; Detector Evasion mode
                # only needs the 5 lightweight shared base models.
                paraphraser = paraphraser_factory(replace(config, neural_syntax_model=None))
                paraphraser.config = config
            else:
                paraphraser = paraphraser_factory(config)
            if resolved_device.type == "cuda":
                torch.cuda.synchronize(resolved_device)
            return paraphraser

        async def load_model() -> None:
            try:
                state.device, state.gpu_name = await loop.run_in_executor(worker, _device_info, config.device)
                state.paraphraser = await loop.run_in_executor(worker, load_paraphraser, state.device)
            except Exception as exc:
                logger.exception("Could not load the paraphraser")
                state.error = f"{type(exc).__name__}: {exc}"
                state.status = "error"
            else:
                state.status = "ready"

        loader = asyncio.create_task(load_model())
        try:
            yield
        finally:
            try:
                await loader
            finally:
                await asyncio.to_thread(worker.shutdown, cancel_futures=True)

    app = FastAPI(title="Lowstakes Paraphraser", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(INDEX, media_type="text/html", headers={"Cache-Control": "no-store"})

    @app.get("/api/health")
    async def health(request: Request) -> dict:
        state: ModelState = request.app.state.model
        return {
            "status": state.status,
            "error": state.error,
            "hostname": hostname,
            "device": str(state.device) if state.device is not None else config.device,
            "gpu_name": state.gpu_name,
            "torch_version": str(torch.__version__),
            "hip_version": torch.version.hip,
            "preset": config.neural_syntax_model,
            "busy": state.pending > 0,
        }

    @app.post("/api/paraphrase")
    async def paraphrase(request: Request, body: ParaphraseRequest, include_all_decisions: bool = False) -> JSONResponse:
        state: ModelState = request.app.state.model
        if state.paraphraser is None or state.device is None:
            raise HTTPException(status_code=503, detail=state.error or "Models are still loading.")

        job = asyncio.get_running_loop().run_in_executor(
            request.app.state.worker,
            _run_paraphrase,
            state,
            evasion_factory,
            body,
            state.device,
            include_all_decisions,
        )
        state.pending += 1

        def finished(future: asyncio.Future) -> None:
            state.pending -= 1
            if not future.cancelled() and (error := future.exception()) is not None:
                logger.error("Paraphrasing failed", exc_info=error)

        job.add_done_callback(finished)
        try:
            # Keep tracking work if the browser disconnects before the worker finishes.
            return await asyncio.shield(job)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Paraphrasing failed: {exc}") from exc

    return app


app = create_app()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=os.environ.get("LOWSTAKES_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=os.environ.get("LOWSTAKES_PORT", "8000"))
    parser.add_argument("--device", default=os.environ.get("LOWSTAKES_DEVICE", "auto"))
    args = parser.parse_args(argv)
    uvicorn.run(create_app(device=args.device), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
