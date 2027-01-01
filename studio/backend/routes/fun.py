# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fun Studio API: Moeify, Modify Architecture, Abliterate, Dequantize, Loopify.

Merge and Scaler remain on ``/api/advanced`` and are surfaced in the Fun page
alongside these transforms. Every engine is imported lazily so the router can
be registered on a host without torch or safetensors installed; long runs go
through the same small in-process job registry shape as Advanced.
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from pathlib import Path, PureWindowsPath
from typing import Any, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from auth.authentication import get_current_subject
from utils.account_context import current_account_id

router = APIRouter(dependencies=[Depends(get_current_subject)])

_JOBS: dict[str, dict[str, Any]] = {}
_JOBS_LOCK = threading.Lock()
_MAX_JOBS = 100


class _FunRequest(BaseModel):
    model_config = ConfigDict(extra="allow")


class _FunRunRequest(_FunRequest):
    output_dir: Optional[str] = None


class MoeifyPlanRequest(_FunRequest):
    model: str = Field(..., min_length=1)
    experts_amount: Optional[int] = Field(None, ge=2, le=64)
    experts: Optional[int] = Field(None, ge=2, le=64)
    experts_per_block: Optional[int] = Field(None, ge=2, le=64)
    top_k: Optional[int] = Field(None, ge=1, le=64)
    activation_budget_pct: Optional[float] = Field(None, gt=0, le=100)
    gating_temperature: Optional[float] = Field(None, gt=0, le=10)
    load_balancing_bias: Optional[float] = Field(None, ge=-10, le=10)
    top_k_routing: Optional[Literal["top_k", "soft_top_k", "expert_choice"]] = None
    hf_token: Optional[str] = None


class MoeifyRunRequest(MoeifyPlanRequest, _FunRunRequest):
    pass


class ArchitecturePlanRequest(_FunRequest):
    model: str = Field(..., min_length=1)
    add_reasoning_modes: Optional[list[Any]] = None
    change_reasoning_modes: Optional[list[Any]] = None
    reasoning_modes: Optional[list[Any]] = None
    default_reasoning_mode: Optional[str] = None
    max_context_window: Optional[int] = Field(None, ge=1024, le=16_000_000)
    rope_method: Optional[Literal["linear", "yarn", "dynamic", "longrope"]] = None
    architecture_graph: Optional[dict[str, Any]] = None
    graph: Optional[dict[str, Any]] = None


class ArchitectureRunRequest(ArchitecturePlanRequest, _FunRunRequest):
    pass


class AbliteratePlanRequest(_FunRequest):
    model: str = Field(..., min_length=1)
    method: Optional[Literal["orthogonalize", "norm_preserve"]] = None
    strength: Optional[float] = Field(None, ge=0, le=2)
    layer_start: Optional[int] = Field(None, ge=0)
    layer_end: Optional[int] = Field(None, ge=0)
    layers: Optional[Any] = Field(None, description="'all' or [start, end]")
    direction: Optional[list[float]] = None
    direction_file: Optional[str] = None


class AbliterateRunRequest(AbliteratePlanRequest, _FunRunRequest):
    pass


class DequantizePlanRequest(_FunRequest):
    model: str = Field(..., min_length=1)
    target_dtype: Optional[Literal["bf16", "fp16", "fp32", "bfloat16", "float16", "float32"]] = "bf16"


class DequantizeRunRequest(DequantizePlanRequest, _FunRunRequest):
    pass


class LoopifyPlanRequest(_FunRequest):
    model: str = Field(..., min_length=1)
    loops: Optional[int] = Field(None, ge=1, le=16)
    loop_amount: Optional[int] = Field(None, ge=1, le=16)
    prelude_layers: Optional[int] = Field(None, ge=0)
    coda_layers: Optional[int] = Field(None, ge=0)
    core_layers: Optional[int] = Field(None, ge=1)
    shared_core: Optional[bool] = None
    mode: Optional[Literal["shared_core", "block_stack"]] = None
    exit_gate: Optional[bool] = None
    cross_token_state_carry: Optional[bool] = None
    state_carry: Optional[bool] = None


class LoopifyRunRequest(LoopifyPlanRequest, _FunRunRequest):
    pass


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

def _slug(text: str) -> str:
    raw = str(text or "model").rstrip("/\\").split("/")[-1].split("\\")[-1]
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-._")
    return (cleaned or "model")[:80]


def _output_dir(value: Optional[str], *, kind: str, default_name: str) -> Path:
    raw = (value or "").strip()
    if not raw:
        from utils.paths import outputs_root  # noqa: PLC0415

        root = outputs_root()
        candidate = root / default_name
        index = 2
        while candidate.exists():
            candidate = root / f"{default_name}-{index}"
            index += 1
        return candidate
    expanded = Path(raw).expanduser()
    if expanded.is_absolute() or PureWindowsPath(raw).is_absolute():
        return expanded
    from utils.paths import resolve_output_dir  # noqa: PLC0415

    try:
        return resolve_output_dir(raw)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


def _owned(record: dict[str, Any]) -> bool:
    from utils.account_context import OWNER_ACCOUNT_ID  # noqa: PLC0415

    return (record.get("account_id") or OWNER_ACCOUNT_ID) == current_account_id()


def _start_job(kind: str, work, *, output_dir: Optional[str] = None) -> dict[str, Any]:
    job_id = uuid.uuid4().hex
    record: dict[str, Any] = {
        "job_id": job_id,
        "kind": kind,
        "account_id": current_account_id(),
        "status": "running",
        "created_at": time.time(),
        "finished_at": None,
        "output_dir": output_dir,
        "progress": None,
        "run_manifest": None,
        "result": None,
        "error": None,
    }
    with _JOBS_LOCK:
        _JOBS[job_id] = record
        if len(_JOBS) > _MAX_JOBS:
            finished = sorted(
                (job for job in _JOBS.values() if job["status"] != "running"),
                key=lambda job: job["created_at"],
            )
            for stale in finished[: len(_JOBS) - _MAX_JOBS]:
                _JOBS.pop(stale["job_id"], None)

    def _report_progress(payload: dict[str, Any]) -> None:
        record["progress"] = {**payload, "updated_at": time.time()}

    def _runner() -> None:
        try:
            result = work(_report_progress)
            record["result"] = result
            record["status"] = "completed"
            if isinstance(result, dict):
                record["run_manifest"] = result.get("run_manifest")
        except Exception as error:  # noqa: BLE001 - surfaced through the job record
            record["error"] = str(error)
            record["status"] = "failed"
            record["progress"] = {
                "stage": "failed",
                "message": str(error),
                "updated_at": time.time(),
            }
        finally:
            record["finished_at"] = time.time()

    threading.Thread(target=_runner, name=f"fun-{kind}", daemon=True).start()
    return record


def _job(job_id: str) -> dict[str, Any]:
    with _JOBS_LOCK:
        record = _JOBS.get(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Unknown fun job.")
    if not _owned(record):
        raise HTTPException(status_code=404, detail="Unknown fun job.")
    return record


def _payload(request: BaseModel, *, drop: tuple[str, ...] = ()) -> dict[str, Any]:
    data = request.model_dump(exclude_none=True)
    for key in drop:
        data.pop(key, None)
    extra = getattr(request, "model_extra", None) or {}
    for key, value in extra.items():
        if value is not None and key not in data:
            data[key] = value
    return data


def _translate(error: Exception) -> HTTPException:
    if isinstance(error, HTTPException):
        return error
    if isinstance(error, (ValueError, OSError)):
        return HTTPException(status_code=400, detail=str(error))
    return HTTPException(status_code=500, detail=str(error))


def _plan_response(engine, request: BaseModel) -> dict[str, Any]:
    try:
        spec = _payload(request)
        return engine.plan(spec)
    except Exception as error:  # noqa: BLE001
        raise _translate(error) from error


def _run_response(
    engine,
    request: BaseModel,
    *,
    kind: str,
    default_name: str,
) -> dict[str, Any]:
    spec = _payload(request, drop=("output_dir",))
    try:
        plan = engine.plan(spec)
    except Exception as error:  # noqa: BLE001
        raise _translate(error) from error
    if not plan.get("runnable"):
        raise HTTPException(
            status_code=400,
            detail=plan.get("blocked_reason") or "This Fun plan cannot run.",
        )
    output = _output_dir(
        getattr(request, "output_dir", None),
        kind=kind,
        default_name=f"{_slug(spec.get('model', 'model'))}-{default_name}",
    )

    def work(progress) -> dict[str, Any]:
        return engine.run(spec, output_dir=str(output), progress=progress)

    return _start_job(kind, work, output_dir=str(output))


@router.get("/capabilities")
def capabilities() -> dict[str, Any]:
    """Which Fun tools are available on this host."""
    from core.advanced import tensor_io  # noqa: PLC0415

    torch_ok = tensor_io.torch_module() is not None
    try:
        import safetensors  # noqa: F401

        safetensors_ok = True
    except ImportError:
        safetensors_ok = False
    try:
        import transformers  # noqa: F401

        transformers_ok = True
    except ImportError:
        transformers_ok = False
    return {
        "features": [
            {"id": "scaler", "label": "Scaler", "available": True},
            {"id": "merge", "label": "Merge", "available": safetensors_ok},
            {"id": "moeify", "label": "Moeify", "available": safetensors_ok},
            {"id": "architecture", "label": "Modify Architecture", "available": safetensors_ok},
            {
                "id": "abliterate",
                "label": "Abliterate",
                "available": safetensors_ok,
                "prompt_direction_available": torch_ok and transformers_ok,
            },
            {"id": "dequantize", "label": "Dequantize", "available": safetensors_ok},
            {"id": "loopify", "label": "Loopify", "available": safetensors_ok},
        ],
        "torch_available": torch_ok,
        "safetensors_available": safetensors_ok,
        "transformers_available": transformers_ok,
        "loop_amount_options": [1, 2, 3, 4],
    }


# ---------------------------------------------------------------------------
# Moeify
# ---------------------------------------------------------------------------

@router.post("/moeify/plan")
def moeify_plan(request: MoeifyPlanRequest) -> dict[str, Any]:
    from core.fun import moeify

    return _plan_response(moeify, request)


@router.post("/moeify/run")
def moeify_run(request: MoeifyRunRequest) -> dict[str, Any]:
    from core.fun import moeify

    return _run_response(moeify, request, kind="moeify", default_name="moeified")


# ---------------------------------------------------------------------------
# Modify Architecture
# ---------------------------------------------------------------------------

@router.post("/architecture/plan")
def architecture_plan(request: ArchitecturePlanRequest) -> dict[str, Any]:
    from core.fun import architecture

    return _plan_response(architecture, request)


@router.post("/architecture/run")
def architecture_run(request: ArchitectureRunRequest) -> dict[str, Any]:
    from core.fun import architecture

    return _run_response(architecture, request, kind="architecture", default_name="arch")


# ---------------------------------------------------------------------------
# Abliterate
# ---------------------------------------------------------------------------

@router.post("/abliterate/plan")
def abliterate_plan(request: AbliteratePlanRequest) -> dict[str, Any]:
    from core.fun import abliterate

    return _plan_response(abliterate, request)


@router.post("/abliterate/run")
def abliterate_run(request: AbliterateRunRequest) -> dict[str, Any]:
    from core.fun import abliterate

    return _run_response(abliterate, request, kind="abliterate", default_name="abliterated")


# ---------------------------------------------------------------------------
# Dequantize
# ---------------------------------------------------------------------------

@router.post("/dequantize/plan")
def dequantize_plan(request: DequantizePlanRequest) -> dict[str, Any]:
    from core.fun import dequantize

    return _plan_response(dequantize, request)


@router.post("/dequantize/run")
def dequantize_run(request: DequantizeRunRequest) -> dict[str, Any]:
    from core.fun import dequantize

    return _run_response(dequantize, request, kind="dequantize", default_name="dequantized")


# ---------------------------------------------------------------------------
# Loopify
# ---------------------------------------------------------------------------

@router.post("/loopify/plan")
def loopify_plan(request: LoopifyPlanRequest) -> dict[str, Any]:
    from core.fun import loopify

    return _plan_response(loopify, request)


@router.post("/loopify/run")
def loopify_run(request: LoopifyRunRequest) -> dict[str, Any]:
    from core.fun import loopify

    return _run_response(loopify, request, kind="loopify", default_name="looped")


@router.get("/loopify/support")
def loopify_support(model: str) -> dict[str, Any]:
    from core.fun import loopify

    return loopify.loop_support(model)


@router.get("/loop-support")
def loop_support(model: str) -> dict[str, Any]:
    from core.fun import loopify

    return loopify.loop_support(model)


# ---------------------------------------------------------------------------
# Job status
# ---------------------------------------------------------------------------

@router.get("/jobs/{job_id}")
def job_status(job_id: str) -> dict[str, Any]:
    record = _job(job_id)
    return {
        key: record[key]
        for key in (
            "job_id",
            "kind",
            "status",
            "created_at",
            "finished_at",
            "output_dir",
            "progress",
            "run_manifest",
            "result",
            "error",
        )
    }


@router.get("/jobs")
def list_jobs() -> dict[str, Any]:
    with _JOBS_LOCK:
        records = sorted(
            (job for job in _JOBS.values() if _owned(job)),
            key=lambda job: job["created_at"],
            reverse=True,
        )
    return {
        "jobs": [
            {
                key: record[key]
                for key in ("job_id", "kind", "status", "created_at", "finished_at", "error")
            }
            for record in records[:50]
        ]
    }
