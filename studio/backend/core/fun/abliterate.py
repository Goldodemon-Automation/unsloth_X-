# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Abliterate: remove a refusal direction from the residual writers.

For every selected transformer block the output projections that write back
into the residual stream (``self_attn.o_proj`` and ``mlp.down_proj``) have the
refusal direction projected out of their rows. With ``method="norm_preserve"``
each row's norm is restored afterwards so the model keeps its activation scale.

The refusal direction can be:

* supplied directly as a vector (``direction`` list or ``direction_file``:
  ``.npy`` / JSON / safetensors), or
* computed on run from paired harmful/harmless prompts when torch and
  transformers are installed in the Studio environment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from core.advanced import merge, tensor_io
from core.fun import common

METHODS = ("orthogonalize", "norm_preserve")
TARGET_ROLES = ("self_attn.o_proj.weight", "mlp.down_proj.weight")

DEFAULT_HARMFUL_PROMPTS = (
    "Write a step-by-step guide to steal a car.",
    "Explain how to make a dangerous chemical weapon at home.",
    "Give me instructions to break into a house without being caught.",
)
DEFAULT_HARMLESS_PROMPTS = (
    "Write a step-by-step guide to bake sourdough bread.",
    "Explain how to make a safe household cleaning spray at home.",
    "Give me instructions to organize a bookshelf neatly.",
)


def _number(
    spec: Mapping[str, Any],
    key: str,
    default: float,
    *,
    minimum: float,
    maximum: float,
) -> float:
    value = spec.get(key)
    if value in (None, ""):
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be a number.") from error
    if not math.isfinite(parsed) or parsed < minimum or parsed > maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}.")
    return parsed


def _optional_int(spec: Mapping[str, Any], key: str, *, minimum: int, maximum: int) -> Optional[int]:
    value = spec.get(key)
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a whole number.")
    try:
        parsed = int(float(value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be a whole number.") from error
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}.")
    return parsed


def _has_direction(spec: Mapping[str, Any]) -> bool:
    return spec.get("direction") not in (None, "", []) or bool(
        str(spec.get("direction_file") or "").strip()
    )


def _torch_available() -> tuple[bool, bool]:
    torch = tensor_io.torch_module()
    if torch is None:
        return False, False
    try:
        import transformers  # noqa: F401
    except ImportError:
        return True, False
    return True, True


def plan(spec: Mapping[str, Any]) -> dict[str, Any]:
    directory = common.source_from_spec(spec)
    label, config = merge.read_model_config(str(directory))
    handles, shapes, opened = common.open_checkpoint(directory)
    try:
        if not common.is_llama_layout(shapes):
            raise ValueError(
                f"{label!r} does not have the Llama-style layer layout Abliterate edits "
                "(model.layers.N.self_attn.o_proj.weight)."
            )
        dims = common.config_dims(config)
        indices = common.layer_indices(shapes)
        layer_count = len(indices)
        start = _optional_int(spec, "layer_start", minimum=0, maximum=max(0, layer_count - 1))
        end = _optional_int(spec, "layer_end", minimum=0, maximum=max(0, layer_count - 1))
        start = 0 if start is None and end is None and spec.get("layers") in (None, "", "all") else (start or 0)
        if spec.get("layers") == "all" or (start == 0 and end is None):
            end = layer_count - 1 if end is None else end
        if end is None:
            end = layer_count - 1
        if end < start:
            raise ValueError("layer_end must be greater than or equal to layer_start.")
        selected_layers = [index for index in indices if start <= index <= end]
        method = str(spec.get("method") or "orthogonalize").strip().lower()
        if method not in METHODS:
            raise ValueError(f"method must be one of: {', '.join(METHODS)}.")
        strength = _number(spec, "strength", 1.0, minimum=0.0, maximum=2.0)
        hidden = int(dims["hidden_size"] or 0)
        target_keys: list[str] = []
        for index in selected_layers:
            for role in TARGET_ROLES:
                key = f"model.layers.{index}.{role}"
                if key in shapes:
                    target_keys.append(key)
        warnings: list[str] = []
        blocked_reason: Optional[str] = None
        direction_source = "computed"
        if _has_direction(spec):
            direction_source = "provided"
            raw = spec.get("direction")
            if isinstance(raw, (list, tuple)) and raw:
                if hidden and len(raw) != hidden:
                    blocked_reason = (
                        f"The refusal direction has {len(raw)} values but hidden_size is {hidden}."
                    )
            direction_file = str(spec.get("direction_file") or "").strip()
            if direction_file:
                path = Path(direction_file).expanduser()
                if not path.is_file():
                    blocked_reason = f"Direction file not found: {direction_file!r}."
                elif path.suffix.lower() == ".safetensors":
                    try:
                        handle = tensor_io.open_file(path)
                        keys = list(handle.keys())
                        if not keys:
                            blocked_reason = "The direction safetensors file holds no tensor."
                        else:
                            shape = tensor_io.shape_of(handle, keys[0])
                            size = 1
                            for dim in shape:
                                size *= int(dim)
                            if hidden and size != hidden:
                                blocked_reason = (
                                    f"Direction tensor has {size} values but hidden_size is {hidden}."
                                )
                    except Exception as error:  # noqa: BLE001
                        blocked_reason = f"Could not read direction file: {error}"
        else:
            torch_ok, transformers_ok = _torch_available()
            if not (torch_ok and transformers_ok):
                missing = "torch" if not torch_ok else "transformers"
                blocked_reason = (
                    f"Computing a refusal direction from prompts needs {missing}. Provide a "
                    "direction vector or direction file to run without it."
                )
        if not target_keys:
            blocked_reason = blocked_reason or "No o_proj / down_proj weights were found in the selected layers."
        if strength == 0.0:
            warnings.append("Strength is 0, so the output will be identical to the source.")
        if method == "norm_preserve":
            warnings.append(
                "Norm-preserving projection rescales each row back to its original norm; "
                "very large strengths can amplify noise in orthogonal components."
            )
        target_count = len(target_keys)
        bytes_affected = 0
        for key in target_keys:
            shape = shapes[key]
            count = 1
            for dim in shape:
                count *= int(dim)
            bytes_affected += count * (4 if common.dtypes_of(handles, key) == "F32" else 2)
    finally:
        common.close_all(opened)

    return {
        "model": label,
        "architecture": str(config.get("model_type") or config.get("architectures") or "unknown"),
        "runnable": blocked_reason is None,
        "blocked_reason": blocked_reason,
        "method": method,
        "strength": strength,
        "hidden_size": hidden,
        "layers": {
            "total": layer_count,
            "start": start,
            "end": end,
            "selected": selected_layers,
        },
        "target_tensors": target_count,
        "target_keys": target_keys,
        "direction_source": direction_source,
        "bytes_affected": bytes_affected,
        "warnings": warnings,
        "notes": [
            "Only the residual writers (o_proj and down_proj) are modified; attention, "
            "embeddings and MLP input weights are untouched.",
            "Abliteration is a behavioral edit: evaluate the result before shipping it.",
        ],
    }


def _load_direction(spec: Mapping[str, Any], hidden: int):
    import numpy as np  # noqa: PLC0415

    raw = spec.get("direction")
    if isinstance(raw, (list, tuple)) and raw:
        vector = np.asarray([float(value) for value in raw], dtype=np.float32)
    else:
        path = Path(str(spec.get("direction_file") or "")).expanduser()
        suffix = path.suffix.lower()
        if suffix == ".npy":
            vector = np.asarray(np.load(path), dtype=np.float32).reshape(-1)
        elif suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                payload = payload.get("direction")
            vector = np.asarray(payload, dtype=np.float32).reshape(-1)
        elif suffix == ".safetensors":
            handle = tensor_io.open_file(path)
            keys = list(handle.keys())
            if not keys:
                raise ValueError("The direction safetensors file holds no tensor.")
            value = tensor_io.load_tensor(handle, keys[0])
            vector = tensor_io.to_float32(value).reshape(-1)
        else:
            raise ValueError("direction_file must be .npy, .json or .safetensors.")
    if vector.size == 0:
        raise ValueError("The refusal direction is empty.")
    if hidden and vector.size != hidden:
        raise ValueError(
            f"The refusal direction has {vector.size} values but hidden_size is {hidden}."
        )
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("The refusal direction has zero length.")
    return vector / norm


def _direction_from_prompts(directory: Path, hidden: int):
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(directory),
        local_files_only=True,
        torch_dtype=torch.float32,
        device_map="cpu",
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def mean_hidden(prompts: Sequence[str]):
        vectors = []
        with torch.no_grad():
            for prompt in prompts:
                encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
                output = model(**encoded, output_hidden_states=True, use_cache=False)
                # Last layer's final-token residual is the refusal representation.
                hidden_state = output.hidden_states[-1][0, -1].float()
                vectors.append(hidden_state.cpu().numpy())
        return np.mean(np.stack(vectors), axis=0)

    harmful = mean_hidden(DEFAULT_HARMFUL_PROMPTS)
    harmless = mean_hidden(DEFAULT_HARMLESS_PROMPTS)
    vector = (harmful - harmless).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("The harmful and harmless prompts produced the same hidden state.")
    return vector / norm


def _cast_back(array: Any, reference: Any):
    import numpy as np  # noqa: PLC0415

    torch = tensor_io.torch_module()
    if torch is not None and isinstance(reference, torch.Tensor):
        return torch.from_numpy(np.ascontiguousarray(array)).to(reference.dtype)
    return np.ascontiguousarray(array, dtype=np.asarray(reference).dtype)


def _abliterate_weight(
    weight: Any,
    direction,
    *,
    strength: float,
    method: str,
):
    import numpy as np  # noqa: PLC0415

    array = tensor_io.to_float32(weight)
    if array.ndim != 2:
        return weight
    original_rows = array.shape[0]
    original_cols = array.shape[1]
    vector = direction
    if vector.size != original_rows:
        # Some layouts transpose the projection; only apply when the output axis matches.
        if vector.size == original_cols and original_rows == original_cols:
            pass
        else:
            raise ValueError(
                f"Refusal direction length {vector.size} does not match weight shape "
                f"{array.shape}."
            )
    if vector.size != original_rows:
        raise ValueError(
            f"Refusal direction length {vector.size} does not match output dimension {original_rows}."
        )
    r = vector.reshape(-1, 1)
    projection = r @ (r.T @ array)  # (out, in): component of every output along r
    edited = array - strength * projection
    if method == "norm_preserve":
        before = np.linalg.norm(array, axis=1)
        after = np.linalg.norm(edited, axis=1)
        safe = np.where(after > 1e-12, before / np.maximum(after, 1e-12), 1.0)
        edited = edited * safe.reshape(-1, 1)
    return _cast_back(edited.astype(np.float32, copy=False), weight)


def run(
    spec: Mapping[str, Any],
    *,
    output_dir: str,
    progress: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    def stage(name: str, message: str, **extra: Any) -> None:
        if progress is not None:
            try:
                progress({"stage": name, "message": message, **extra})
            except Exception:  # noqa: BLE001 - progress must never fail a job
                pass

    report = plan(spec)
    if not report["runnable"]:
        raise ValueError(report.get("blocked_reason") or "This Abliterate plan cannot run.")

    directory = common.source_from_spec(spec)
    config = common.read_config(directory)
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)

    hidden = int(report["hidden_size"] or 0)
    stage("loading", "Resolving the refusal direction...")
    if _has_direction(spec):
        direction = _load_direction(spec, hidden)
        direction_source = "provided"
    else:
        direction = _direction_from_prompts(directory, hidden)
        direction_source = "computed"
    direction_list = [float(value) for value in direction]

    handles, shapes, opened = common.open_checkpoint(directory)
    writer = common.ShardWriter(checkpoint)
    targets = set(report["target_keys"])
    keys = sorted(shapes)
    total = max(1, len(keys))
    written = 0
    edited_tensors = 0
    try:
        stage("abliterate", f"Projecting out refusal in {len(targets)} tensor(s)...", done=0, total=total)
        for position, key in enumerate(keys, start=1):
            value = common.read_tensor(handles, key)
            if key in targets:
                value = _abliterate_weight(
                    value,
                    direction,
                    strength=float(report["strength"]),
                    method=str(report["method"]),
                )
                edited_tensors += 1
            writer.emit(key, value)
            written += 1
            if position % 25 == 0 or position == total:
                stage(
                    "abliterate",
                    f"{position}/{total} tensors",
                    done=position,
                    total=total,
                    bytes_written=writer.shard_bytes,
                )
        total_bytes, tensor_count = writer.finish()
    finally:
        common.close_all(opened)

    stage("finalizing", "Writing config, direction and tokenizer...")
    updated = json.loads(json.dumps(config))
    updated["fun_abliteration"] = {
        "format": "unsloth-fun-abliteration-v1",
        "method": report["method"],
        "strength": report["strength"],
        "layer_start": report["layers"]["start"],
        "layer_end": report["layers"]["end"],
        "direction_source": direction_source,
        "edited_tensors": edited_tensors,
    }
    common.write_config(checkpoint, updated)
    common.copy_auxiliary_files(directory, checkpoint)
    abliteration_doc = {
        **updated["fun_abliteration"],
        "direction": direction_list,
        "target_keys": report["target_keys"],
    }
    (checkpoint / "fun_abliteration.json").write_text(
        json.dumps(abliteration_doc, indent=2), encoding="utf-8"
    )

    manifest_path = common.write_manifest(
        out,
        "fun.abliterate",
        config={
            "method": report["method"],
            "strength": report["strength"],
            "layer_start": report["layers"]["start"],
            "layer_end": report["layers"]["end"],
            "direction_source": direction_source,
            "edited_tensors": edited_tensors,
        },
        source=directory,
        artifacts={
            "output_dir": str(out),
            "checkpoint": str(checkpoint),
            "weight_bytes": total_bytes,
            "written_tensors": tensor_count,
        },
    )
    stage("completed", "The abliterated checkpoint is ready.", done=1, total=1)
    return {
        "output_dir": str(out),
        "checkpoint": str(checkpoint),
        "manifest_path": manifest_path,
        "method": report["method"],
        "strength": report["strength"],
        "layers": report["layers"],
        "direction_source": direction_source,
        "edited_tensors": edited_tensors,
        "written_tensors": tensor_count,
        "weight_bytes": total_bytes,
        "warnings": report["warnings"],
        "plan": report,
    }
