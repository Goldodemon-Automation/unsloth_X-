# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Dequantize: turn quantized checkpoint weights back into dense floats.

Supported formats:

* FP8 safetensors (``F8_E4M3`` / ``F8_E5M2`` weights with a scalar, per-channel,
  blockwise or full-shape ``weight_scale*`` tensor)
* INT8 safetensors (``weight`` stored as int8 with ``weight_scale`` or
  ``absmax`` block scales, the compressed-tensors / bitsandbytes int8 layout)
* already-dense checkpoints (copied through, optionally cast)

4-bit packed formats (bitsandbytes NF4/FP4, GPTQ, AWQ, GGUF) are detected and
refused with a concrete reason instead of writing a corrupt checkpoint.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from core.advanced import merge, tensor_io
from core.fun import common

TARGET_DTYPES = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp16": "fp16",
    "float16": "fp16",
    "f16": "fp16",
    "fp32": "fp32",
    "float32": "fp32",
    "f32": "fp32",
}

_QUANT_MARKERS = (
    ".weight_scale_inv",
    ".weight_scale",
    ".scale_weight",
    ".input_scale",
    ".absmax",
    ".quant_state",
    ".quant_map",
    ".qweight",
    ".qzeros",
    ".scales",
    ".g_idx",
    ".weight_packed",
)


def _target_dtype(raw: Any) -> str:
    value = str(raw or "bf16").strip().lower()
    target = TARGET_DTYPES.get(value)
    if target is None:
        raise ValueError("target_dtype must be one of: bf16, fp16, fp32.")
    return target


def _is_marker(key: str) -> bool:
    return any(marker in key for marker in _QUANT_MARKERS)


def _marker_base(key: str) -> str:
    for marker in sorted(_QUANT_MARKERS, key=len, reverse=True):
        if key.endswith(marker):
            base = key[: -len(marker)]
            if marker in (".weight_scale_inv", ".weight_scale", ".scale_weight"):
                return base if base.endswith(".weight") else base + ".weight"
            if marker == ".absmax":
                return base if base.endswith(".weight") else base + ".weight"
            if marker == ".scales":
                return base + ".weight" if not base.endswith(".weight") else base
            return base
    return key


def _detect_format(
    config: Mapping[str, Any],
    handles: Mapping[str, Any],
    shapes: Mapping[str, tuple[int, ...]],
    directory: Path,
) -> tuple[str, list[str], list[str]]:
    keys = list(shapes)
    marker_keys = [key for key in keys if _is_marker(key)]
    weight_keys = [key for key in keys if key.endswith(".weight") or key.endswith(".qweight")]
    dtypes = {key: common.dtypes_of(handles, key) for key in weight_keys}
    quant_config = config.get("quantization_config")
    quant_method = ""
    if isinstance(quant_config, Mapping):
        quant_method = str(
            quant_config.get("quant_method")
            or quant_config.get("quant_type")
            or quant_config.get("load_in_4bit")
            or ""
        ).lower()
        if quant_config.get("load_in_4bit") is True:
            quant_method = "bitsandbytes-4bit"

    bases = sorted({_marker_base(key) for key in marker_keys})
    has_absmax = any(key.endswith(".absmax") for key in marker_keys)
    has_qweight = any(key.endswith(".qweight") for key in keys)
    has_fp8_dtype = any(name in ("F8_E4M3", "F8_E5M2") for name in dtypes.values())
    has_fp8_scale = any(
        key.endswith(".weight_scale_inv") or key.endswith(".weight_scale")
        for key in marker_keys
    )
    has_int8_weight = any(name == "I8" for name in dtypes.values())

    if not weight_keys and not marker_keys:
        # A GGUF folder has no safetensors headers at all.
        if any(directory.glob("*.gguf")):
            return "gguf", [], []
        return "dense", [], []
    if has_qweight or any(key.endswith(".qzeros") for key in keys):
        if quant_method in ("gptq", "awq"):
            return quant_method, markers_bases(keys), keys
        return "packed-int4", markers_bases(keys), keys
    if quant_method in ("gptq", "awq") or any(key.endswith(".qzeros") for key in keys):
        return quant_method or "gptq", markers_bases(keys), keys
    if "bitsandbytes" in quant_method and ("4bit" in quant_method or "nf4" in quant_method or "fp4" in quant_method):
        return "bnb_4bit", markers_bases(keys), keys
    if any(".quant_state" in key for key in keys):
        return "bnb_4bit", markers_bases(keys), keys
    if has_fp8_dtype or "fp8" in quant_method:
        return "fp8", markers_bases(keys), keys
    if has_int8_weight and has_absmax:
        return "bnb_int8", markers_bases(keys), keys
    if has_int8_weight and has_fp8_scale:
        return "int8", markers_bases(keys), keys
    if any(name in ("I8", "I4", "U8") for name in dtypes.values()):
        return "int8", markers_bases(keys), keys
    return "dense", markers_bases(keys), keys


def markers_bases(keys: list[str]) -> list[str]:
    return sorted({_marker_base(key) for key in keys if _is_marker(key)})


def _numel(shape: tuple[int, ...]) -> int:
    count = 1
    for dim in shape:
        count *= int(dim)
    return count


def _target_itemsize(dtype: str) -> int:
    return 4 if dtype == "fp32" else 2


def _plan_run_checks(
    fmt: str,
    handles: Mapping[str, Any],
    shapes: Mapping[str, tuple[int, ...]],
) -> Optional[str]:
    if fmt in ("dense", "fp8", "int8", "bnb_int8"):
        if fmt in ("fp8", "int8", "bnb_int8"):
            keys = list(shapes)
            if not markers_bases(keys) and fmt != "fp8":
                return "No quantization scales were found beside the int8 weights."
            if fmt == "fp8":
                has_fp8_scale = any(
                    key.endswith(".weight_scale_inv") or key.endswith(".weight_scale")
                    for key in keys
                )
                has_fp8_dtype = any(
                    common.dtypes_of(handles, key) in ("F8_E4M3", "F8_E5M2")
                    for key in keys
                    if key.endswith(".weight")
                )
                if not has_fp8_scale and not has_fp8_dtype:
                    return "No FP8 weights or scales were found."
            if fmt == "bnb_int8" and not any(
                key.endswith(".absmax") or key.endswith(".weight_scale") for key in keys
            ):
                return "No absmax / weight_scale tensor was found for the int8 weights."
        return None
    if fmt == "gguf":
        return (
            "GGUF dequantization needs an unpacked safetensors checkpoint; export the GGUF "
            "to safetensors first, then dequantize it here."
        )
    if fmt == "bnb_4bit":
        return (
            "4-bit bitsandbytes (NF4/FP4) checkpoints need bitsandbytes' quant_state to "
            "dequantize and are not unpacked here. Convert with the bitsandbytes loader first."
        )
    if fmt in ("gptq", "awq", "packed-int4"):
        return (
            f"{fmt} packed 4-bit checkpoints are not dequantized here because their "
            "group layout varies by kernel; reload with the matching quantizer and save bf16."
        )
    return f"Unsupported quantization format {fmt!r}."


def plan(spec: Mapping[str, Any]) -> dict[str, Any]:
    directory = common.source_from_spec(spec)
    label, config = merge.read_model_config(str(directory))
    target = _target_dtype(spec.get("target_dtype", "bf16"))
    handles, shapes, opened = common.open_checkpoint(directory)
    try:
        fmt, _bases, _keys = _detect_format(config, handles, shapes, directory)
        blocked_reason = _plan_run_checks(fmt, handles, shapes)
        if directory.is_dir() and not shapes:
            blocked_reason = (
                "No safetensors weights found. GGUF dequantization needs a safetensors "
                "checkpoint first."
            )
        bases = markers_bases(list(shapes))
        base_set = set(bases)
        output_bytes = 0
        quant_tensors = 0
        for key, shape in shapes.items():
            if _is_marker(key):
                continue
            if key in base_set:
                quant_tensors += 1
            output_bytes += _numel(shape) * _target_itemsize(target)
        marker_count = sum(1 for key in shapes if _is_marker(key))
        warnings: list[str] = []
        if fmt == "dense":
            warnings.append("This checkpoint is already dense; running copies it.")
        if target == "bf16" and tensor_io.torch_module() is None:
            warnings.append(
                "torch is unavailable, so the transform writes float16 instead of bf16 "
                "(safetensors' numpy backend cannot store bfloat16)."
            )
        torch = tensor_io.torch_module()
        if fmt == "fp8":
            has_fp8_dtype = any(
                common.dtypes_of(handles, key) in ("F8_E4M3", "F8_E5M2")
                for key in shapes
                if key.endswith(".weight")
            )
            if has_fp8_dtype and torch is None:
                try:
                    import ml_dtypes  # noqa: F401
                except ImportError:
                    blocked_reason = blocked_reason or (
                        "Decoding FP8 weights requires torch or ml_dtypes in this environment."
                    )
    finally:
        common.close_all(opened)

    return {
        "model": label,
        "architecture": str(config.get("model_type") or config.get("architectures") or "unknown"),
        "runnable": blocked_reason is None,
        "blocked_reason": blocked_reason,
        "target_dtype": target,
        "format": fmt,
        "quantized_tensors": quant_tensors,
        "scale_tensors": marker_count,
        "base_tensors": len(shapes) - marker_count,
        "output_bytes": output_bytes,
        "output_bytes_label": common.format_bytes(output_bytes),
        "warnings": warnings,
        "notes": [
            "Quantization scales and zero-point sidecars are removed from the output.",
            "config.json drops quantization_config and records the dense target dtype.",
        ],
    }


def _scale_to_shape(scale: Any, shape: tuple[int, ...]) -> Any:
    import numpy as np  # noqa: PLC0415

    array = np.asarray(scale, dtype=np.float32)
    if array.ndim == 0 or array.size == 1:
        return array.reshape(())
    if array.shape == shape:
        return array
    squeezed = array
    while squeezed.ndim > 1 and squeezed.shape[-1] == 1:
        squeezed = squeezed[..., 0]
    if squeezed.ndim == 1:
        if squeezed.shape[0] == shape[0]:
            return squeezed.reshape((shape[0],) + (1,) * (len(shape) - 1))
        if squeezed.shape[0] == shape[-1]:
            return squeezed.reshape((1,) * (len(shape) - 1) + (shape[-1],))
    if array.ndim == 2 and len(shape) == 2:
        rows, cols = shape
        if rows % array.shape[0] == 0 and cols % array.shape[1] == 0:
            return np.repeat(
                np.repeat(array, rows // array.shape[0], axis=0),
                cols // array.shape[1],
                axis=1,
            )
        if rows % array.shape[1] == 0 and cols % array.shape[0] == 0:
            transposed = array.T
            return np.repeat(
                np.repeat(transposed, rows // transposed.shape[0], axis=0),
                cols // transposed.shape[1],
                axis=1,
            )
    raise ValueError(
        f"Scale shape {array.shape} cannot be broadcast to weight shape {shape}."
    )


def _decode_weight(value: Any, dtype_name: str, *, fp8: bool):
    import numpy as np  # noqa: PLC0415

    torch = tensor_io.torch_module()
    if torch is not None and isinstance(value, torch.Tensor):
        if fp8 or str(dtype_name) in ("F8_E4M3", "F8_E5M2"):
            return value.to(torch.float32).numpy()
        return value.detach().to("cpu", torch.float32).numpy()
    array = np.asarray(value)
    if fp8 or dtype_name in ("F8_E4M3", "F8_E5M2"):
        try:
            import ml_dtypes  # noqa: PLC0415

            table = (
                ml_dtypes.float8_e5m2
                if dtype_name == "F8_E5M2"
                else ml_dtypes.float8_e4m3fn
            )
            if array.dtype == np.uint8:
                array = array.view(table)
            return np.asarray(array, dtype=np.float32)
        except ImportError:
            if torch is None:
                raise ValueError("FP8 decoding needs torch or ml_dtypes.")
            raw = torch.from_numpy(np.ascontiguousarray(array.view(np.uint8)))
            dtype = torch.float8_e5m2 if dtype_name == "F8_E5M2" else torch.float8_e4m3fn
            return raw.view(dtype).to(torch.float32).numpy()
    return np.asarray(array, dtype=np.float32)


def _dequantize_weight(
    handles: Mapping[str, Any],
    shapes: Mapping[str, tuple[int, ...]],
    key: str,
    *,
    fmt: str,
) -> Any:
    import numpy as np  # noqa: PLC0415

    value = common.read_tensor(handles, key)
    dtype_name = common.dtypes_of(handles, key)
    shape = shapes[key]
    fp8_mode = fmt == "fp8"
    weight = _decode_weight(value, dtype_name, fp8=fp8_mode)
    if weight.shape != shape:
        weight = weight.reshape(shape)

    def sibling(*suffixes: str):
        stem = key[: -len(".weight")] if key.endswith(".weight") else key
        for suffix in suffixes:
            for candidate in (key + suffix, stem + suffix):
                if candidate in shapes:
                    return common.read_tensor(handles, candidate)
        return None

    scale = sibling(".weight_scale_inv", ".weight_scale", ".scale_weight")
    if scale is not None:
        arr = tensor_io.to_float32(scale)
        return weight * _scale_to_shape(arr, shape)

    absmax = sibling(".absmax")
    if absmax is not None:
        arr = tensor_io.to_float32(absmax).reshape(-1)
        total = int(weight.size)
        if arr.size and total % arr.size == 0 and arr.size < total:
            block = total // arr.size
            expanded = np.repeat(arr, block).reshape(shape)
            # bitsandbytes int8 stores values scaled to [-127, 127] by block absmax.
            return weight * (expanded / 127.0)
        if arr.size == 1:
            return weight * (float(arr[0]) / 127.0)
        if arr.size == shape[0]:
            return weight * (arr.reshape((shape[0],) + (1,) * (len(shape) - 1)) / 127.0)
    return weight


def _cast_output(array: Any, target: str):
    import numpy as np  # noqa: PLC0415

    torch = tensor_io.torch_module()
    if torch is not None:
        dtype = {
            "bf16": torch.bfloat16,
            "fp16": torch.float16,
            "fp32": torch.float32,
        }[target]
        return torch.from_numpy(np.ascontiguousarray(array)).to(dtype)
    if target == "fp32":
        return np.ascontiguousarray(array, dtype=np.float32)
    if target == "bf16":
        # safetensors numpy has no bfloat16 dtype; fp16 is the safe lossy fallback.
        return np.ascontiguousarray(array, dtype=np.float16)
    return np.ascontiguousarray(array, dtype=np.float16)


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
        raise ValueError(report.get("blocked_reason") or "This Dequantize plan cannot run.")

    directory = common.source_from_spec(spec)
    config = common.read_config(directory)
    target = str(report["target_dtype"])
    actual_target = target
    if target == "bf16" and tensor_io.torch_module() is None:
        actual_target = "fp16"

    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)

    handles, shapes, opened = common.open_checkpoint(directory)
    writer = common.ShardWriter(checkpoint)
    fmt = str(report["format"])
    bases = set(markers_bases(list(shapes)))
    keys = sorted(shapes)
    total = max(1, len(keys))
    written = 0
    dequantized = 0
    try:
        stage("dequantize", f"Dequantizing {report['model']} -> {actual_target}...", done=0, total=total)
        for position, key in enumerate(keys, start=1):
            if _is_marker(key):
                continue
            if key in bases and key.endswith(".weight"):
                weight = _dequantize_weight(handles, shapes, key, fmt=fmt)
                writer.emit(key, _cast_output(weight, actual_target))
                dequantized += 1
            else:
                value = common.read_tensor(handles, key)
                dtype_name = common.dtypes_of(handles, key)
                torch = tensor_io.torch_module()
                if fmt == "dense":
                    if dtype_name in ("F8_E4M3", "F8_E5M2") or (
                        torch is not None and str(getattr(value, "dtype", "")).startswith("torch.float8")
                    ):
                        weight = _decode_weight(value, dtype_name, fp8=True)
                        writer.emit(key, _cast_output(weight, actual_target))
                    else:
                        writer.emit(key, value)
                else:
                    writer.emit(key, value)
            written += 1
            if position % 25 == 0 or position == total:
                stage(
                    "dequantize",
                    f"{position}/{total} tensors",
                    done=position,
                    total=total,
                    bytes_written=writer.shard_bytes,
                )
        total_bytes, tensor_count = writer.finish()
    finally:
        common.close_all(opened)

    stage("finalizing", "Writing config and tokenizer...")
    updated = json.loads(json.dumps(config))
    updated.pop("quantization_config", None)
    dtype_key = "dtype" if "dtype" in updated or updated.get("model_type") == "qwen3" else "torch_dtype"
    updated[dtype_key] = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[actual_target]
    updated["fun_dequantized"] = {
        "format": "unsloth-fun-dequantized-v1",
        "source_format": fmt,
        "target_dtype": actual_target,
        "requested_dtype": target,
        "dequantized_tensors": dequantized,
    }
    common.write_config(checkpoint, updated)
    common.copy_auxiliary_files(directory, checkpoint)
    (checkpoint / "fun_dequantize.json").write_text(
        json.dumps(updated["fun_dequantized"], indent=2), encoding="utf-8"
    )

    manifest_path = common.write_manifest(
        out,
        "fun.dequantize",
        config={
            "format": fmt,
            "target_dtype": actual_target,
            "requested_dtype": target,
            "dequantized_tensors": dequantized,
        },
        source=directory,
        artifacts={
            "output_dir": str(out),
            "checkpoint": str(checkpoint),
            "weight_bytes": total_bytes,
            "written_tensors": tensor_count,
        },
    )
    stage("completed", "The dequantized checkpoint is ready.", done=1, total=1)
    return {
        "output_dir": str(out),
        "checkpoint": str(checkpoint),
        "manifest_path": manifest_path,
        "format": fmt,
        "target_dtype": actual_target,
        "requested_dtype": target,
        "dequantized_tensors": dequantized,
        "written_tensors": tensor_count,
        "weight_bytes": total_bytes,
        "warnings": report["warnings"],
        "plan": report,
    }
