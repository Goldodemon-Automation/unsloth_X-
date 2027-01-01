# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Loopify: turn a stacked transformer into a looped / recurrent-depth model.

A checkpoint is split into three parts:

* **prelude** - executed once before the loop,
* **core** - reused across every loop pass (Universal Transformers /
  Recurrent Depth / Ouro / RLT style),
* **coda** - executed once after the loop.

With ``shared_core=True`` the core block stack is stored once and the Fun loop
runtime repeats it ``loops`` times. With ``shared_core=False`` the core weights
are materialised ``loops`` times so a standard forward pass already contains
the repeated depth. Optional learned exit gates and cross-token state carry are
recorded in ``fun_loop`` / ``loop_config.json`` for the runtime.

The loop amount selection in Chat always offers 1x (Doesn't loop), 2x, 3x and
4x for a loopified (supported) model.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from core.advanced import merge
from core.fun import common

MAX_LOOPS = 16
LOOP_AMOUNT_OPTIONS = [1, 2, 3, 4]


def _int(
    spec: Mapping[str, Any],
    key: str,
    default: int,
    *,
    minimum: int = 0,
    maximum: int = 10**9,
) -> int:
    value = spec.get(key)
    if value in (None, ""):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a whole number.")
    try:
        parsed = int(float(value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be a whole number.") from error
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}.")
    return parsed


def _bool(spec: Mapping[str, Any], *keys: str, default: bool = False) -> bool:
    for key in keys:
        if key in spec and spec[key] is not None:
            value = spec[key]
            if isinstance(value, bool):
                return value
            if isinstance(value, (int, float)):
                return bool(value)
            text = str(value).strip().lower()
            if text in ("true", "1", "yes", "on"):
                return True
            if text in ("false", "0", "no", "off"):
                return False
    return default


def _shared_core_flag(spec: Mapping[str, Any]) -> bool:
    if "shared_core" in spec and spec["shared_core"] is not None:
        return _bool(spec, "shared_core", default=True)
    mode = str(spec.get("mode") or "shared_core").strip().lower().replace("-", "_")
    if mode in ("block_stack", "expanded", "duplicate", "repeated"):
        return False
    return True


def plan(spec: Mapping[str, Any]) -> dict[str, Any]:
    directory = common.source_from_spec(spec)
    label, config = merge.read_model_config(str(directory))
    handles, shapes, opened = common.open_checkpoint(directory)
    try:
        if not common.is_llama_layout(shapes):
            raise ValueError(
                f"{label!r} does not have the layer layout Loopify understands "
                "(model.layers.N.self_attn.q_proj.weight)."
            )
        indices = common.layer_indices(shapes)
        total_layers = len(indices)
        if total_layers < 1:
            raise ValueError(f"{label!r} has no transformer blocks to loop.")
        loops = _int(spec, "loops", _int(spec, "loop_amount", 2, minimum=1, maximum=MAX_LOOPS), minimum=1, maximum=MAX_LOOPS)
        default_prelude = min(1, max(0, total_layers - 1))
        prelude = _int(spec, "prelude_layers", default_prelude, minimum=0, maximum=max(0, total_layers - 1))
        coda_default = min(1, max(0, total_layers - prelude - 1))
        coda = _int(spec, "coda_layers", coda_default, minimum=0, maximum=max(0, total_layers - prelude))
        core = total_layers - prelude - coda
        if core < 1:
            raise ValueError(
                f"Prelude ({prelude}) + coda ({coda}) must leave at least one core layer out of "
                f"{total_layers} total layers."
            )
        requested_core = spec.get("core_layers")
        if requested_core not in (None, "") and _int(
            spec, "core_layers", core, minimum=1, maximum=total_layers
        ) != core:
            raise ValueError(
                f"core_layers ({requested_core}) must equal total_layers - prelude_layers - "
                f"coda_layers ({core})."
            )
        shared_core = _shared_core_flag(spec)
        exit_gate = _bool(spec, "exit_gate", "exit_gates", default=False)
        cross_token_state_carry = _bool(
            spec,
            "cross_token_state_carry",
            "state_carry",
            "cross_token_state",
            default=False,
        )
        mode = "shared_core" if shared_core else "block_stack"
        prelude_indices = indices[:prelude]
        core_indices = indices[prelude : prelude + core]
        coda_indices = indices[prelude + core :]
        if shared_core:
            layer_map = list(indices)
        else:
            expanded_core = [index for _ in range(loops) for index in core_indices]
            layer_map = list(prelude_indices) + expanded_core + list(coda_indices)
        stored_layers = len(layer_map)
        warnings: list[str] = []
        if loops == 1:
            warnings.append("Loop amount is 1x (Doesn't loop); the result executes once per token.")
        if total_layers < 3:
            warnings.append(
                f"This checkpoint has {total_layers} layer(s); prelude/coda splits fall back to "
                "a minimal loop core."
            )
        if not shared_core:
            warnings.append(
                f"Block-stack mode stores the {core} core layer(s) {loops} times "
                f"({stored_layers} layers total) instead of sharing one core."
            )
        if cross_token_state_carry:
            warnings.append(
                "Cross-token state carry is recorded in fun_loop for the runtime; the stored "
                "weights themselves are unchanged by the flag."
            )
    finally:
        common.close_all(opened)

    params_note = (
        f"{stored_layers} stored layers: {prelude} prelude, {core} core "
        f"{'shared across ' + str(loops) + ' pass(es)' if shared_core else 'stored ' + str(loops) + ' times'}, "
        f"{coda} coda."
    )
    return {
        "model": label,
        "architecture": str(config.get("model_type") or config.get("architectures") or "unknown"),
        "runnable": True,
        "blocked_reason": None,
        "layers": {
            "total": total_layers,
            "indices": indices,
            "prelude": prelude,
            "core": core,
            "coda": coda,
            "prelude_indices": prelude_indices,
            "core_indices": core_indices,
            "coda_indices": coda_indices,
            "stored_layers": stored_layers,
            "layer_map": layer_map,
        },
        "loop": {
            "amount": loops,
            "loops": loops,
            "options": list(LOOP_AMOUNT_OPTIONS),
            "shared_core": shared_core,
            "mode": mode,
            "exit_gate": exit_gate,
            "cross_token_state_carry": cross_token_state_carry,
            "state_carry": cross_token_state_carry,
            "passes_per_token": loops,
        },
        "summary": params_note,
        "warnings": warnings,
        "notes": [
            "Loopify models the Universal Transformers / Recurrent Depth / Ouro / RLT family: "
            "the shared middle core runs repeatedly per token while prelude and coda run once.",
            "fun_loop in config.json and loop_config.json describe the loop to the runtime; "
            "supported models expose Example Loop -> Loop Amount (1x, 2x, 3x, 4x) in Chat.",
        ],
    }


def _updated_config(
    config: Mapping[str, Any],
    report: Mapping[str, Any],
) -> dict[str, Any]:
    updated = json.loads(json.dumps(config))
    layers = report["layers"]
    loop = report["loop"]
    updated["num_hidden_layers"] = int(layers["stored_layers"])
    shared_core = bool(loop["shared_core"])
    updated["fun_loop"] = {
        "format": "unsloth-fun-loop-v1",
        "enabled": True,
        "loops": int(loop["loops"]),
        "loop_amount": int(loop["amount"]),
        "options": list(loop["options"]),
        "prelude_layers": int(layers["prelude"]),
        "core_layers": int(layers["core"]),
        "coda_layers": int(layers["coda"]),
        "shared_core": shared_core,
        "mode": str(loop["mode"]),
        "exit_gate": bool(loop["exit_gate"]),
        "cross_token_state_carry": bool(loop["cross_token_state_carry"]),
        "source_num_hidden_layers": int(layers["total"]),
        "stored_num_hidden_layers": int(layers["stored_layers"]),
        "loop_layer_start": int(layers["prelude"]) if shared_core else None,
        "loop_layer_end": int(layers["prelude"] + layers["core"] - 1) if shared_core else None,
        "layer_map": list(layers["layer_map"]),
        "architecture_family": "looped-transformer",
    }
    return updated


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
        raise ValueError(report.get("blocked_reason") or "This Loopify plan cannot run.")

    directory = common.source_from_spec(spec)
    config = common.read_config(directory)
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)

    layers = report["layers"]
    layer_map = list(layers["layer_map"])
    # A source layer can land at several stored indices in block-stack (expanded) mode.
    destinations: dict[int, list[int]] = {}
    for new_index, old_index in enumerate(layer_map):
        destinations.setdefault(int(old_index), []).append(new_index)
    shared_core = bool(report["loop"]["shared_core"])
    old_to_new = (
        {int(old): [new] for old, new in zip(layers["indices"], layer_map)}
        if shared_core
        else destinations
    )

    handles, shapes, opened = common.open_checkpoint(directory)
    writer = common.ShardWriter(checkpoint)
    keys = sorted(shapes)
    total = max(1, len(keys))
    written = 0
    try:
        stage("loopify", f"Writing looped checkpoint ({layers['stored_layers']} stored layers)...", done=0, total=total)
        for position, key in enumerate(keys, start=1):
            value = common.read_tensor(handles, key)
            match = common.LAYER_RE.match(key)
            if match is None:
                writer.emit(key, value)
                written += 1
            else:
                old = int(match.group("index"))
                targets = old_to_new.get(old, [])
                if targets:
                    for new in targets:
                        renamed = f"{match.group('head')}{new}{match.group('tail')}"
                        writer.emit(renamed, value)
                        written += 1
            if position % 25 == 0 or position == total:
                stage(
                    "loopify",
                    f"{position}/{total} source tensors",
                    done=position,
                    total=total,
                    bytes_written=writer.shard_bytes,
                )
        # Emit any explicitly configured exit gate parameters (zero-initialised sigmoid bias).
        if report["loop"]["exit_gate"]:
            import numpy as np  # noqa: PLC0415
            from core.advanced import tensor_io  # noqa: PLC0415

            hidden = int(common.config_dims(config)["hidden_size"] or 0)
            if hidden > 0:
                torch = tensor_io.torch_module()
                make = (
                    (lambda shape: torch.zeros(shape, dtype=torch.float32))
                    if torch is not None
                    else (lambda shape: np.zeros(shape, dtype=np.float32))
                )
                writer.emit("fun_loop.exit_gate.weight", make((1, hidden)))
                writer.emit("fun_loop.exit_gate.bias", make((1,)))
        total_bytes, tensor_count = writer.finish()
    finally:
        common.close_all(opened)

    stage("finalizing", "Writing loop_config.json, config and tokenizer...")
    updated = _updated_config(config, report)
    common.write_config(checkpoint, updated)
    common.copy_auxiliary_files(directory, checkpoint)
    loop_config = {
        **updated["fun_loop"],
        "prelude_indices": layers["prelude_indices"],
        "core_indices": layers["core_indices"],
        "coda_indices": layers["coda_indices"],
        "stored_layer_map": layer_map,
        "description": "Looped / recurrent-depth checkpoint produced by Fun -> Loopify.",
    }
    (checkpoint / "loop_config.json").write_text(
        json.dumps(loop_config, indent=2), encoding="utf-8"
    )

    manifest_path = common.write_manifest(
        out,
        "fun.loopify",
        config={
            "loops": report["loop"]["loops"],
            "prelude_layers": layers["prelude"],
            "core_layers": layers["core"],
            "coda_layers": layers["coda"],
            "shared_core": shared_core,
            "exit_gate": report["loop"]["exit_gate"],
            "cross_token_state_carry": report["loop"]["cross_token_state_carry"],
            "stored_layers": layers["stored_layers"],
        },
        source=directory,
        artifacts={
            "output_dir": str(out),
            "checkpoint": str(checkpoint),
            "weight_bytes": total_bytes,
            "written_tensors": tensor_count,
            "loop_config": "loop_config.json",
        },
    )
    stage("completed", "The looped checkpoint is ready.", done=1, total=1)
    return {
        "output_dir": str(out),
        "checkpoint": str(checkpoint),
        "manifest_path": manifest_path,
        "loop": report["loop"],
        "layers": layers,
        "written_tensors": tensor_count,
        "weight_bytes": total_bytes,
        "warnings": report["warnings"],
        "plan": report,
    }


def loop_support(model_path: Any) -> dict[str, Any]:
    """Whether a checkpoint is a supported Example Loop model, for status routing.

    Accepts a local checkpoint folder, a config.json path or an already parsed
    config mapping. Never raises: an unreadable/unknown path answers unsupported.
    """
    config: Optional[Mapping[str, Any]] = None
    if isinstance(model_path, Mapping):
        config = model_path
    else:
        raw = str(model_path or "").strip()
        if not raw:
            return {"supported": False, "max_amount": 0, "options": []}
        path = Path(raw).expanduser()
        try:
            if path.is_file():
                if path.name.endswith(".json"):
                    config = json.loads(path.read_text(encoding="utf-8"))
                else:
                    sibling = path.parent / "config.json"
                    if sibling.is_file():
                        config = json.loads(sibling.read_text(encoding="utf-8"))
            elif path.is_dir():
                candidates = [path, *merge._snapshot_dirs(path)]
                for candidate in candidates:
                    config_file = candidate / "config.json"
                    if config_file.is_file():
                        config = json.loads(config_file.read_text(encoding="utf-8"))
                        break
        except (OSError, ValueError):
            config = None
    if not isinstance(config, Mapping):
        return {"supported": False, "max_amount": 0, "options": []}
    loop = config.get("fun_loop")
    if not isinstance(loop, Mapping):
        # Tolerate simpler loop metadata written by compatible tools.
        if any(key in config for key in ("loop_count", "num_loops", "loop_amount", "looped")):
            loop = config
        else:
            return {"supported": False, "max_amount": 0, "options": []}
    enabled = loop.get("enabled", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() not in ("false", "0", "no", "off")
    if not enabled:
        return {"supported": False, "max_amount": 0, "options": []}
    try:
        configured = int(loop.get("loops") or loop.get("loop_count") or loop.get("num_loops") or loop.get("loop_amount") or 2)
    except (TypeError, ValueError):
        configured = 2
    options = list(LOOP_AMOUNT_OPTIONS)
    if configured > max(options):
        options.append(configured)
    return {
        "supported": True,
        "max_amount": max(options),
        "options": options,
        "configured_amount": configured,
        "prelude_layers": int(loop.get("prelude_layers") or 0),
        "core_layers": int(loop.get("core_layers") or 0),
        "coda_layers": int(loop.get("coda_layers") or 0),
        "exit_gate": bool(loop.get("exit_gate", False)),
        "cross_token_state_carry": bool(loop.get("cross_token_state_carry", False)),
    }


def is_loop_supported(model_path: Any) -> bool:
    return bool(loop_support(model_path).get("supported"))
