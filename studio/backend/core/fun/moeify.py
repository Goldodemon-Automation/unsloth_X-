# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Moeify: turn a dense checkpoint straight into a routed-expert MoE.

This is deliberately NOT the Merge MMoE path: it upcycles the dense FFN inside
every converted transformer block, copies the FFN weights into the experts and
writes a router. With a zero router and ``top_k=1`` the converted model
computes exactly what the dense model computed, so training starts from the
same function rather than noise.

Supported dense families and their routed-expert twins:

* ``llama`` / ``mistral`` -> ``mixtral`` (every block is sparse)
* ``qwen2`` -> ``qwen2_moe``
* ``qwen3`` -> ``qwen3_moe``

All reading and writing streams through ``core.advanced.tensor_io`` shards, so
it runs on CPU and preserves bf16 without loading the whole checkpoint.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from core.advanced import merge, policy as policy_module, tensor_io
from core.fun import common

MAX_EXPERTS = 64
MAX_BLOCKS = 256

MOE_TARGETS: dict[str, str] = {
    "llama": "mixtral",
    "mistral": "mixtral",
    "qwen2": "qwen2_moe",
    "qwen3": "qwen3_moe",
}

_ARCHITECTURES = {
    "mixtral": "MixtralForCausalLM",
    "qwen2_moe": "Qwen2MoeForCausalLM",
    "qwen3_moe": "Qwen3MoeForCausalLM",
}

_ROUTING_MODES = {"top_k", "soft_top_k", "expert_choice"}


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
    try:
        parsed = int(float(value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{key} must be a whole number.") from error
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{key} must be between {minimum} and {maximum}.")
    return parsed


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


def _routing_mode(spec: Mapping[str, Any]) -> str:
    raw = spec.get("top_k_routing", spec.get("routing_mode", "top_k"))
    if isinstance(raw, bool):
        return "top_k" if raw else "soft_top_k"
    text = str(raw or "top_k").strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "topk": "top_k",
        "top_k": "top_k",
        "soft": "soft_top_k",
        "soft_topk": "soft_top_k",
        "soft_top_k": "soft_top_k",
        "expert_choice": "expert_choice",
        "expertchoice": "expert_choice",
    }
    mode = aliases.get(text)
    if mode is None:
        raise ValueError(
            "top_k_routing must be one of: top_k, soft_top_k, expert_choice."
        )
    return mode


def _dims(
    config: Mapping[str, Any],
    shapes: Mapping[str, tuple[int, ...]],
    layers: Sequence[int],
) -> dict[str, Any]:
    hidden = merge._first_int(config, merge._HIDDEN_KEYS)
    heads = merge._first_int(config, merge._HEAD_KEYS)
    kv_heads = merge._first_int(config, ("num_key_value_heads", "num_kv_heads")) or heads
    ffn = merge._first_int(config, merge._FFN_KEYS)
    head_dim = merge._first_int(config, ("head_dim",))
    layer = layers[0] if layers else None
    if layer is not None:
        q = shapes.get(f"model.layers.{layer}.self_attn.q_proj.weight")
        if q is not None and heads:
            head_dim = head_dim or max(1, int(q[0]) // int(heads))
            hidden = hidden or int(q[1])
        gate = shapes.get(f"model.layers.{layer}.mlp.gate_proj.weight")
        if gate is not None:
            ffn = ffn or int(gate[0])
            hidden = hidden or int(gate[1])
    return {
        "hidden_size": hidden,
        "num_heads": heads,
        "num_kv_heads": kv_heads,
        "head_dim": head_dim,
        "ffn_width": ffn,
    }


def _router_key(index: int, target: str, hidden: int) -> str:
    if target == "mixtral":
        return f"model.layers.{index}.block_sparse_moe.gate.weight"
    return f"model.layers.{index}.mlp.gate.weight"


def _expert_key(index: int, expert: int, role: str, target: str) -> str:
    if target == "mixtral":
        leaf = {"gate": "w1", "up": "w3", "down": "w2"}[role]
        return f"model.layers.{index}.block_sparse_moe.experts.{expert}.{leaf}.weight"
    leaf = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}[role]
    return f"model.layers.{index}.mlp.experts.{expert}.{leaf}.weight"


def _moe_shape_roles(role: str) -> bool:
    return role in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight")


def _zero(shape: Sequence[int], like):
    torch = tensor_io.torch_module()
    if torch is not None and isinstance(like, torch.Tensor):
        return torch.zeros(tuple(int(dim) for dim in shape), dtype=like.dtype)
    import numpy as np  # noqa: PLC0415

    return np.zeros(tuple(int(dim) for dim in shape), dtype=like.dtype)


def _moe_target(architecture: str) -> Optional[str]:
    return MOE_TARGETS.get(architecture.strip().lower())


def _block_selection(
    indices: Sequence[int],
    *,
    target: str,
    requested_blocks: int,
) -> tuple[list[int], int]:
    """Pick which layer indices become sparse and return (indices, sparse_step)."""
    layer_count = len(indices)
    if target == "mixtral":
        return list(indices), 1
    requested_blocks = max(1, min(layer_count, requested_blocks))
    step = max(1, layer_count // requested_blocks)
    selected = [index for index in indices if (index + 1) % step == 0]
    if not selected:
        selected = [indices[-1]]
    return selected, step


def plan(spec: Mapping[str, Any]) -> dict[str, Any]:
    """Price a dense-to-MoE conversion without loading tensor bodies."""
    directory = common.source_from_spec(spec)
    label, config = merge.read_model_config(str(directory))
    handles, shapes, opened = common.open_checkpoint(directory)
    try:
        if not common.is_llama_layout(shapes):
            raise ValueError(
                f"{label!r} does not have the layer layout Moeify understands "
                "(model.layers.N.self_attn.q_proj.weight). Llama, Mistral, Qwen2 and "
                "Qwen3 checkpoints have it."
            )
        indices = common.layer_indices(shapes)
        if not indices:
            raise ValueError(f"{label!r} has no transformer blocks to edit.")
        dims = _dims(config, shapes, indices)
        architecture = str(config.get("model_type") or "").lower()
        layer_count = len(indices)

        experts_amount = _int(
            spec,
            "experts_amount",
            _int(spec, "experts", 8, maximum=MAX_EXPERTS),
            minimum=2,
            maximum=MAX_EXPERTS,
        )
        experts_per_block = _int(
            spec,
            "experts_per_block",
            min(experts_amount, 2),
            minimum=2,
            maximum=experts_amount,
        )
        if experts_amount % experts_per_block:
            raise ValueError(
                "Experts amount must be a multiple of experts per block "
                f"({experts_amount} is not divisible by {experts_per_block})."
            )
        requested_blocks = min(
            layer_count,
            max(1, experts_amount // experts_per_block),
        )

        top_k_default = max(1, min(experts_per_block, round(experts_per_block * 0.25) or 1))
        top_k = _int(
            spec,
            "top_k",
            top_k_default,
            minimum=1,
            maximum=experts_per_block,
        )
        budget_raw = spec.get("activation_budget_pct", spec.get("activation_budget"))
        if budget_raw in (None, ""):
            budget_pct = round(100.0 * top_k / experts_per_block, 2)
        else:
            budget_pct = _number(
                spec,
                "activation_budget_pct",
                round(100.0 * top_k / experts_per_block, 2),
                minimum=0.01,
                maximum=100.0,
            )
            allowed_top_k = max(1, int(math.ceil(experts_per_block * budget_pct / 100.0)))
            if top_k > allowed_top_k:
                raise ValueError(
                    f"top_k={top_k} exceeds the {budget_pct:g}% activation budget "
                    f"({allowed_top_k} of {experts_per_block} experts)."
                )

        temperature = _number(
            spec,
            "gating_temperature",
            _number(spec, "temperature", 1.0, minimum=0.01, maximum=10.0),
            minimum=0.01,
            maximum=10.0,
        )
        load_balancing_bias = _number(
            spec,
            "load_balancing_bias",
            _number(spec, "router_bias", 0.001, minimum=-10.0, maximum=10.0),
            minimum=-10.0,
            maximum=10.0,
        )
        routing_mode = _routing_mode(spec)

        target = _moe_target(architecture)
        blocked_reason: Optional[str] = None
        warnings: list[str] = []
        if target is None:
            blocked_reason = (
                f"{label!r} is {architecture or 'an unnamed architecture'}. Moeify needs "
                "a routed-expert twin that loaders recognise: "
                + ", ".join(f"{name} -> {twin}" for name, twin in sorted(MOE_TARGETS.items()))
                + "."
            )
        selected, sparse_step = _block_selection(
            indices,
            target=target or "mixtral",
            requested_blocks=requested_blocks,
        )
        if target == "mixtral" and len(selected) != layer_count:
            warnings.append(
                "Mixtral architectures mark every block sparse, so all "
                f"{layer_count} blocks receive {experts_per_block} experts instead of "
                f"{len(selected)}; set experts amount to "
                f"{experts_per_block * layer_count} to match the effective total."
            )
        effective_total = experts_per_block * len(selected)
        if effective_total != experts_amount and target != "mixtral":
            warnings.append(
                f"The layer count rounds the request to {len(selected)} MoE block(s) "
                f"holding {effective_total} experts total."
            )

        # Parameter accounting straight from the stored shapes.
        base_params = 0
        for shape in shapes.values():
            count = 1
            for dim in shape:
                count *= int(dim)
            base_params += count
        ffn_per_layer = 0
        layer = indices[0]
        for role in ("mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
            shape = shapes.get(f"model.layers.{layer}.{role}")
            if shape:
                count = 1
                for dim in shape:
                    count *= int(dim)
                ffn_per_layer += count
        hidden = int(dims["hidden_size"] or 0)
        after_params = base_params
        for index in selected:
            # Drop the single dense FFN, add experts_per_block copies + router.
            after_params -= ffn_per_layer
            after_params += ffn_per_layer * experts_per_block + experts_per_block * max(1, hidden)
    finally:
        common.close_all(opened)

    base_bytes = base_params * 2
    after_bytes = after_params * 2
    return {
        "model": label,
        "architecture": architecture or "unknown",
        "moe_architecture": target,
        "runnable": blocked_reason is None,
        "blocked_reason": blocked_reason,
        "base": {
            "layers": layer_count,
            "layer_indices": indices,
            "hidden_size": hidden,
            "num_heads": int(dims["num_heads"] or 0),
            "num_kv_heads": int(dims["num_kv_heads"] or 0),
            "head_dim": int(dims["head_dim"] or 0),
            "ffn_width": int(dims["ffn_width"] or 0),
            "params": base_params,
            "params_label": common.format_params(base_params),
            "bytes": base_bytes,
            "bytes_label": common.format_bytes(base_bytes),
        },
        "moe": {
            "experts": experts_per_block,
            "experts_amount": experts_amount,
            "experts_per_block": experts_per_block,
            "effective_total_experts": effective_total,
            "top_k": top_k,
            "activation_budget_pct": budget_pct,
            "gating_temperature": temperature,
            "load_balancing_bias": load_balancing_bias,
            "top_k_routing": routing_mode,
            "architecture": target,
            "blocks": len(selected),
            "block_indices": selected,
            "decoder_sparse_step": sparse_step,
            "router": "zeros",
            "ffn_width": int(dims["ffn_width"] or 0),
        }
        if target
        else None,
        "projection": {
            "params": after_params,
            "params_label": common.format_params(after_params),
            "bytes": after_bytes,
            "bytes_label": common.format_bytes(after_bytes),
            "ratio": round(after_params / base_params, 4) if base_params else 1.0,
        },
        "warnings": warnings,
        "notes": [
            "This writes a real routed-expert checkpoint, not a Merge MMoE bundle.",
            "The router starts at zero, so with top_k=1 the converted model computes the "
            "same function as the dense model until training teaches it to route.",
            "The tokenizer is copied unchanged; the vocabulary is never touched.",
        ],
    }


def _updated_config(
    config: Mapping[str, Any],
    report: Mapping[str, Any],
) -> dict[str, Any]:
    updated = json.loads(json.dumps(config))
    moe = report["moe"]
    target = str(moe["architecture"])
    updated["model_type"] = target
    updated["architectures"] = [_ARCHITECTURES.get(target, "MixtralForCausalLM")]
    updated["num_experts_per_tok"] = int(moe["top_k"])
    updated["router_aux_loss_coef"] = float(moe["load_balancing_bias"])
    updated["router_temperature"] = float(moe["gating_temperature"])
    if target == "mixtral":
        updated["num_local_experts"] = int(moe["experts_per_block"])
        updated.pop("num_experts", None)
    else:
        updated["num_experts"] = int(moe["experts_per_block"])
        updated["moe_intermediate_size"] = int(moe["ffn_width"])
        updated["shared_expert_intermediate_size"] = 0
        updated["decoder_sparse_step"] = int(moe["decoder_sparse_step"])
        updated.pop("num_local_experts", None)
    updated["fun_moe"] = {
        "experts_amount": int(moe["experts_amount"]),
        "experts_per_block": int(moe["experts_per_block"]),
        "effective_total_experts": int(moe["effective_total_experts"]),
        "top_k": int(moe["top_k"]),
        "activation_budget_pct": float(moe["activation_budget_pct"]),
        "gating_temperature": float(moe["gating_temperature"]),
        "load_balancing_bias": float(moe["load_balancing_bias"]),
        "top_k_routing": str(moe["top_k_routing"]),
        "block_indices": list(moe["block_indices"]),
        "router_init": "zeros",
        "format": "unsloth-fun-moe-v1",
    }
    return updated


def run(
    spec: Mapping[str, Any],
    *,
    output_dir: str,
    progress: Optional[Callable[[dict[str, Any]], None]] = None,
) -> dict[str, Any]:
    """Write the upcycled MoE checkpoint into ``output_dir``."""
    def stage(name: str, message: str, **extra: Any) -> None:
        if progress is not None:
            try:
                progress({"stage": name, "message": message, **extra})
            except Exception:  # noqa: BLE001 - progress must never fail a job
                pass

    report = plan(spec)
    if not report["runnable"]:
        raise ValueError(report.get("blocked_reason") or "This Moeify plan cannot run.")

    directory = common.source_from_spec(spec)
    config = common.read_config(directory)
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)

    base = report["base"]
    moe = report["moe"]
    target = str(moe["architecture"])
    experts = int(moe["experts_per_block"])
    selected = set(int(index) for index in moe["block_indices"])
    hidden = int(base["hidden_size"])
    indices = list(base["layer_indices"])
    layer_map = {old: new for new, old in enumerate(indices)}

    handles, shapes, opened = common.open_checkpoint(directory)
    writer = common.ShardWriter(checkpoint)
    keys = sorted(shapes)
    total = max(1, len(keys))
    written = 0
    try:
        stage("moeify", f"Converting {report['model']} to {target}...", done=0, total=total)
        for position, key in enumerate(keys, start=1):
            match = common.LAYER_RE.match(key)
            value = common.read_tensor(handles, key)
            if match is None:
                writer.emit(key, value)
                written += 1
                continue
            old = int(match.group("index"))
            if old not in layer_map:
                continue
            new = layer_map[old]
            role = match.group("tail").lstrip(".")
            renamed = f"{match.group('head')}{new}{match.group('tail')}"
            if _moe_shape_roles(role) and old in selected:
                leaf = {
                    "mlp.gate_proj.weight": "gate",
                    "mlp.up_proj.weight": "up",
                    "mlp.down_proj.weight": "down",
                }[role]
                for expert in range(experts):
                    writer.emit(_expert_key(new, expert, leaf, target), value)
                if leaf == "down":
                    writer.emit(
                        _router_key(new, target, hidden),
                        _zero((experts, hidden), value),
                    )
            else:
                writer.emit(renamed, value)
            written += 1
            if position % 25 == 0 or position == total:
                stage(
                    "moeify",
                    f"{position}/{total} tensors",
                    done=position,
                    total=total,
                    bytes_written=writer.shard_bytes,
                )
        total_bytes, written = writer.finish()
    finally:
        common.close_all(opened)

    stage("finalizing", "Writing config, sidecar and tokenizer...")
    updated = _updated_config(config, report)
    common.write_config(checkpoint, updated)
    (checkpoint / "fun_moe.json").write_text(
        json.dumps(updated["fun_moe"], indent=2), encoding="utf-8"
    )
    common.copy_auxiliary_files(directory, checkpoint)

    manifest_path = common.write_manifest(
        out,
        "fun.moeify",
        config={
            "experts_amount": moe["experts_amount"],
            "experts_per_block": moe["experts_per_block"],
            "top_k": moe["top_k"],
            "activation_budget_pct": moe["activation_budget_pct"],
            "gating_temperature": moe["gating_temperature"],
            "load_balancing_bias": moe["load_balancing_bias"],
            "top_k_routing": moe["top_k_routing"],
            "moe_architecture": target,
        },
        source=directory,
        artifacts={
            "output_dir": str(out),
            "checkpoint": str(checkpoint),
            "params": report["projection"]["params"],
            "weight_bytes": total_bytes,
            "written_tensors": written,
        },
    )
    stage("completed", "The Moeified checkpoint is ready.", done=1, total=1)
    return {
        "output_dir": str(out),
        "checkpoint": str(checkpoint),
        "manifest_path": manifest_path,
        "params": report["projection"]["params"],
        "params_label": report["projection"]["params_label"],
        "weight_bytes": total_bytes,
        "written_tensors": written,
        "architecture": target,
        "warnings": report["warnings"],
        "moe": moe,
        "plan": report,
    }
