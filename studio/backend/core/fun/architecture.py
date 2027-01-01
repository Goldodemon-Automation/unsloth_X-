# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Modify Architecture: reasoning modes, context window and the raw node graph.

The checkpoint weights are copied untouched; the architecture overrides land in
``config.json`` (``max_position_embeddings`` / ``rope_scaling`` and ``fun_*``
sections), ``fun_architecture.json`` and ``tokenizer_config.json`` so a runtime
that understands the Fun architecture sidecar can honour them while every
standard loader still reads the base dimensions.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from core.advanced import merge
from core.fun import common

MAX_CONTEXT_WINDOW = 16_000_000  # 16M tokens, the product ceiling
MIN_CONTEXT_WINDOW = 1024
MAX_REASONING_MODES = 32
MAX_GRAPH_NODES = 256
MAX_GRAPH_EDGES = 1024

NODE_TYPES = (
    "input",
    "intermediate",
    "output",
    "block",
    "router",
    "adapter",
    "norm",
    "activation",
)
TERMINAL_TYPES = ("input", "output")
EDGE_KINDS = ("forward", "skip", "feedback")
ROPE_METHODS = ("linear", "yarn", "dynamic", "longrope")


def _normalize_modes(raw: Any) -> list[dict[str, str]]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items: list[Any] = [part.strip() for part in raw.split(",") if part.strip()]
    elif isinstance(raw, Mapping):
        items = [raw]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        raise ValueError("Reasoning modes must be a list of names or a comma-separated string.")
    if len(items) > MAX_REASONING_MODES:
        raise ValueError(f"At most {MAX_REASONING_MODES} reasoning modes can be defined.")
    modes: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in items:
        if isinstance(item, Mapping):
            name = str(item.get("name") or item.get("id") or "").strip()
            description = str(item.get("description") or "").strip()
        else:
            name = str(item or "").strip()
            description = ""
        if not name:
            raise ValueError("Reasoning mode names cannot be empty.")
        if len(name) > 64:
            raise ValueError("Reasoning mode names must be 64 characters or fewer.")
        key = name.casefold()
        if key in seen:
            raise ValueError(f"Duplicate reasoning mode {name!r}.")
        seen.add(key)
        modes.append({"name": name, "description": description})
    return modes


def _existing_modes(config: Mapping[str, Any], directory: Path) -> list[dict[str, str]]:
    found = config.get("fun_reasoning")
    if isinstance(found, Mapping) and isinstance(found.get("modes"), (list, tuple)):
        try:
            return _normalize_modes(list(found["modes"]))
        except ValueError:
            pass
    tokenizer_config = directory / "tokenizer_config.json"
    if tokenizer_config.is_file():
        try:
            parsed = json.loads(tokenizer_config.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            parsed = {}
        if isinstance(parsed, Mapping) and isinstance(parsed.get("reasoning_modes"), (list, tuple)):
            try:
                return _normalize_modes(list(parsed["reasoning_modes"]))
            except ValueError:
                pass
    return []


def _positive_int(value: Any, *, field: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field} must be a whole number.")
    try:
        parsed = int(float(value))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a whole number.") from error
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{field} must be between {minimum} and {maximum}.")
    return parsed


def _default_graph(config: Mapping[str, Any], dims: Mapping[str, Any]) -> dict[str, Any]:
    hidden = int(dims.get("hidden_size") or config.get("hidden_size") or 0)
    layers = int(dims.get("num_layers") or config.get("num_hidden_layers") or 0)
    return {
        "nodes": [
            {"id": "input", "type": "input", "label": "Input", "width": hidden, "norm": True, "activation": "none"},
            {
                "id": "intermediate",
                "type": "intermediate",
                "label": "Intermediate",
                "width": hidden,
                "layers": layers,
                "norm": True,
                "activation": "silu",
            },
            {"id": "output", "type": "output", "label": "Output", "width": hidden, "norm": True, "activation": "none"},
        ],
        "edges": [
            {"id": "e-input-intermediate", "source": "input", "target": "intermediate", "kind": "forward"},
            {"id": "e-intermediate-output", "source": "intermediate", "target": "output", "kind": "forward"},
        ],
    }


def _clean_graph(
    raw: Any,
    config: Mapping[str, Any],
    dims: Mapping[str, Any],
) -> dict[str, Any]:
    if raw in (None, "", {}):
        return _default_graph(config, dims)
    if not isinstance(raw, Mapping):
        raise ValueError("architecture_graph must be an object with nodes and edges.")
    raw_nodes = raw.get("nodes") or []
    raw_edges = raw.get("edges") or []
    if not isinstance(raw_nodes, (list, tuple)) or not isinstance(raw_edges, (list, tuple)):
        raise ValueError("architecture_graph.nodes and .edges must be lists.")
    if len(raw_nodes) > MAX_GRAPH_NODES:
        raise ValueError(f"At most {MAX_GRAPH_NODES} nodes fit in the architecture graph.")
    if len(raw_edges) > MAX_GRAPH_EDGES:
        raise ValueError(f"At most {MAX_GRAPH_EDGES} edges fit in the architecture graph.")

    nodes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in raw_nodes:
        if not isinstance(entry, Mapping):
            raise ValueError("Every architecture graph node must be an object.")
        node_id = str(entry.get("id") or "").strip()
        if not node_id:
            raise ValueError("Every architecture graph node needs an id.")
        if node_id in seen:
            raise ValueError(f"Duplicate architecture graph node id {node_id!r}.")
        seen.add(node_id)
        node_type = str(entry.get("type") or "block").strip().lower()
        if node_type not in NODE_TYPES:
            raise ValueError(
                f"Node {node_id!r} has unknown type {node_type!r}; expected one of "
                + ", ".join(NODE_TYPES)
                + "."
            )
        width_raw = entry.get("width", entry.get("dim"))
        width: Optional[int] = None
        if width_raw not in (None, ""):
            width = _positive_int(
                width_raw,
                field=f"{node_id}.width",
                minimum=1,
                maximum=MAX_CONTEXT_WINDOW,
            )
        node: dict[str, Any] = {
            "id": node_id,
            "type": node_type,
            "label": str(entry.get("label") or node_id).strip()[:120],
            "norm": bool(entry.get("norm", False)),
            "activation": str(entry.get("activation") or "none").strip()[:40] or "none",
        }
        if width is not None:
            node["width"] = width
        for key in ("layers", "experts", "top_k", "position", "x", "y"):
            if key in entry and entry[key] not in (None, ""):
                try:
                    node[key] = int(float(entry[key]))
                except (TypeError, ValueError):
                    pass
        nodes.append(node)

    for terminal in TERMINAL_TYPES:
        if not any(node["type"] == terminal for node in nodes):
            raise ValueError(f"The architecture graph needs at least one {terminal} node.")

    edges: list[dict[str, str]] = []
    edge_ids: set[str] = set()
    for index, entry in enumerate(raw_edges):
        if not isinstance(entry, Mapping):
            raise ValueError("Every architecture graph edge must be an object.")
        source = str(entry.get("source") or "").strip()
        target = str(entry.get("target") or "").strip()
        if source not in seen or target not in seen:
            raise ValueError(f"Edge {index + 1} references a missing node ({source!r} -> {target!r}).")
        if source == target:
            raise ValueError(f"Edge {index + 1} is a self-loop on {source!r}; mark feedback loops explicitly.")
        kind = str(entry.get("kind") or "forward").strip().lower()
        if kind not in EDGE_KINDS:
            raise ValueError(f"Edge kind must be one of: {', '.join(EDGE_KINDS)}.")
        edge_id = str(entry.get("id") or f"e-{source}-{target}-{index + 1}").strip()
        if edge_id in edge_ids:
            raise ValueError(f"Duplicate architecture graph edge id {edge_id!r}.")
        edge_ids.add(edge_id)
        edges.append({"id": edge_id, "source": source, "target": target, "kind": kind})

    # Forward/skip edges must stay acyclic; feedback edges are the explicit loop mechanism.
    adjacency: dict[str, list[str]] = {node_id: [] for node_id in seen}
    for edge in edges:
        if edge["kind"] != "feedback":
            adjacency[edge["source"]].append(edge["target"])
    state: dict[str, int] = {}

    def visit(node_id: str) -> None:
        if state.get(node_id) == 1:
            raise ValueError(
                "Forward/skip edges contain a cycle; add the loop as a feedback edge instead."
            )
        if state.get(node_id) == 2:
            return
        state[node_id] = 1
        for nxt in adjacency[node_id]:
            visit(nxt)
        state[node_id] = 2

    for node_id in seen:
        visit(node_id)

    return {"nodes": nodes, "edges": edges}


def _graph_summary(graph: Mapping[str, Any]) -> dict[str, Any]:
    nodes = list(graph["nodes"])
    edges = list(graph["edges"])
    by_type: dict[str, int] = {}
    for node in nodes:
        by_type[node["type"]] = by_type.get(node["type"], 0) + 1
    widths = {
        node["type"]: node.get("width")
        for node in nodes
        if node["type"] in ("input", "intermediate", "output")
    }
    return {
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "by_type": by_type,
        "skip_edges": sum(1 for edge in edges if edge["kind"] == "skip"),
        "feedback_edges": sum(1 for edge in edges if edge["kind"] == "feedback"),
        "widths": widths,
    }


def plan(spec: Mapping[str, Any]) -> dict[str, Any]:
    directory = common.source_from_spec(spec)
    label, config = merge.read_model_config(str(directory))
    dims = common.config_dims(config)

    existing = _existing_modes(config, directory)
    add_requested = spec.get("add_reasoning_modes")
    change_requested = spec.get(
        "change_reasoning_modes",
        spec.get("reasoning_modes") if "reasoning_modes" in spec else None,
    )
    added = _normalize_modes(add_requested)
    changed = _normalize_modes(change_requested)
    warnings: list[str] = []
    blocked_reason: Optional[str] = None

    if changed:
        modes = list(changed)
        if added:
            existing_names = {mode["name"].casefold() for mode in modes}
            for mode in added:
                if mode["name"].casefold() not in existing_names:
                    modes.append(mode)
                    existing_names.add(mode["name"].casefold())
        else:
            added = []
    else:
        modes = list(existing)
        known = {mode["name"].casefold() for mode in modes}
        added = []
        for mode in _normalize_modes(add_requested):
            if mode["name"].casefold() in known:
                warnings.append(f"Reasoning mode {mode['name']!r} already exists; kept once.")
                continue
            modes.append(mode)
            known.add(mode["name"].casefold())
            added.append(mode)
        if len(modes) > MAX_REASONING_MODES:
            raise ValueError(f"At most {MAX_REASONING_MODES} reasoning modes can be defined.")

    default_mode = str(spec.get("default_reasoning_mode") or "").strip()
    previous_default = ""
    if isinstance(config.get("fun_reasoning"), Mapping):
        previous_default = str(config["fun_reasoning"].get("default_mode") or "")
    if not default_mode:
        default_mode = previous_default if previous_default else (modes[0]["name"] if modes else "")
    if modes:
        match = next((m["name"] for m in modes if m["name"].casefold() == default_mode.casefold()), None)
        if match is None:
            blocked_reason = (
                f"Default reasoning mode {default_mode!r} is not in the mode list "
                f"({', '.join(m['name'] for m in modes)})."
            )
            default_mode = modes[0]["name"]
        else:
            default_mode = match

    old_context = config.get("max_position_embeddings") or config.get("max_seq_len")
    old_context_int: Optional[int] = None
    if isinstance(old_context, (int, float)) and not isinstance(old_context, bool):
        old_context_int = int(old_context)
    requested_raw = spec.get(
        "max_context_window",
        spec.get("max_position_embeddings"),
    )
    requested_context = old_context_int
    context_changed = False
    rope_method = str(spec.get("rope_method") or "yarn").strip().lower()
    if rope_method not in ROPE_METHODS:
        raise ValueError(f"rope_method must be one of: {', '.join(ROPE_METHODS)}.")
    rope_factor = 1.0
    if requested_raw not in (None, ""):
        requested_context = _positive_int(
            requested_raw,
            field="max_context_window",
            minimum=MIN_CONTEXT_WINDOW,
            maximum=MAX_CONTEXT_WINDOW,
        )
        context_changed = requested_context != old_context_int
        if old_context_int and old_context_int > 0 and requested_context > old_context_int:
            rope_factor = round(requested_context / old_context_int, 6)
            if rope_factor > 1000:
                warnings.append(
                    "A training-free context extension above 1000x is far beyond the original "
                    "RoPE range; expect quality loss without continued training."
                )
        elif old_context_int and requested_context < old_context_int:
            rope_factor = 1.0
    if requested_context is not None and requested_context > MAX_CONTEXT_WINDOW:
        blocked_reason = f"Max context window cannot exceed {MAX_CONTEXT_WINDOW:,} tokens (16M)."

    graph_raw = spec.get("architecture_graph", spec.get("graph"))
    graph = _clean_graph(graph_raw, config, dims)
    if (
        graph["nodes"]
        and all(node["type"] in ("input", "intermediate", "output") for node in graph["nodes"])
        and not graph_raw
    ):
        pass  # default graph only, no graph edit requested

    graph_requested = graph_raw not in (None, "", {})
    changed_anything = bool(added or changed or context_changed or graph_requested)
    if not changed_anything:
        warnings.append("No architecture change was requested; running copies the checkpoint.")

    return {
        "model": label,
        "architecture": str(config.get("model_type") or config.get("architectures") or "unknown"),
        "runnable": blocked_reason is None,
        "blocked_reason": blocked_reason,
        "dims": {
            "hidden_size": dims["hidden_size"],
            "num_layers": dims["num_layers"],
            "num_heads": dims["num_heads"],
            "ffn_width": dims["ffn_width"],
            "vocab_size": dims["vocab_size"],
        },
        "context": {
            "current": old_context_int,
            "requested": requested_context,
            "changed": context_changed,
            "max_allowed": MAX_CONTEXT_WINDOW,
            "rope_method": rope_method,
            "rope_factor": rope_factor,
        },
        "reasoning": {
            "existing": existing,
            "added": added,
            "changed": bool(changed),
            "modes": modes,
            "default_mode": default_mode,
            "changed_anything": bool(added or changed),
        },
        "graph": _graph_summary(graph),
        "graph_requested": graph_requested,
        "warnings": warnings,
        "notes": [
            "Reasoning modes are stored in config.json (fun_reasoning), "
            "fun_architecture.json and tokenizer_config.json.",
            f"Max context window accepts at most {MAX_CONTEXT_WINDOW:,} tokens (16M).",
            "The raw node graph is validated and persisted with the checkpoint; widths, "
            "norms, activations, skip links, feedback loops, blocks, routers and adapters "
            "are recorded in fun_architecture.json.",
        ],
    }


def _copy_weights(directory: Path, checkpoint: Path) -> int:
    total = 0
    for path in common.weight_files(directory):
        target = checkpoint / path.name
        shutil.copy2(path, target)
        total += target.stat().st_size
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        shutil.copy2(index_path, checkpoint / index_path.name)
    return total


def _write_sidecars(
    directory: Path,
    checkpoint: Path,
    config: Mapping[str, Any],
    report: Mapping[str, Any],
) -> dict[str, Any]:
    reasoning = report["reasoning"]
    context = report["context"]
    graph = report["graph"]
    architecture_doc = {
        "format": "unsloth-fun-architecture-v1",
        "reasoning_modes": list(reasoning["modes"]),
        "default_reasoning_mode": reasoning["default_mode"],
        "max_context_window": context["requested"],
        "rope_scaling": (
            {"type": context["rope_method"], "factor": context["rope_factor"]}
            if context["rope_factor"] > 1.0
            else None
        ),
        "graph": {"nodes": list(graph["nodes"]), "edges": list(graph["edges"])},
    }
    (checkpoint / "fun_architecture.json").write_text(
        json.dumps(architecture_doc, indent=2), encoding="utf-8"
    )

    tokenizer_path = directory / "tokenizer_config.json"
    if tokenizer_path.is_file():
        try:
            tokenizer_config = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tokenizer_config = {}
        if isinstance(tokenizer_config, dict):
            tokenizer_config["reasoning_modes"] = [m["name"] for m in reasoning["modes"]]
            tokenizer_config["default_reasoning_mode"] = reasoning["default_mode"]
            (checkpoint / "tokenizer_config.json").write_text(
                json.dumps(tokenizer_config, indent=2), encoding="utf-8"
            )
    return architecture_doc


def _updated_config(
    config: Mapping[str, Any],
    report: Mapping[str, Any],
) -> dict[str, Any]:
    updated = json.loads(json.dumps(config))
    context = report["context"]
    reasoning = report["reasoning"]
    if context["requested"] is not None and context["changed"]:
        updated["max_position_embeddings"] = int(context["requested"])
        if context["rope_factor"] > 1.0:
            updated["rope_scaling"] = {
                "rope_type": context["rope_method"],
                "type": context["rope_method"],
                "factor": float(context["rope_factor"]),
                "original_max_position_embeddings": int(context["current"] or 0),
            }
        else:
            updated.pop("rope_scaling", None)
    updated["fun_reasoning"] = {
        "modes": list(reasoning["modes"]),
        "default_mode": reasoning["default_mode"],
    }
    if report.get("graph_requested"):
        updated["fun_architecture"] = {
            "format": "unsloth-fun-architecture-v1",
            "graph_nodes": int(report["graph"]["node_count"]),
            "graph_edges": int(report["graph"]["edge_count"]),
            "max_context_window": context["requested"],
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
        raise ValueError(report.get("blocked_reason") or "This architecture plan cannot run.")

    directory = common.source_from_spec(spec)
    config = common.read_config(directory)
    out = Path(output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "checkpoint"
    checkpoint.mkdir(parents=True, exist_ok=True)

    stage("architecture", "Copying checkpoint weights and writing architecture overrides...")
    weight_bytes = _copy_weights(directory, checkpoint)
    updated = _updated_config(config, report)
    common.write_config(checkpoint, updated)
    architecture_doc = _write_sidecars(directory, checkpoint, updated, report)
    common.copy_auxiliary_files(directory, checkpoint)
    # Preserve tokenizer_config.json we just rewrote (copy_auxiliary_files copies the source one).
    original_tokenizer = directory / "tokenizer_config.json"
    if original_tokenizer.is_file():
        try:
            tokenizer_config = json.loads(original_tokenizer.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tokenizer_config = None
        if isinstance(tokenizer_config, dict):
            tokenizer_config["reasoning_modes"] = [m["name"] for m in report["reasoning"]["modes"]]
            tokenizer_config["default_reasoning_mode"] = report["reasoning"]["default_mode"]
            (checkpoint / "tokenizer_config.json").write_text(
                json.dumps(tokenizer_config, indent=2), encoding="utf-8"
            )

    manifest_path = common.write_manifest(
        out,
        "fun.architecture",
        config={
            "max_context_window": report["context"]["requested"],
            "reasoning_modes": [m["name"] for m in report["reasoning"]["modes"]],
            "default_reasoning_mode": report["reasoning"]["default_mode"],
            "graph_nodes": report["graph"]["node_count"],
            "graph_edges": report["graph"]["edge_count"],
        },
        source=directory,
        artifacts={
            "output_dir": str(out),
            "checkpoint": str(checkpoint),
            "weight_bytes": weight_bytes,
            "architecture": "fun_architecture.json",
        },
    )
    stage("completed", "Architecture overrides are ready.", done=1, total=1)
    return {
        "output_dir": str(out),
        "checkpoint": str(checkpoint),
        "manifest_path": manifest_path,
        "weight_bytes": weight_bytes,
        "reasoning_modes": architecture_doc["reasoning_modes"],
        "default_reasoning_mode": architecture_doc["default_reasoning_mode"],
        "max_context_window": report["context"]["requested"],
        "graph": report["graph"],
        "warnings": report["warnings"],
        "plan": report,
    }
