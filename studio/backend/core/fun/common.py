# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Shared checkpoint plumbing for the Fun transforms.

Only headers are read during planning; writing streams one tensor at a time so
a transform never needs the whole checkpoint resident.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from core.advanced import merge, policy as policy_module, run_manifest, tensor_io

DEFAULT_SHARD_BYTES = 2 * 1024 * 1024 * 1024
LAYER_RE = re.compile(r"^(?P<head>.+?\.layers\.)(?P<index>\d+)(?P<tail>\..+)$")

_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
)


def checkpoint_dir(directory: Path) -> Path:
    candidates = merge._snapshot_dirs(directory)
    return candidates[0] if candidates else directory


def resolve_checkpoint(raw: str, *, label: str = "checkpoint") -> Path:
    """A local snapshot folder for *raw*, downloading a Hub model when needed."""
    text = str(raw or "").strip()
    if not text:
        raise ValueError(f"A {label} is required: a local folder or a Hugging Face repo id.")
    path = Path(text).expanduser()
    if path.is_dir():
        return checkpoint_dir(path)
    repo_id = merge.hf_repo_id(text)
    if repo_id is None:
        raise ValueError(f"No checkpoint folder at {text!r}.")
    try:
        from huggingface_hub import snapshot_download

        downloaded = snapshot_download(
            repo_id=repo_id,
            repo_type="model",
            allow_patterns=(
                "*.json",
                "*.safetensors",
                "*.model",
                "*.txt",
                "*.tiktoken",
                "*.jinja",
            ),
        )
    except Exception as error:  # noqa: BLE001 - surface the Hub's reason in the plan
        raise ValueError(
            f"Could not download the {label} checkpoint {repo_id!r} from Hugging Face: {error}"
        ) from error
    return checkpoint_dir(Path(downloaded))


def source_from_spec(spec: Mapping[str, Any], *, label: str = "checkpoint") -> Path:
    raw = str(spec.get("model") or spec.get("source") or "").strip()
    if not raw:
        raise ValueError(f"A {label} is required: a local folder or a Hugging Face repo id.")
    return resolve_checkpoint(raw, label=label)


def read_config(directory: Path) -> dict[str, Any]:
    path = directory / "config.json"
    if not path.is_file():
        raise ValueError(f"No config.json found in {str(directory)!r}.")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Could not read {path}: {error}") from error
    if not isinstance(config, dict):
        raise ValueError(f"{path} is not a JSON object.")
    return config


def weight_files(directory: Path) -> list[Path]:
    return merge._weight_files(checkpoint_dir(directory))


def close_all(opened: Sequence[Any]) -> None:
    for handle in opened:
        closer = getattr(handle, "__exit__", None)
        if callable(closer):
            try:
                closer(None, None, None)
            except Exception:  # noqa: BLE001 - closing a reader must not fail a plan
                pass


def open_checkpoint(
    directory: Path,
) -> tuple[dict[str, Any], dict[str, tuple[int, ...]], list[Any]]:
    handles: dict[str, Any] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    opened: list[Any] = []
    try:
        for path in weight_files(directory):
            handle = tensor_io.open_file(path)
            opened.append(handle)
            for key in handle.keys():
                handles[key] = handle
                shapes[key] = tensor_io.shape_of(handle, key)
        if not shapes:
            raise ValueError(f"No safetensors weights found in {str(directory)!r}.")
    except BaseException:
        close_all(opened)
        raise
    return handles, shapes, opened


def read_tensor(handles: Mapping[str, Any], key: str):
    return tensor_io.load_tensor(handles[key], key)


def layer_indices(keys: Sequence[str]) -> list[int]:
    found: set[int] = set()
    for key in keys:
        match = LAYER_RE.match(key)
        if match:
            found.add(int(match.group("index")))
    return sorted(found)


def role_name(key: str) -> str:
    match = LAYER_RE.match(key)
    return match.group("tail").lstrip(".") if match else key


def is_llama_layout(shapes: Mapping[str, tuple[int, ...]]) -> bool:
    return any(role_name(key) == "self_attn.q_proj.weight" for key in shapes)


def format_params(value: float) -> str:
    for unit, step in (("B", 1e9), ("M", 1e6)):
        if value >= step:
            return f"{value / step:.2f}{unit}"
    return f"{int(value):,}"


def format_bytes(value: float) -> str:
    step = 1024.0
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < step:
            return f"{value:.1f} {unit}"
        value /= step
    return f"{value:.1f} PiB"


def dtypes_of(handles: Mapping[str, Any], key: str) -> str:
    try:
        return tensor_io.dtype_name(handles[key], key)
    except Exception:  # noqa: BLE001
        return ""


def config_dims(config: Mapping[str, Any]) -> dict[str, Optional[int]]:
    return {
        "hidden_size": merge._first_int(config, merge._HIDDEN_KEYS) or None,
        "num_layers": merge._first_int(config, merge._LAYER_KEYS) or None,
        "num_heads": merge._first_int(config, merge._HEAD_KEYS) or None,
        "ffn_width": merge._first_int(config, merge._FFN_KEYS) or None,
        "vocab_size": merge._first_int(config, merge._VOCAB_KEYS) or None,
    }


def copy_auxiliary_files(source: Path, target: Path) -> None:
    for name in _TOKENIZER_FILES:
        candidate = source / name
        if candidate.is_file():
            try:
                (target / name).write_bytes(candidate.read_bytes())
            except OSError:
                pass


def write_index(checkpoint: Path, weight_map: Mapping[str, str]) -> int:
    total = 0
    for name in set(weight_map.values()):
        path = checkpoint / name
        try:
            total += path.stat().st_size
        except OSError:
            continue
    index = {
        "metadata": {"total_size": total},
        "weight_map": dict(weight_map),
    }
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2), encoding="utf-8"
    )
    return total


class ShardWriter:
    """Stream tensors into bounded shards under ``checkpoint``."""

    def __init__(self, checkpoint: Path, *, budget: int = DEFAULT_SHARD_BYTES):
        self.checkpoint = checkpoint
        self.budget = budget
        self.shard: dict[str, Any] = {}
        self.shard_bytes = 0
        self.shard_index = 1
        self.weight_map: dict[str, str] = {}

    def emit(self, key: str, value) -> None:
        owned = value
        torch = tensor_io.torch_module()
        if torch is not None and isinstance(owned, torch.Tensor):
            owned = owned.clone()
        else:
            try:
                owned = owned.copy()
            except Exception:  # noqa: BLE001
                pass
        size = tensor_io.nbytes(owned)
        if self.shard and self.shard_bytes + size > self.budget:
            self.flush()
        self.shard[key] = owned
        self.shard_bytes += size

    def flush(self) -> None:
        if not self.shard:
            return
        name = f"model-{self.shard_index:05d}.safetensors"
        policy_module.atomic_save_tensors(self.shard, self.checkpoint / name)
        for key in self.shard:
            self.weight_map[key] = name
        self.shard = {}
        self.shard_bytes = 0
        self.shard_index += 1

    def finish(self) -> tuple[int, int]:
        self.flush()
        if self.shard_index == 2 and self.weight_map:
            single = self.checkpoint / "model-00001.safetensors"
            if single.is_file():
                single.replace(self.checkpoint / "model.safetensors")
                self.weight_map = {key: "model.safetensors" for key in self.weight_map}
        total = write_index(self.checkpoint, self.weight_map)
        return total, len(self.weight_map)


def write_config(checkpoint: Path, config: Mapping[str, Any]) -> None:
    (checkpoint / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def write_manifest(
    out: Path,
    kind: str,
    *,
    config: Mapping[str, Any],
    source: Path,
    artifacts: Mapping[str, Any],
) -> str:
    manifest = run_manifest.build_manifest(
        kind,
        config=dict(config),
        inputs={"source": run_manifest.checkpoint_digest(str(source))},
        artifacts=dict(artifacts),
    )
    path = run_manifest.write_manifest(out, manifest)
    return str(path)
