# SPDX-License-Identifier: NRC-3
# Copyright 2026-present the X8 authors. All rights reserved. See /LICENSE-NRC-3.md

"""How much capacity a dataset pays for, and the loaders the Labs stages share.

Auto-scale grows a checkpoint by the size its data justifies; this module holds that
sizing rule, the cheap local-file inspection it reads rows and tokens from, and the
checkpoint/tokenizer loaders, so every stage that needs them agrees on one definition.
Nothing here trains.

The token estimate reads local files only and assumes four characters per token. It
is a sizing heuristic, not a tokenizer count.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Optional

MIN_ADDED_PARAMS = 1_000_000
MAX_ADDED_PARAMS = 700_000_000
_SAMPLE_ROWS = 64
HUB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9._-]+$")


# ---------------------------------------------------------------------------
# Local dataset inspection (planning must stay cheap)
# ---------------------------------------------------------------------------


def _row_text(value: Any) -> str:
    """Best-effort text from one row, without a tokenizer or the datasets package."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in ("text", "content", "document", "raw", "completion", "response", "output"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return candidate
        for key in ("messages", "conversations"):
            candidate = value.get(key)
            if isinstance(candidate, list):
                pieces = []
                for turn in candidate:
                    if isinstance(turn, Mapping):
                        role = str(turn.get("role") or turn.get("from") or "")
                        content = turn.get("content") if "content" in turn else turn.get("value")
                        if isinstance(content, list):
                            content = " ".join(
                                str(part.get("text") or part) if isinstance(part, Mapping) else str(part)
                                for part in content
                            )
                        pieces.append(f"{role}: {content}")
                if pieces:
                    return "\n".join(pieces)
        strings = [item for item in value.values() if isinstance(item, str) and item.strip()]
        if strings:
            return "\n".join(strings)
    return ""


def _sample_jsonl(path: Path) -> tuple[int, int, int, list[str]]:
    rows = 0
    chars = 0
    sampled = 0
    notes: list[str] = []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.strip():
                continue
            rows += 1
            if sampled < _SAMPLE_ROWS:
                try:
                    payload = json.loads(line)
                except ValueError:
                    payload = line
                chars += len(_row_text(payload) or str(payload))
                sampled += 1
    if rows == 0:
        notes.append("The file has no non-empty rows.")
    return rows, chars, sampled, notes


def _sample_json(path: Path) -> tuple[int, int, int, list[str]]:
    if path.stat().st_size > 64 * 1024 * 1024:
        return -1, 0, 0, ["The JSON file is over 64 MB, so rows are estimated from its size."]
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except ValueError:
        return -1, 0, 0, ["The JSON could not be parsed while planning; the run will report the real count."]
    rows = payload if isinstance(payload, list) else payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        return -1, 0, 0, ["The JSON is not a row list; rows are estimated from its size."]
    sample = rows[:_SAMPLE_ROWS]
    chars = sum(len(_row_text(row)) for row in sample)
    return len(rows), chars, len(sample), []


def _sample_parquet(path: Path) -> tuple[int, int, int, list[str]]:
    try:
        import pyarrow.parquet as parquet
    except ImportError:
        return -1, 0, 0, ["pyarrow is not installed, so row counts come from the file size."]
    try:
        handle = parquet.ParquetFile(path)
        rows = int(handle.metadata.num_rows)
        batch = next(handle.iter_batches(batch_size=_SAMPLE_ROWS), None)
    except Exception:  # noqa: BLE001 - a broken parquet is reported by the run, not hidden
        return -1, 0, 0, ["The parquet metadata could not be read; rows are estimated from its size."]
    if batch is None:
        return rows, 0, 0, ["The parquet file has no batches."]
    values = batch.to_pylist()
    chars = sum(len(_row_text(row)) for row in values)
    return rows, chars, len(values), []


def _sample_delimited(path: Path, *, header: bool) -> tuple[int, int, int, list[str]]:
    import csv

    rows = 0
    chars = 0
    sampled = 0
    with path.open("r", encoding="utf-8", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream) if header else None
        if reader is not None:
            for row in reader:
                rows += 1
                if sampled < _SAMPLE_ROWS:
                    chars += len(_row_text(row))
                    sampled += 1
        else:
            for line in stream:
                if not line.strip():
                    continue
                rows += 1
                if sampled < _SAMPLE_ROWS:
                    chars += len(line)
                    sampled += 1
    return rows, chars, sampled, []


def _inspect(entry: Mapping[str, Any]) -> dict[str, Any]:
    if entry.get("repo_id"):
        return {
            "path": "",
            "repo_id": entry["repo_id"],
            "subset": entry.get("subset"),
            "split": entry.get("split"),
            "name": str(entry.get("name") or entry["repo_id"]),
            "text_column": entry.get("text_column"),
            "eval_fraction": float(entry.get("eval_fraction") or 0.0),
            "bytes": 0,
            # Not a measured dataset: the zeroes below are placeholders, not counts.
            # Every surface reads `measured`, so no caller has to re-derive it from
            # a zero that a genuinely empty file could also produce.
            "measured": False,
            "rows": 0,
            "eval_rows": 0,
            "train_rows": 0,
            "tokens_estimate": 0,
            "notes": [
                "A Hub dataset is not downloaded while planning. Its rows, and the growth "
                "they justify, are measured when the run starts."
            ],
        }
    path = Path(str(entry["path"]))
    suffix = path.suffix.lower()
    notes: list[str] = []
    if suffix in (".jsonl", ".json"):
        rows, chars, sampled, notes = (
            _sample_jsonl(path) if suffix == ".jsonl" else _sample_json(path)
        )
    elif suffix == ".parquet":
        rows, chars, sampled, notes = _sample_parquet(path)
    elif suffix == ".csv":
        rows, chars, sampled, notes = _sample_delimited(path, header=True)
    else:
        rows, chars, sampled, notes = _sample_delimited(path, header=False)

    size = path.stat().st_size
    if rows > 0 and sampled > 0:
        tokens = int(round((chars / 4.0) * (rows / sampled)))
    else:
        tokens = int(round(size / 4.0))
        if rows < 0:
            notes.append("Rows and tokens are estimated from the file size; the run reports the real values.")
    tokens = max(1, tokens)
    if rows < 0:
        rows = 0 if size == 0 else -1
    eval_fraction = float(entry.get("eval_fraction") or 0.0)
    eval_rows = int(round(max(0, rows) * eval_fraction)) if rows > 0 else 0
    train_rows = max(0, rows - eval_rows) if rows > 0 else 0
    return {
        "path": str(path),
        "repo_id": None,
        "subset": entry.get("subset"),
        "split": entry.get("split"),
        "name": str(entry.get("name") or path.stem),
        "text_column": entry.get("text_column"),
        "eval_fraction": eval_fraction,
        "bytes": size,
        "measured": True,
        "rows": rows,
        "eval_rows": eval_rows,
        "train_rows": train_rows,
        "tokens_estimate": tokens,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Sizing
# ---------------------------------------------------------------------------


def _clamp_added(value: float) -> int:
    return int(max(MIN_ADDED_PARAMS, min(MAX_ADDED_PARAMS, round(value))))


def _added_from_tokens(tokens: float) -> int:
    """The sizing rule, in parameters.

    ``(1.7 * megatokens + 12) / 10`` megaparameters: 20M tokens asks for 4.6M,
    1B asks for 182M, and the 700M cap is reached around 4.0B tokens. It is a
    heuristic, and the UI labels it as one.
    """
    megatokens = max(0.0, float(tokens)) / 1e6
    return _clamp_added(((1.7 * megatokens + 12.0) / 10.0) * 1e6)


def _added_from_rows(rows: float) -> int:
    """The fallback rule: one million parameters per ten thousand rows."""
    return _clamp_added((max(0.0, float(rows)) / 10_000.0) * 1e6)


def sizing(rows: float = 0, tokens: float = 0) -> dict[str, Any]:
    """The growth a dataset justifies.

    Tokens win when they are known, rows are the fallback, and an empty dataset
    still gets the floor rather than nothing.
    """
    rows = max(0.0, float(rows or 0))
    tokens = max(0.0, float(tokens or 0))
    from_tokens = _added_from_tokens(tokens) if tokens > 0 else None
    from_rows = _added_from_rows(rows) if rows > 0 else None
    if from_tokens is not None:
        chosen, rule = from_tokens, "tokens"
    elif from_rows is not None:
        chosen, rule = from_rows, "rows"
    else:
        chosen, rule = MIN_ADDED_PARAMS, "floor"
    return {
        "rule": rule,
        "rows": int(rows),
        "tokens": int(tokens),
        "added_params": int(chosen),
        "added_label": format_params(chosen),
        "suggested_from_tokens": from_tokens,
        "suggested_from_rows": from_rows,
        "min_added_params": MIN_ADDED_PARAMS,
        "max_added_params": MAX_ADDED_PARAMS,
        "note": (
            "added = clamp(((1.7 * megatokens + 12) / 10) * 1M, 1M, 700M), with a "
            "fallback of 1M per 10k rows. The engine inserts whole blocks, so the real "
            "growth is a multiple of one block."
        ),
    }


def inspect_file(path: str) -> dict[str, Any]:
    """Rows and an estimated token count for one local dataset file."""
    expanded = str(Path(path).expanduser())
    if not Path(expanded).is_file():
        raise ValueError(f"Dataset does not exist: {path}")
    return _inspect(
        {
            "path": expanded,
            "name": Path(expanded).stem,
            "text_column": None,
            "eval_fraction": 0.0,
        }
    )


def format_params(value: float) -> str:
    """A parameter count as a short label: 4.6M, 1.20B."""
    if value >= 1e9:
        return f"{value / 1e9:.2f}B"
    if value >= 1e6:
        return f"{value / 1e6:.1f}M"
    if value >= 1e3:
        return f"{value / 1e3:.1f}K"
    return f"{int(value)}"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def _load_tokenizer(source: str, token: Optional[str]) -> Any:
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(source, token = token)
    except Exception as error:  # noqa: BLE001 - the message is the diagnosis
        raise ValueError(f"Could not load the tokenizer for {source}: {error}") from error
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_model(source: str, token: Optional[str]) -> tuple[Any, str]:
    import torch
    from transformers import AutoModelForCausalLM

    if torch.cuda.is_available():
        dtype = torch.bfloat16 if getattr(torch.cuda, "is_bf16_supported", lambda: False)() else torch.float16
        device = "cuda"
    else:
        dtype = torch.float32
        device = "cpu"
    try:
        model = AutoModelForCausalLM.from_pretrained(
            source,
            torch_dtype = dtype,
            low_cpu_mem_usage = True,
            token = token,
        )
    except Exception as error:  # noqa: BLE001
        raise ValueError(f"Could not load {source}: {error}") from error
    return model, device


def load_cpu_model(source: str, token: Optional[str]) -> tuple[Any, str]:
    """The checkpoint loader the Labs stages share, so they agree on dtype and device."""
    return _load_model(source, token)


def load_tokenizer(source: str, token: Optional[str]) -> Any:
    """The tokenizer loader the Labs stages share."""
    return _load_tokenizer(source, token)
