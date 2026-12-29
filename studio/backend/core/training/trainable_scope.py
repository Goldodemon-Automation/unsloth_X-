# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which decoder layers and which weight tensors a run trains, for every training method.

Two axes narrow what a method would otherwise train:

- ``layer_start`` / ``layer_end``: a 0-based, inclusive range of decoder layers.
  Embeddings and the output head sit outside every layer, so a set range freezes them.
- ``min_parameters`` / ``max_parameters``: an inclusive range of weight-tensor sizes in
  elements (0.1K = 100, 7B = 7_000_000_000). A full finetune trains a tensor whose
  element count is inside the range. A LoRA run adapts a linear module whose weight
  (``in_features * out_features``) is inside it, so one rule reads the same for both.

A bound left as None is open, and a scope with no bounds is inactive and changes nothing.

Nothing here imports torch. The selection works on (name, size) pairs, which keeps it
testable without a model. The two helpers at the bottom take a loaded model and touch
only the attributes torch and PEFT already expose.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Optional

from core.advanced.layer_lr import layer_index

# A name component containing one of these belongs to a vision or audio tower, whose
# blocks are numbered like decoder layers but are not part of the language stack.
TOWER_MARKERS = ("vision", "visual", "audio", "speech")

TRAINABLE_SCOPE_NO_PARAMETERS = (
    "The layer and size range selects no trainable parameters. Widen the layer range, "
    "or the smallest and largest tensor sizes."
)
TRAINABLE_SCOPE_NO_LORA_TARGETS = (
    "The layer and size range leaves no linear module for LoRA to adapt. Widen the layer "
    "range, the tensor sizes, or the target modules."
)
TRAINABLE_SCOPE_NEEDS_NAMED_TARGETS = (
    "A layer or size range needs target modules by name (for example q_proj), not a regex."
)
TRAINABLE_SCOPE_MODULES_TO_SAVE = (
    "A layer or size range keeps embeddings and the output head frozen, but this run trains "
    "them through modules_to_save (Continued Pretraining's embedding training). Clear one of "
    "the two."
)
TRAINABLE_SCOPE_MLX = (
    "Layer and size ranges are not supported by the Apple MLX trainer yet. Clear the trainable "
    "scope, or train on a CUDA, XPU or CPU device."
)
TRAINABLE_SCOPE_MODEL_FAMILY = (
    "A layer or size range is not supported for diffusion, audio or Whisper runs yet. Clear "
    "the trainable scope for this model."
)

_FIELDS = ("layer_start", "layer_end", "min_parameters", "max_parameters")


def _in_tower(name: str) -> bool:
    return any(marker in part for part in name.split(".") for marker in TOWER_MARKERS)


@dataclass(frozen = True)
class TrainableScope:
    layer_start: Optional[int] = None
    layer_end: Optional[int] = None
    min_parameters: Optional[int] = None
    max_parameters: Optional[int] = None

    @classmethod
    def from_config(cls, value: Any) -> Optional["TrainableScope"]:
        """The active scope a run's config carries, or None when the method's default applies."""
        if value is None:
            return None
        if isinstance(value, TrainableScope):
            scope = value
        elif isinstance(value, Mapping):
            scope = cls(**{field: value.get(field) for field in _FIELDS})
        else:
            raise ValueError(f"trainable_scope must be an object, got {type(value).__name__}.")
        return scope if scope.active else None

    @property
    def active(self) -> bool:
        return any(getattr(self, field) is not None for field in _FIELDS)

    @property
    def restricts_layers(self) -> bool:
        return self.layer_start is not None or self.layer_end is not None

    def selects(self, name: str, elements: int) -> bool:
        """Whether the tensor or linear module ``name`` with ``elements`` weights is in scope."""
        if not self.active:
            return True
        return self._layer_in_range(name) and self._size_in_range(elements)

    def _layer_in_range(self, name: str) -> bool:
        if not self.restricts_layers:
            return True
        if _in_tower(name):
            return False
        index = layer_index(name)
        if index is None:
            return False
        if self.layer_start is not None and index < self.layer_start:
            return False
        return self.layer_end is None or index <= self.layer_end

    def _size_in_range(self, elements: int) -> bool:
        if self.min_parameters is not None and elements < self.min_parameters:
            return False
        return self.max_parameters is None or elements <= self.max_parameters


def select_trainable_parameters(named_sizes: Iterable[tuple[str, int]], scope: TrainableScope) -> set[str]:
    """The names, out of (name, elements) pairs, that the scope keeps trainable."""
    return {name for name, elements in named_sizes if scope.selects(name, elements)}


def freeze_outside_scope(model: Any, scope: TrainableScope) -> int:
    """Make a full finetune train only the in-scope tensors. Returns how many elements train."""
    named = list(model.named_parameters())
    keep = select_trainable_parameters(((name, p.numel()) for name, p in named), scope)
    if not keep:
        raise ValueError(TRAINABLE_SCOPE_NO_PARAMETERS)
    for name, parameter in named:
        parameter.requires_grad_(name in keep)
    # A frozen input embedding cuts the graph under gradient checkpointing, so the layers
    # would get no gradient. transformers registers a hook that keeps the input differentiable.
    embedding = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    embedding_params = list(embedding.parameters()) if embedding is not None else []
    if embedding_params and not any(p.requires_grad for p in embedding_params):
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return sum(p.numel() for name, p in named if name in keep)


def lora_target_names(model: Any, leaves: Iterable[str], scope: TrainableScope) -> list[str]:
    """Full names of the linear modules a LoRA run adapts: the target leaves, kept to the scope.

    Returned as full names so PEFT matches exactly these modules, with no layer filter to
    combine. ``all-linear`` means every linear module except the output head, as in PEFT.
    """
    targets = [leaf for leaf in leaves if isinstance(leaf, str)]
    every_linear = "all-linear" in targets
    kept: list[str] = []
    for name, module in model.named_modules():
        in_features = getattr(module, "in_features", None)
        out_features = getattr(module, "out_features", None)
        if not name or not isinstance(in_features, int) or not isinstance(out_features, int):
            continue
        if every_linear:
            if name.rsplit(".", 1)[-1] == "lm_head":
                continue
        elif not any(name == target or name.endswith("." + target) for target in targets):
            continue
        if scope.selects(name, in_features * out_features):
            kept.append(name)
    if not kept:
        raise ValueError(TRAINABLE_SCOPE_NO_LORA_TARGETS)
    return kept
