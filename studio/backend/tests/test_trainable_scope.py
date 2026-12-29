# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Which decoder layers and weight tensors a run trains, for every training method.

The pure rules run on (name, size) pairs. The model tests build a two-layer Llama on CPU
and check what actually trains: the requires_grad mask of a full finetune, the modules
PEFT wraps for a LoRA run, and the gradients of one backward pass.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

pytest.importorskip("pydantic")

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from core.training.trainable_scope import (  # noqa: E402
    TRAINABLE_SCOPE_NO_PARAMETERS,
    TrainableScope,
    select_trainable_parameters,
)
from models.training import TrainableScopeConfig  # noqa: E402


LAYER_0_Q = "model.layers.0.self_attn.q_proj"
LAYER_1_Q = "model.layers.1.self_attn.q_proj"
EMBED = "model.embed_tokens"
HEAD = "lm_head"
VISION = "model.vision_tower.encoder.layers.1.mlp.fc1"


def test_an_empty_scope_is_inactive_and_selects_everything():
    assert TrainableScope.from_config(None) is None
    assert TrainableScope.from_config({}) is None
    assert TrainableScope.from_config({"layer_start": None, "max_parameters": None}) is None
    everything = [(EMBED, 1024), (LAYER_0_Q, 256), (HEAD, 1024)]
    assert select_trainable_parameters(everything, TrainableScope()) == {n for n, _ in everything}


def test_a_layer_range_keeps_its_layers_and_freezes_embeddings_and_head():
    scope = TrainableScope.from_config({"layer_start": 1, "layer_end": 1})
    kept = select_trainable_parameters(
        [(EMBED, 1024), (LAYER_0_Q, 256), (LAYER_1_Q, 256), (HEAD, 1024)], scope
    )
    assert kept == {LAYER_1_Q}


def test_an_open_layer_bound_runs_to_the_ends():
    from_second = TrainableScope(layer_start = 1)
    assert not from_second.selects(LAYER_0_Q, 256)
    assert from_second.selects(LAYER_1_Q, 256)
    up_to_first = TrainableScope(layer_end = 0)
    assert up_to_first.selects(LAYER_0_Q, 256)
    assert not up_to_first.selects(LAYER_1_Q, 256)


def test_vision_tower_blocks_are_not_decoder_layers():
    # Numbered like layers, but outside the language stack: a layer range must not claim them.
    scope = TrainableScope(layer_start = 0, layer_end = 5)
    assert not scope.selects(VISION, 512)
    # With no layer range, the size rule alone applies to the tower as to any tensor.
    assert TrainableScope(max_parameters = 1024).selects(VISION, 512)


def test_size_bounds_are_inclusive_element_counts():
    scope = TrainableScope(min_parameters = 100, max_parameters = 1000)
    assert not scope.selects("norm.weight", 99)
    assert scope.selects("norm.weight", 100)
    assert scope.selects("mlp.weight", 1000)
    assert not scope.selects("embed.weight", 1001)


def test_the_request_model_refuses_inverted_ranges_and_negative_values():
    assert TrainableScopeConfig(layer_start = 2, layer_end = 2).layer_end == 2
    with pytest.raises(ValueError, match = "layer_end must be at or after layer_start"):
        TrainableScopeConfig(layer_start = 5, layer_end = 2)
    with pytest.raises(ValueError, match = "max_parameters must be at least min_parameters"):
        TrainableScopeConfig(min_parameters = 10, max_parameters = 9)
    with pytest.raises(ValueError):
        TrainableScopeConfig(layer_start = -1)


torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")


def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        max_position_embeddings = 32,
    )
    return LlamaForCausalLM(config)


def test_a_full_finetune_trains_only_the_selected_layer():
    from core.training.trainable_scope import freeze_outside_scope

    model = _tiny_llama()
    trained = freeze_outside_scope(model, TrainableScope(layer_start = 1, layer_end = 1))

    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(".layers.1." in name for name in trainable)
    assert trained == sum(p.numel() for n, p in model.named_parameters() if n in trainable)

    input_ids = torch.tensor([[1, 2, 3, 4]])
    model(input_ids = input_ids, labels = input_ids).loss.backward()
    with_grad = {name for name, p in model.named_parameters() if p.grad is not None}
    assert with_grad == trainable


def test_a_full_finetune_size_range_trains_small_tensors_only():
    from core.training.trainable_scope import freeze_outside_scope

    model = _tiny_llama()
    # Attention projections are 16x16 = 256 elements; MLP matrices are 32x16 = 512.
    freeze_outside_scope(model, TrainableScope(max_parameters = 256))
    trainable = {name for name, p in model.named_parameters() if p.requires_grad}
    assert f"{LAYER_0_Q}.weight" in trainable
    assert not any("mlp" in name for name in trainable)
    assert "lm_head.weight" not in trainable
    assert "model.embed_tokens.weight" not in trainable


def test_a_scope_that_selects_nothing_is_refused_with_the_reason():
    from core.training.trainable_scope import freeze_outside_scope

    model = _tiny_llama()
    with pytest.raises(ValueError) as caught:
        freeze_outside_scope(model, TrainableScope(layer_start = 7))
    assert str(caught.value) == TRAINABLE_SCOPE_NO_PARAMETERS


def test_lora_adapts_exactly_the_in_scope_linear_modules():
    from core.training.trainable_scope import lora_target_names

    model = _tiny_llama()
    names = lora_target_names(
        model, ["q_proj", "v_proj", "down_proj"], TrainableScope(layer_start = 0, layer_end = 0)
    )
    assert names == [
        "model.layers.0.self_attn.q_proj",
        "model.layers.0.self_attn.v_proj",
        "model.layers.0.mlp.down_proj",
    ]

    wrapped = peft.get_peft_model(model, peft.LoraConfig(r = 4, target_modules = names))
    adapted = {
        name.removesuffix(".lora_A.default.weight")
        for name, _ in wrapped.named_parameters()
        if ".lora_A." in name
    }
    assert adapted == {f"base_model.model.{name}" for name in names}


def test_lora_all_linear_leaves_out_the_output_head():
    from core.training.trainable_scope import lora_target_names

    names = lora_target_names(_tiny_llama(), ["all-linear"], TrainableScope(layer_start = 0))
    assert names and "lm_head" not in names
    assert all(".layers." in name for name in names)


def test_lora_size_range_picks_modules_by_weight_elements():
    from core.training.trainable_scope import lora_target_names

    # q_proj is 16x16 = 256 elements; gate_proj is 32x16 = 512.
    names = lora_target_names(
        _tiny_llama(), ["q_proj", "gate_proj"], TrainableScope(max_parameters = 256)
    )
    assert names == [LAYER_0_Q, LAYER_1_Q]
