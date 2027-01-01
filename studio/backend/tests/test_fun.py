# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fun transforms: Moeify, Modify Architecture, Abliterate, Dequantize, Loopify."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402
from safetensors.numpy import load_file, save_file  # noqa: E402

from core.fun import abliterate, architecture, dequantize, loopify, moeify  # noqa: E402
from routes import fun as fun_routes  # noqa: E402


def _tiny_llama(folder: Path, *, layers: int = 4, hidden: int = 8) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["LlamaForCausalLM"],
                "model_type": "llama",
                "hidden_size": hidden,
                "intermediate_size": hidden * 2,
                "num_hidden_layers": layers,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "vocab_size": 32,
                "max_position_embeddings": 2048,
                "rms_norm_eps": 1e-6,
                "torch_dtype": "float16",
            }
        ),
        encoding="utf-8",
    )
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"chat_template": "{{ messages }}", "tokenizer_class": "LlamaTokenizer"}),
        encoding="utf-8",
    )
    rng = np.random.default_rng(7)
    tensors: dict[str, np.ndarray] = {
        "model.embed_tokens.weight": rng.normal(size=(32, hidden)).astype(np.float16),
        "model.norm.weight": np.ones((hidden,), dtype=np.float16),
        "lm_head.weight": rng.normal(size=(32, hidden)).astype(np.float16),
    }
    for index in range(layers):
        prefix = f"model.layers.{index}"
        tensors[f"{prefix}.input_layernorm.weight"] = np.ones((hidden,), dtype=np.float16)
        tensors[f"{prefix}.post_attention_layernorm.weight"] = np.ones(
            (hidden,), dtype=np.float16
        )
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            tensors[f"{prefix}.self_attn.{name}.weight"] = rng.normal(
                size=(hidden, hidden)
            ).astype(np.float16)
        tensors[f"{prefix}.mlp.gate_proj.weight"] = rng.normal(
            size=(hidden * 2, hidden)
        ).astype(np.float16)
        tensors[f"{prefix}.mlp.up_proj.weight"] = rng.normal(
            size=(hidden * 2, hidden)
        ).astype(np.float16)
        tensors[f"{prefix}.mlp.down_proj.weight"] = rng.normal(
            size=(hidden, hidden * 2)
        ).astype(np.float16)
    save_file(tensors, str(folder / "model.safetensors"))
    return folder


def _manifest(out: Path) -> dict:
    return json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))


def test_moeify_turns_dense_llama_into_routed_moe(tmp_path: Path):
    source = _tiny_llama(tmp_path / "base")
    spec = {
        "model": str(source),
        "experts_amount": 4,
        "experts_per_block": 4,
        "top_k": 2,
        "activation_budget_pct": 50,
        "gating_temperature": 0.9,
        "load_balancing_bias": 0.05,
        "top_k_routing": "top_k",
    }
    report = moeify.plan(spec)
    assert report["runnable"] is True
    assert report["moe_architecture"] == "mixtral"
    assert report["moe"]["experts_amount"] == 4
    assert report["moe"]["experts_per_block"] == 4
    assert report["moe"]["top_k"] == 2
    assert report["moe"]["activation_budget_pct"] == 50
    assert report["moe"]["gating_temperature"] == 0.9
    assert report["moe"]["load_balancing_bias"] == 0.05

    out = tmp_path / "moe"
    result = moeify.run(spec, output_dir=str(out))
    checkpoint = Path(result["checkpoint"])
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert config["model_type"] == "mixtral"
    assert config["architectures"] == ["MixtralForCausalLM"]
    assert config["num_local_experts"] == 4
    assert config["num_experts_per_tok"] == 2
    assert config["router_temperature"] == 0.9
    assert config["router_aux_loss_coef"] == 0.05
    assert config["fun_moe"]["top_k_routing"] == "top_k"

    tensors = load_file(str(checkpoint / "model.safetensors"))
    assert "model.layers.0.block_sparse_moe.experts.0.w1.weight" in tensors
    assert "model.layers.3.block_sparse_moe.experts.3.w2.weight" in tensors
    gate = tensors["model.layers.0.block_sparse_moe.gate.weight"]
    assert gate.shape == (4, 8)
    assert not np.any(gate)
    assert "model.layers.0.mlp.gate_proj.weight" not in tensors


def test_moeify_refuses_budget_below_top_k(tmp_path: Path):
    source = _tiny_llama(tmp_path / "base")
    with pytest.raises(ValueError, match="activation budget"):
        moeify.plan(
            {
                "model": str(source),
                "experts_amount": 4,
                "experts_per_block": 4,
                "top_k": 2,
                "activation_budget_pct": 25,
            }
        )


def test_architecture_adds_modes_context_and_graph(tmp_path: Path):
    source = _tiny_llama(tmp_path / "base")
    graph = {
        "nodes": [
            {"id": "in", "type": "input", "label": "Input", "width": 8, "norm": True},
            {
                "id": "mid",
                "type": "intermediate",
                "label": "Intermediate",
                "width": 16,
                "layers": 4,
                "activation": "silu",
            },
            {"id": "router", "type": "router", "label": "Router", "experts": 4, "top_k": 2},
            {"id": "out", "type": "output", "label": "Output", "width": 8},
        ],
        "edges": [
            {"source": "in", "target": "mid", "kind": "forward"},
            {"id": "skip", "source": "in", "target": "router", "kind": "skip"},
            {"source": "mid", "target": "router", "kind": "forward"},
            {"source": "router", "target": "out", "kind": "forward"},
            {"id": "loop", "source": "router", "target": "mid", "kind": "feedback"},
        ],
    }
    spec = {
        "model": str(source),
        "add_reasoning_modes": [
            {"name": "fast", "label": "Fast", "budget": 512},
            {"name": "deep", "label": "Deep", "budget": 8192},
        ],
        "default_reasoning_mode": "deep",
        "max_context_window": 16_000_000,
        "rope_method": "yarn",
        "architecture_graph": graph,
    }
    report = architecture.plan(spec)
    assert report["runnable"] is True
    assert [mode["name"] for mode in report["reasoning"]["added"]] == ["fast", "deep"]
    assert report["context"]["requested"] == 16_000_000
    assert report["graph"]["node_count"] == 4
    assert report["graph"]["skip_edges"] == 1
    assert report["graph"]["feedback_edges"] == 1

    out = tmp_path / "arch"
    result = architecture.run(spec, output_dir=str(out))
    checkpoint = Path(result["checkpoint"])
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert config["max_position_embeddings"] == 16_000_000
    assert config["rope_scaling"]["rope_type"] == "yarn"
    assert config["rope_scaling"]["factor"] == pytest.approx(16_000_000 / 2048, rel=1e-5)
    assert config["fun_reasoning"]["default_mode"] == "deep"
    doc = json.loads((checkpoint / "fun_architecture.json").read_text(encoding="utf-8"))
    assert [m["name"] for m in doc["reasoning_modes"]] == ["fast", "deep"]
    assert len(doc["graph"]["nodes"]) == 4
    tokenizer_config = json.loads(
        (checkpoint / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    assert tokenizer_config["reasoning_modes"] == ["fast", "deep"]
    assert tokenizer_config["default_reasoning_mode"] == "deep"


def test_architecture_rejects_context_over_16m_and_bad_graph(tmp_path: Path):
    source = _tiny_llama(tmp_path / "base")
    with pytest.raises(ValueError, match="16000000|16,000,000|16M"):
        architecture.plan({"model": str(source), "max_context_window": 16_000_001})
    with pytest.raises(ValueError, match="needs at least one output"):
        architecture.plan(
            {
                "model": str(source),
                "architecture_graph": {
                    "nodes": [{"id": "in", "type": "input"}],
                    "edges": [],
                },
            }
        )


def test_architecture_change_reasoning_modes_replaces_existing(tmp_path: Path):
    source = _tiny_llama(tmp_path / "base")
    first = tmp_path / "first"
    architecture.run(
        {
            "model": str(source),
            "add_reasoning_modes": [{"name": "existing", "label": "Existing"}],
        },
        output_dir=str(first),
    )
    changed = architecture.plan(
        {
            "model": str(first / "checkpoint"),
            "change_reasoning_modes": [{"name": "replacement", "label": "Replacement"}],
        }
    )
    assert [m["name"] for m in changed["reasoning"]["modes"]] == ["replacement"]
    assert changed["reasoning"]["changed"] is True


def test_abliterate_projects_out_the_refusal_direction(tmp_path: Path):
    source = _tiny_llama(tmp_path / "base")
    direction = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    base = load_file(str(source / "model.safetensors"))
    spec = {
        "model": str(source),
        "method": "orthogonalize",
        "strength": 1.0,
        "layers": "all",
        "direction": direction,
    }
    report = abliterate.plan(spec)
    assert report["runnable"] is True
    assert report["direction_source"] == "provided"
    assert report["target_tensors"] == 8

    out = tmp_path / "abl"
    result = abliterate.run(spec, output_dir=str(out))
    checkpoint = Path(result["checkpoint"])
    tensors = load_file(str(checkpoint / "model.safetensors"))
    key = "model.layers.0.self_attn.o_proj.weight"
    original = base[key].astype(np.float32)
    edited = tensors[key].astype(np.float32)
    assert abs(float(edited[0, 0])) < 1e-3
    assert np.allclose(edited[1:, :], original[1:, :], atol=1e-3)
    assert key in json.loads((checkpoint / "fun_abliteration.json").read_text())["target_keys"]


def test_abliterate_norm_preserve_keeps_row_norms(tmp_path: Path):
    source = _tiny_llama(tmp_path / "base")
    base = load_file(str(source / "model.safetensors"))
    out = tmp_path / "abl-norm"
    abliterate.run(
        {
            "model": str(source),
            "method": "norm_preserve",
            "strength": 0.5,
            "layer_start": 1,
            "layer_end": 1,
            "direction": [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        output_dir=str(out),
    )
    tensors = load_file(str(out / "checkpoint" / "model.safetensors"))
    key = "model.layers.1.mlp.down_proj.weight"
    before = np.linalg.norm(base[key].astype(np.float32), axis=1)
    after = np.linalg.norm(tensors[key].astype(np.float32), axis=1)
    assert np.allclose(before, after, rtol=1e-2, atol=1e-2)
    # Untouched layer stays exact.
    other = "model.layers.0.mlp.down_proj.weight"
    assert np.allclose(base[other], tensors[other])


def test_abliterate_without_direction_blocks_without_torch(tmp_path: Path):
    from core.advanced import tensor_io

    if tensor_io.torch_module() is not None:
        pytest.skip("torch is present so prompt direction is available")
    source = _tiny_llama(tmp_path / "base")
    report = abliterate.plan({"model": str(source)})
    assert report["runnable"] is False
    assert "direction" in report["blocked_reason"]


def test_dequantize_int8_weights_removes_scale_sidecars(tmp_path: Path):
    source = _tiny_llama(tmp_path / "quant")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "compressed-tensors"}
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors = load_file(str(source / "model.safetensors"))
    weight = np.array([[1, -2], [3, -4]], dtype=np.int8)
    tensors["model.layers.0.mlp.down_proj.weight"] = weight
    tensors["model.layers.0.mlp.down_proj.weight_scale"] = np.array([0.5], dtype=np.float32)
    save_file(tensors, str(source / "model.safetensors"))

    report = dequantize.plan({"model": str(source), "target_dtype": "fp16"})
    assert report["runnable"] is True
    assert report["format"] == "int8"
    assert report["quantized_tensors"] == 1

    out = tmp_path / "dq"
    dequantize.run({"model": str(source), "target_dtype": "fp16"}, output_dir=str(out))
    checkpoint = out / "checkpoint"
    dense = load_file(str(checkpoint / "model.safetensors"))
    key = "model.layers.0.mlp.down_proj.weight"
    assert dense[key].dtype == np.float16
    assert np.allclose(dense[key].astype(np.float32), weight.astype(np.float32) * 0.5)
    assert key + "_scale" not in dense
    assert "quantization_config" not in json.loads(
        (checkpoint / "config.json").read_text(encoding="utf-8")
    )


def test_dequantize_refuses_4bit_checkpoint(tmp_path: Path):
    source = _tiny_llama(tmp_path / "bnb")
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors = load_file(str(source / "model.safetensors"))
    tensors["model.layers.0.mlp.down_proj.weight.quant_state"] = np.zeros((2,), dtype=np.uint8)
    save_file(tensors, str(source / "model.safetensors"))
    report = dequantize.plan({"model": str(source)})
    assert report["runnable"] is False
    assert report["format"] == "bnb_4bit"
    assert "4-bit" in report["blocked_reason"]


def test_loopify_shared_core_plan_and_run(tmp_path: Path):
    source = _tiny_llama(tmp_path / "base", layers=4)
    spec = {
        "model": str(source),
        "loops": 3,
        "prelude_layers": 1,
        "coda_layers": 1,
        "shared_core": True,
        "exit_gate": True,
        "cross_token_state_carry": True,
    }
    report = loopify.plan(spec)
    assert report["runnable"] is True
    assert report["layers"]["prelude"] == 1
    assert report["layers"]["core"] == 2
    assert report["layers"]["coda"] == 1
    assert report["layers"]["stored_layers"] == 4
    assert report["loop"]["loops"] == 3
    assert report["loop"]["options"] == [1, 2, 3, 4]
    assert report["loop"]["mode"] == "shared_core"
    assert report["loop"]["exit_gate"] is True
    assert report["loop"]["cross_token_state_carry"] is True

    out = tmp_path / "loop"
    result = loopify.run(spec, output_dir=str(out))
    checkpoint = Path(result["checkpoint"])
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert config["num_hidden_layers"] == 4
    loop = config["fun_loop"]
    assert loop["format"] == "unsloth-fun-loop-v1"
    assert loop["loops"] == 3
    assert loop["options"] == [1, 2, 3, 4]
    assert loop["shared_core"] is True
    assert loop["loop_layer_start"] == 1
    assert loop["loop_layer_end"] == 2
    assert loop["exit_gate"] is True
    assert loop["cross_token_state_carry"] is True
    loop_config = json.loads((checkpoint / "loop_config.json").read_text(encoding="utf-8"))
    assert loop_config["prelude_indices"] == [0]
    assert loop_config["core_indices"] == [1, 2]
    assert loop_config["coda_indices"] == [3]
    tensors = load_file(str(checkpoint / "model.safetensors"))
    assert "fun_loop.exit_gate.weight" in tensors
    assert tensors["fun_loop.exit_gate.weight"].shape == (1, 8)
    assert "fun_loop.exit_gate.bias" in tensors
    assert "model.layers.3.mlp.down_proj.weight" in tensors

    support = loopify.loop_support(str(checkpoint))
    assert support["supported"] is True
    assert support["options"] == [1, 2, 3, 4]
    assert support["configured_amount"] == 3
    assert support["exit_gate"] is True
    assert loopify.is_loop_supported(str(checkpoint)) is True
    assert loopify.is_loop_supported(str(source)) is False


def test_loopify_block_stack_materialises_repeated_core(tmp_path: Path):
    source = _tiny_llama(tmp_path / "base", layers=4)
    spec = {
        "model": str(source),
        "loops": 2,
        "prelude_layers": 1,
        "coda_layers": 1,
        "mode": "block_stack",
    }
    report = loopify.plan(spec)
    assert report["loop"]["shared_core"] is False
    assert report["loop"]["mode"] == "block_stack"
    # prelude(1) + core(2)*2 + coda(1) = 6 stored layers
    assert report["layers"]["stored_layers"] == 6
    assert report["layers"]["layer_map"] == [0, 1, 2, 1, 2, 3]

    out = tmp_path / "loop-stack"
    loopify.run(spec, output_dir=str(out))
    checkpoint = out / "checkpoint"
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    assert config["num_hidden_layers"] == 6
    tensors = load_file(str(checkpoint / "model.safetensors"))
    assert "model.layers.5.mlp.down_proj.weight" in tensors
    assert "model.layers.6.mlp.down_proj.weight" not in tensors
    assert np.allclose(
        tensors["model.layers.1.self_attn.q_proj.weight"],
        tensors["model.layers.3.self_attn.q_proj.weight"],
    )


def test_loopify_rejects_invalid_split(tmp_path: Path):
    source = _tiny_llama(tmp_path / "base", layers=2)
    with pytest.raises(ValueError, match="at least one core layer"):
        loopify.plan(
            {
                "model": str(source),
                "prelude_layers": 1,
                "coda_layers": 1,
            }
        )


@pytest.fixture()
def client() -> TestClient:
    app = fastapi.FastAPI()
    app.include_router(fun_routes.router, prefix="/api/fun")
    app.dependency_overrides[fun_routes.get_current_subject] = lambda: "tester"
    return TestClient(app)


def test_fun_capabilities_and_validation(client: TestClient):
    response = client.get("/api/fun/capabilities")
    assert response.status_code == 200
    body = response.json()
    ids = {item["id"] for item in body["features"]}
    assert {"scaler", "merge", "moeify", "architecture", "abliterate", "dequantize", "loopify"} <= ids
    assert body["loop_amount_options"] == [1, 2, 3, 4]

    over = client.post(
        "/api/fun/architecture/plan",
        json={"model": "missing-model", "max_context_window": 16_000_001},
    )
    assert over.status_code == 422


def test_fun_loopify_run_route_and_support_endpoint(client: TestClient, tmp_path: Path):
    source = _tiny_llama(tmp_path / "base", layers=4)
    out = tmp_path / "route-loop"
    response = client.post(
        "/api/fun/loopify/run",
        json={
            "model": str(source),
            "loops": 2,
            "prelude_layers": 1,
            "coda_layers": 1,
            "exit_gate": False,
            "output_dir": str(out),
        },
    )
    assert response.status_code == 200
    job_id = response.json()["job_id"]
    job = None
    for _ in range(100):
        poll = client.get(f"/api/fun/jobs/{job_id}")
        assert poll.status_code == 200
        job = poll.json()
        if job["status"] != "running":
            break
        time.sleep(0.05)
    assert job is not None and job["status"] == "completed", job
    assert job["result"]["checkpoint"].endswith("checkpoint")

    support = client.get(
        "/api/fun/loopify/support", params={"model": str(out / "checkpoint")}
    )
    assert support.status_code == 200
    data = support.json()
    assert data["supported"] is True
    assert data["options"] == [1, 2, 3, 4]
    assert data["configured_amount"] == 2

    jobs = client.get("/api/fun/jobs")
    assert jobs.status_code == 200
    assert any(item["job_id"] == job_id for item in jobs.json()["jobs"])


def test_fun_plan_route_reports_blocked_reason(client: TestClient, tmp_path: Path):
    source = _tiny_llama(tmp_path / "base")
    response = client.post(
        "/api/fun/abliterate/plan", json={"model": str(source)}
    )
    assert response.status_code == 200
    body = response.json()
    # Without torch+transformers (or a supplied direction) the plan is blocked but readable.
    assert "runnable" in body and "blocked_reason" in body
