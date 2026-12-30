# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unit tests for the advanced training mechanics (no GPU required)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from core.advanced import blending, curriculum, eval_harness, layer_lr, qat


def test_qat_int4_bounds_error_and_shape():
    rng = np.random.default_rng(0)
    weights = rng.normal(0, 0.02, size=(64, 128)).astype(np.float32)
    cfg = qat.validate_qat_config({"format": "int4", "group_size": 64})
    quantized = qat.fake_quantize(weights, cfg)
    assert quantized.shape == weights.shape
    assert quantized.dtype == np.float32
    # Per-group absmax / 7 scaling means no value may exceed ~the group max.
    assert np.abs(quantized).max() <= np.abs(weights).max() + 1e-5
    error = qat.quantization_error(weights, cfg)
    assert 0 < error["mean_rel_error"] < 0.2


def test_qat_nvfp4_uses_e2m1_grid_and_validates():
    values = np.array([[-7.0, -3.1, -0.2, 0.0, 0.24, 2.9, 9.0]], dtype=np.float32)
    cfg = qat.validate_qat_config({"format": "nvfp4", "group_size": 16})
    quantized = qat.fake_quantize(values, cfg)
    # E2M1 magnitudes cap at 6, and a single FP32 tensor scale lets that grid
    # cover the largest weight in the tensor.
    assert np.abs(quantized).max() <= np.abs(values).max() + 1e-4
    assert np.abs(quantized).max() > 6.0  # the tensor scale is doing its job
    assert quantized[0, 3] == 0.0
    with pytest.raises(ValueError):
        qat.validate_qat_config({"format": "int7"})
    with pytest.raises(ValueError):
        qat.validate_qat_config({"format": "int4", "group_size": 100})


QAT_BIT_WIDTHS = {"int1": 1, "int2": 2, "int3": 3, "int4": 4, "int5": 5, "int6": 6, "int8": 8}


def test_qat_integer_widths_validate_and_allow_only_2n_codes_per_group():
    rng = np.random.default_rng(3)
    weights = rng.normal(0, 0.02, size=(4, 300)).astype(np.float32)  # 1200 % 128 != 0
    for fmt, bits in QAT_BIT_WIDTHS.items():
        cfg = qat.validate_qat_config({"format": fmt, "group_size": 128})
        flat = np.asarray(qat.fake_quantize(weights, cfg)).reshape(-1)
        assert flat.shape == (weights.size,)
        for start in range(0, flat.size, 128):
            assert len(np.unique(flat[start : start + 128])) <= 2**bits, fmt


def test_qat_error_falls_as_bit_width_rises():
    rng = np.random.default_rng(4)
    weights = rng.normal(0, 1.0, size=(256, 128)).astype(np.float32)
    errors = [
        qat.quantization_error(weights, {"format": fmt, "group_size": 128})["mean_rel_error"]
        for fmt in QAT_BIT_WIDTHS
    ]
    assert all(more < fewer for fewer, more in zip(errors, errors[1:])), errors


def test_qat_int1_is_sign_times_group_mean_abs_and_ignores_padding():
    # Group 1 mean |w| = 1.25. Group 2 has two real values, so its mean is 2.0, not 1.0:
    # the zero padding must not dilute the scale.
    # Group size 4 is below the API's list, so the config is built directly to keep the arithmetic small.
    values = np.array([[1.0, -3.0, 0.5, -0.5, 2.0, -2.0]], dtype=np.float32)
    cfg = qat.QatConfig(format="int1", group_size=4)
    quantized = np.asarray(qat.fake_quantize(values, cfg))
    np.testing.assert_allclose(quantized, [[1.25, -1.25, 1.25, -1.25, 2.0, -2.0]])
    zeros = np.zeros((1, 4), dtype=np.float32)
    assert not np.any(np.asarray(qat.fake_quantize(zeros, cfg)))


def test_qat_int2_is_four_level_midrise_on_mean_abs_step():
    # mean |w| = 1.0, so the step is 1.0 and the levels are +/-0.5 and +/-1.5.
    values = np.array([[0.5, -0.5, 1.0, -2.0]], dtype=np.float32)
    cfg = qat.QatConfig(format="int2", group_size=4)
    quantized = np.asarray(qat.fake_quantize(values, cfg))
    np.testing.assert_allclose(quantized, [[0.5, -0.5, 1.5, -1.5]])


def test_qat_numpy_and_torch_paths_agree_for_every_format():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(5)
    weights = rng.normal(0, 0.05, size=(37, 91)).astype(np.float32)  # 3367 elements: padded
    for fmt in qat.QAT_FORMATS:
        cfg = qat.validate_qat_config({"format": fmt, "group_size": 64})
        from_numpy = np.asarray(qat.fake_quantize(weights, cfg), dtype=np.float32)
        from_torch = qat.fake_quantize(torch.from_numpy(weights), cfg).numpy()
        np.testing.assert_allclose(from_torch, from_numpy, rtol=1e-5, atol=1e-7, err_msg=fmt)


def test_qat_torch_ste_passes_gradient():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    model = nn.Sequential(nn.Linear(64, 64, bias=False))
    weights = torch.linspace(-0.03, 0.03, 64 * 64).reshape(64, 64).float()
    with torch.no_grad():
        model[0].weight.copy_(weights)
        model[0].weight.requires_grad_(True)
    cfg = qat.validate_qat_config(
        {"enabled": True, "format": "int4", "group_size": 32, "min_numel": 0, "skip": []}
    )
    session = qat.apply_qat(model, cfg)
    assert qat.qat_summary(session)["layers"] == 1
    output = model(torch.ones(2, 64))
    loss = output.square().mean()
    loss.backward()
    assert model[0].weight.grad is not None
    assert torch.isfinite(model[0].weight.grad).all()
    # A zero gradient would mean the STE detached the whole path.
    assert model[0].weight.grad.abs().sum() > 0
    session.remove()
    assert qat.qat_summary(session)["layers"] == 0


def test_curriculum_schedule_and_sampler():
    plan = curriculum.build_curriculum_plan("reasoning:2,code:1", total_steps=9)
    assert plan.cycle_steps == 3
    assert plan.stream_sequence(6) == [
        "reasoning",
        "reasoning",
        "code",
        "reasoning",
        "reasoning",
        "code",
    ]
    assert plan.stage_for_step(8).name == "code"

    sampler = curriculum.CurriculumSampler(
        plan=plan,
        streams={"reasoning": list(range(5)), "code": list(range(5, 8))},
        batch_size=2,
        seed=7,
    )
    first = sampler.batch_for_step(0)
    assert len(first) == 2
    assert all(0 <= index < 5 for index in first)
    code_batch = sampler.batch_for_step(2)
    assert all(5 <= index < 8 for index in code_batch)
    with pytest.raises(ValueError):
        curriculum.parse_cadence("reasoning:0")


def test_layer_lr_zones_and_groups():
    assert layer_lr.zone_for_layer(0, 12) == "early"
    assert layer_lr.zone_for_layer(6, 12) == "middle"
    assert layer_lr.zone_for_layer(11, 12) == "late"
    assert layer_lr.classify_param_zone("model.lm_head.weight") == "head"
    assert layer_lr.classify_param_zone("model.embed_tokens.weight") == "embedding"
    assert layer_lr.classify_param_zone("base_model.model.layers.4.self_attn.q_proj.lora_A.weight") == "adapter"

    config = layer_lr.validate_layer_lr_config(
        2e-4,
        {"zone_multipliers": {"early": 0.25, "head": 2.0}},
    )

    class Param:
        requires_grad = True

    named = [
        ("model.embed_tokens.weight", Param()),
        ("model.layers.1.self_attn.q_proj.weight", Param()),
        ("model.layers.7.mlp.down_proj.weight", Param()),
        ("model.layers.11.mlp.down_proj.weight", Param()),
        ("model.lm_head.weight", Param()),
    ]
    groups = layer_lr.build_param_groups(named, config, num_layers=12)
    by_zone = {group["zone"]: group for group in groups}
    assert by_zone["embedding"]["lr"] == pytest.approx(2e-4 * 0.25)
    assert by_zone["early"]["lr"] == pytest.approx(2e-4 * 0.25)
    assert by_zone["head"]["lr"] == pytest.approx(2e-4 * 2.0)
    assert sum(group["param_count"] for group in groups) == 5


def test_blending_plan_and_smooth_schedule():
    plan = blending.validate_blend_slots(
        [{"name": "reasoning", "ratio": 60}, {"name": "code", "ratio": 40}],
        batch_size=10,
    )
    assert plan.ratios["reasoning"] == pytest.approx(0.6)
    layout = plan.batch_layout()
    assert layout.count("reasoning") == 6
    assert layout.count("code") == 4
    # Smooth round-robin must not put all of a stream at the front.
    assert layout.index("code") < 3
    assert blending.smooth_round_robin(["a", "b"], [0.9, 0.1], 10).count("b") == 1

    sampler = blending.BlendedSampler(
        plan=plan,
        streams={"reasoning": list(range(20)), "code": list(range(20, 30))},
        seed=3,
    )
    batch = sampler.next_batch()
    assert len(batch) == 10
    assert len({sample for sample in batch}) == 10
    with pytest.raises(ValueError):
        blending.validate_blend_slots([{"name": "a", "ratio": 0}], batch_size=2)


def test_eval_deltas_and_report():
    comparison = eval_harness.compute_deltas(
        {"mmlu": 0.60, "gsm8k": 0.40, "ifeval": 0.5},
        {"mmlu": 0.62, "gsm8k": 0.35, "ifeval": 0.505},
    )
    assert comparison["verdict"] == "regressed"
    assert "gsm8k" in comparison["regressions"]
    by_suite = {entry["suite"]: entry for entry in comparison["entries"]}
    assert by_suite["mmlu"]["status"] == "improved"
    assert by_suite["ifeval"]["status"] == "flat"

    report = {
        "run_name": "demo",
        "comparison": comparison,
        "warnings": ["limited"],
        "errors": [],
    }
    markdown = eval_harness.render_markdown_report(report)
    assert "MMLU" in markdown
    assert "regressed" in markdown

    plan = eval_harness.build_eval_plan(
        ["mmlu", "gsm8k"], baseline_model="base", candidate_model="run"
    )
    assert plan.suites == ("mmlu", "gsm8k")
    with pytest.raises(ValueError):
        eval_harness.build_eval_plan([], baseline_model="a", candidate_model="b")
    with pytest.raises(ValueError):
        eval_harness.build_eval_plan(
            ["custom"], baseline_model="a", candidate_model="b"
        )


def test_eval_command_includes_limit():
    command = eval_harness.build_lm_eval_command("gsm8k", "org/model", limit=10, batch_size=4)
    assert command[:4] == ["lm_eval", "--model", "hf", "--model_args"]
    assert command[4] == "pretrained=org/model"
    assert "--limit" in command and "10" in command


# ---------------------------------------------------------------------------
# Installing the harness from Studio
# ---------------------------------------------------------------------------


def test_the_install_plan_targets_the_interpreters_own_pip():
    """The hint says pip; the command must name this interpreter or it lands elsewhere."""
    plan = eval_harness.install_plan()

    assert plan["package"] == "lm-eval"
    if plan["has_pip"]:
        assert plan["command"][:3] == [sys.executable, "-m", "pip"]
    else:
        assert plan["command"][:4] == ["uv", "pip", "install", "--python"]
        assert plan["command"][4] == sys.executable
    assert plan["disabled"] is False


def test_the_installer_refuses_when_an_operator_turned_it_off(monkeypatch):
    monkeypatch.setenv(eval_harness.DISABLE_ENV, "1")

    with pytest.raises(eval_harness.HarnessInstallError) as caught:
        eval_harness.install()

    # Naming the variable is the whole remedy, so the message has to carry it.
    assert eval_harness.DISABLE_ENV in str(caught.value)


def test_a_failed_install_reports_pips_own_reason(monkeypatch):
    monkeypatch.delenv(eval_harness.DISABLE_ENV, raising = False)
    monkeypatch.setattr(
        eval_harness.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0],
            1,
            stdout = "",
            stderr = "ERROR: No matching distribution found for lm-eval",
        ),
    )

    with pytest.raises(eval_harness.HarnessInstallError) as caught:
        eval_harness.install()

    assert "No matching distribution" in str(caught.value)
    assert "exited 1" in str(caught.value)


def test_a_zero_exit_that_installed_nowhere_says_so(monkeypatch):
    """pip exits 0 for an install into a different environment; a green tick would lie."""
    monkeypatch.delenv(eval_harness.DISABLE_ENV, raising = False)
    monkeypatch.setattr(
        eval_harness.subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(
            args[0], 0, stdout = "Successfully installed lm-eval", stderr = ""
        ),
    )
    monkeypatch.setattr(
        eval_harness,
        "harness_available",
        lambda: {
            "available": False,
            "lm_eval_module": False,
            "lm_eval_cli": False,
            "install_hint": "pip install lm-eval",
        },
    )

    result = eval_harness.install()

    assert result["installed"] is True
    assert result["available"] is False
    assert "another environment" in result["note"]
