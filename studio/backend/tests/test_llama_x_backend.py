# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""LLama.X- (llz) as a selectable llama.cpp architecture.

The installer builds llz from the pinned commit with cargo, and the inference backend
launches `llz serve` in place of llama-server. Both are tested with the subprocess and
PATH lookups stubbed, so these run on any host.
"""

from pathlib import Path

import pytest

from core.inference import llama_cpp
from utils import llama_cpp_architectures as arch


def _profile(architecture: str) -> arch.ArchitectureProfile:
    profile = arch._profile(architecture)
    assert profile is not None, architecture
    return profile


def test_llz_profile_is_a_pinned_cargo_build_of_llz():
    profile = _profile("x")
    assert profile.label == "LLama.X- (llz)"
    assert profile.repo == "AtomLOC/LLama.X-"
    assert profile.build == "cargo"
    assert profile.binary == "llz"
    # A full commit SHA, so the archive fetched is exactly the one that was tested.
    assert profile.source_commit and len(profile.source_commit) == 40
    assert profile.kind != "not_ready"


def test_existing_forks_keep_the_cmake_llama_server_build():
    for architecture in ("dory", "bee", "neurall", "ik"):
        profile = _profile(architecture)
        assert profile.build == "cmake", architecture
        assert profile.binary == "llama-server", architecture


def test_messages_name_the_runtime_without_changing_dory_wording():
    assert arch._display_name(_profile("dory")) == "Dory"
    assert arch._display_name(_profile("x")) == "LLama.X-"


def test_cargo_profile_needs_cargo_and_zig(monkeypatch):
    profile = _profile("x")
    monkeypatch.delenv("LLZ_ZIG", raising = False)
    monkeypatch.setattr(arch.shutil, "which", lambda name: None)
    assert arch._source_build_tools(profile) == (False, "cargo (Rust)")

    monkeypatch.setattr(
        arch.shutil, "which", lambda name: "/bin/cargo" if name == "cargo" else None
    )
    assert arch._source_build_tools(profile) == (False, "zig 0.14 or newer")

    monkeypatch.setenv("LLZ_ZIG", "/opt/zig/zig")
    assert arch._source_build_tools(profile) == (True, None)


def test_cmake_profiles_still_check_cmake(monkeypatch):
    monkeypatch.setattr(arch.shutil, "which", lambda name: None)
    assert arch._source_build_tools(_profile("dory")) == (False, "cmake")
    assert arch._source_build_tools() == (False, "cmake")


def test_find_binary_looks_for_the_profile_binary(tmp_path: Path):
    build = tmp_path / "crates" / "llz" / "target" / "release"
    build.mkdir(parents = True)
    (build / "llz.exe" if arch.sys.platform == "win32" else build / "llz").write_bytes(b"")
    found = arch._find_binary(tmp_path, "llz")
    assert found is not None and found.name in ("llz", "llz.exe")
    assert arch._find_binary(tmp_path) is None  # the llama-server default finds nothing here


def test_cargo_build_runs_locked_release_in_the_crate(monkeypatch, tmp_path: Path):
    calls = []
    monkeypatch.setattr(
        arch.shutil, "which", lambda name: "/bin/cargo" if name == "cargo" else None
    )
    monkeypatch.setattr(arch, "_set_job", lambda **fields: None)
    monkeypatch.setattr(arch, "_build_log_path", lambda architecture, step: tmp_path / "log")
    monkeypatch.setattr(
        arch,
        "_run_logged_command",
        lambda command, **kwargs: calls.append((command, kwargs)),
    )
    arch._run_cargo_build(tmp_path, architecture = "x", progress = lambda value: None)
    command, kwargs = calls[0]
    assert command == ["/bin/cargo", "build", "--release", "--locked"]
    assert kwargs["cwd"] == tmp_path / "crates" / "llz"


def test_cargo_build_without_cargo_is_a_clear_install_error(monkeypatch, tmp_path: Path):
    monkeypatch.setattr(arch.shutil, "which", lambda name: None)
    with pytest.raises(arch.InstallError, match = "LLama.X- needs Rust"):
        arch._run_cargo_build(tmp_path, architecture = "x", progress = lambda value: None)


def test_llz_is_recognised_by_name_only():
    assert llama_cpp._is_llz_binary(Path("C:/studio/bin/llz.exe"))
    assert llama_cpp._is_llz_binary("/usr/local/bin/llz")
    assert not llama_cpp._is_llz_binary("C:/studio/bin/llama-server.exe")
    assert not llama_cpp._is_llz_binary("C:/studio/bin/llz-helper.exe")


def test_llz_argv_is_rebuilt_from_the_model_port_and_context():
    # The llama-server argv load_model builds, plus the flags its retries append.
    run_cmd = [
        "llama-server",
        "-m",
        "C:/models/tiny.quf",
        "--port",
        "8123",
        "-c",
        "4096",
        "--parallel",
        "1",
        "--flash-attn",
        "on",
        "--fit",
        "off",
        "--api-key-file",
        "C:/auth/key",
    ]
    argv = llama_cpp._llz_serve_argv("C:/llz/llz.exe", run_cmd)
    assert argv == [
        "C:/llz/llz.exe",
        "serve",
        "C:/models/tiny.quf",
        "--host",
        "127.0.0.1",
        "--port",
        "8123",
        "--model-id",
        "tiny",
        "--ctx",
        "4096",
    ]


def test_llz_argv_leaves_context_to_llz_when_llama_server_was_on_auto():
    run_cmd = ["llama-server", "-m", "m.gguf", "--port", "9000", "-c", "0"]
    argv = llama_cpp._llz_serve_argv("llz", run_cmd)
    assert "--ctx" not in argv


def test_llz_argv_needs_a_model_and_a_port():
    with pytest.raises(RuntimeError, match = "needs a model path and a port"):
        llama_cpp._llz_serve_argv("llz", ["llama-server", "--port", "9000"])
    with pytest.raises(RuntimeError, match = "needs a model path and a port"):
        llama_cpp._llz_serve_argv("llz", ["llama-server", "-m", "m.gguf"])


def test_llz_key_goes_in_the_environment_and_stale_keys_are_dropped():
    env = llama_cpp._llz_serve_env({"PATH": "x"}, "generated-key")
    assert env == {"PATH": "x", "LLZ_API_KEY": "generated-key"}

    inherited = {"PATH": "x", "LLZ_API_KEY": "from-the-shell"}
    assert "LLZ_API_KEY" not in llama_cpp._llz_serve_env(inherited, None)
    assert inherited["LLZ_API_KEY"] == "from-the-shell"  # the caller's dict is not mutated


def test_the_resolver_runs_the_llz_the_install_recorded(monkeypatch, tmp_path: Path):
    # Found through the install record, not the llama-server layout scan. The scan works on
    # Path objects, so this is the test that catches a plain string being passed in.
    binary = tmp_path / "bin" / ("llz.exe" if arch.sys.platform == "win32" else "llz")
    binary.parent.mkdir(parents = True)
    binary.write_bytes(b"")
    binary.chmod(0o755)
    monkeypatch.delenv("LLAMA_SERVER_PATH", raising = False)
    monkeypatch.delenv("UNSLOTH_LLAMA_CPP_PATH", raising = False)
    monkeypatch.setattr(arch, "active_architecture_id", lambda: "x")
    monkeypatch.setattr(arch, "active_architecture_directory", lambda: tmp_path)
    monkeypatch.setattr(arch, "installed_binary", lambda architecture: binary)
    assert llama_cpp.LlamaCppBackend._find_llama_server_binary() == str(binary)


def test_no_install_record_means_no_llz_binary(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    assert arch.installed_binary("x") is None


def test_cargo_source_root_is_the_directory_above_the_llz_crate(tmp_path: Path):
    # A GitHub archive unpacks into one top directory; the crate sits two levels down.
    root = tmp_path / "LLama.X--44437e6"
    (root / "crates" / "llz").mkdir(parents = True)
    (root / "crates" / "llz" / "Cargo.toml").write_text('[package]\nname = "llz"\n')
    (root / "kernels").mkdir()
    assert arch._source_root(tmp_path, "cargo") == root


def test_cargo_source_without_the_crate_is_refused(tmp_path: Path):
    (tmp_path / "other").mkdir()
    with pytest.raises(arch.InstallError, match = "no crates/llz/Cargo.toml"):
        arch._source_root(tmp_path, "cargo")
