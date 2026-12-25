"""Unit tests for configuration management and bundled SKILL.md discovery."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from myosuite_agentic_tools.config import (
    AgenticConfig,
    discover_myosuite_root,
    load_config,
    save_config_updates,
)
from myosuite_agentic_tools.runner import ProbeRunner
from myosuite_agentic_tools.skills import (
    discover_skills,
    parse_frontmatter,
    render_skill,
)


def test_parse_frontmatter_inline_and_block_lists() -> None:
    doc = """---
name: demo-skill
description: Short summary.
requires: [cpu, mjlab]
---

# Body
Hello <MYOSUITE_ROOT>
"""
    meta, body = parse_frontmatter(doc)
    assert meta["name"] == "demo-skill"
    assert meta["description"] == "Short summary."
    assert meta["requires"] == ["cpu", "mjlab"]
    assert body.startswith("# Body")


def test_bundled_skills_have_valid_metadata_and_placeholders() -> None:
    skills = discover_skills()
    names = {s.name for s in skills}
    expected = {
        "environment-setup",
        "anatomy-and-pathology",
        "author-paired-task",
        "video-to-mimic-retargeting",
        "biomechanical-analysis",
        "train-eval-and-parity",
        "blender-muscle-rendering",
    }
    assert expected.issubset(names)
    for entry in skills:
        assert entry.description
        text = entry.path.read_text(encoding="utf-8")
        assert "gym.make(" not in text


def test_skill_availability_and_placeholder_rendering(tmp_path: Path) -> None:
    fake_root = tmp_path / "myosuite_repo"
    (fake_root / "myosuite").mkdir(parents=True)
    (fake_root / "myosuite" / "__init__.py").write_text("", encoding="utf-8")
    (fake_root / "pyproject.toml").write_text("[project]\nname='MyoSuite'\n", encoding="utf-8")

    cfg_file = tmp_path / "config.json"
    cfg = save_config_updates(
        {"myosuite_root": str(fake_root), "myosuite_python": sys.executable},
        config_path=cfg_file,
    )
    assert Path(cfg.myosuite_root or "") == fake_root.resolve()

    rendered = render_skill("anatomy-and-pathology", cfg)
    assert str(fake_root.resolve()) in rendered["content"]
    assert "<MYOSUITE_ROOT>" not in rendered["content"]

    skills = {s.name: s for s in discover_skills()}
    avail = skills["blender-muscle-rendering"].evaluate_availability(
        {"cpu": True, "checkout": True, "blender": False}
    )
    assert avail["available"] is False
    assert avail["missing_prerequisites"] == ["blender"]


def test_config_stores_absolute_executable_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exe = tmp_path / "venv" / "python.exe"
    exe.parent.mkdir()
    exe.write_bytes(b"")
    exe.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    keys = ("myosuite_python", "instanthmr_python", "blender_bin")
    for name in ("MYOSUITE_PYTHON", "INSTANTHMR_PYTHON", "BLENDER_BIN"):
        monkeypatch.delenv(name, raising=False)

    cfg = save_config_updates(
        dict.fromkeys(keys, os.path.join("venv", "python.exe")), config_path=tmp_path / "c.json"
    )

    for key in keys:
        stored = getattr(cfg, key)
        assert os.path.isabs(stored)
        assert os.path.samefile(stored, exe)


def test_config_keeps_the_venv_python_of_a_home_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = tmp_path / "venv" / "python"
    link.parent.mkdir()
    try:
        link.symlink_to(sys.executable)
    except OSError:
        pytest.skip("symlinks are not permitted")
    monkeypatch.delenv("MYOSUITE_PYTHON", raising=False)
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    cfg = save_config_updates({"myosuite_python": "~/venv/python"}, config_path=tmp_path / "c.json")
    assert cfg.myosuite_python == str(link)


def test_config_validation_rejects_bad_keys_and_paths(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    with pytest.raises(ValueError, match="Unknown config keys"):
        save_config_updates({"bogus_key": "value"}, config_path=cfg_file)

    with pytest.raises(ValueError, match="does not contain myosuite/__init__.py"):
        save_config_updates({"myosuite_root": str(tmp_path)}, config_path=cfg_file)

    loaded = load_config(cfg_file)
    assert loaded.resolved_python() == sys.executable


def test_discover_myosuite_root_walks_upward(tmp_path: Path) -> None:
    repo = tmp_path / "checkout"
    nested = repo / "myosuite" / "envs"
    nested.mkdir(parents=True)
    (repo / "myosuite" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pyproject.toml").write_text("[project]\nname='MyoSuite'\n", encoding="utf-8")
    assert discover_myosuite_root(nested) == repo.resolve()


def test_venvs_of_one_base_python_are_different_interpreters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for link in ("server/python", "server/python3", "other/python"):
        (tmp_path / link).parent.mkdir(exist_ok=True)
        try:
            (tmp_path / link).symlink_to(sys.executable)
        except OSError:
            pytest.skip("symlinks are not permitted")
    monkeypatch.setattr(sys, "executable", str(tmp_path / "server" / "python3"))
    same = AgenticConfig(myosuite_python=str(tmp_path / "server" / "python"))
    other = AgenticConfig(myosuite_python=str(tmp_path / "other" / "python"))
    assert ProbeRunner(same)._same_interpreter()
    assert not ProbeRunner(other)._same_interpreter()
