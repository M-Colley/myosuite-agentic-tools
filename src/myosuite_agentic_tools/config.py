"""Persistent and environment-driven configuration for MyoSuite agentic tools."""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CONFIG_ENV_VAR = "MYOSUITE_AGENTIC_CONFIG"
VALID_CONFIG_KEYS: frozenset[str] = frozenset(
    {"myosuite_root", "myosuite_python", "instanthmr_python", "blender_bin"}
)


@dataclass(frozen=True)
class AgenticConfig:
    """Resolved paths used by skills and runtime MyoSuite probes.

    Attributes:
        myosuite_root: Checkout root containing ``myosuite/`` and ``scripts/``, if any.
        myosuite_python: Python executable used to run MyoSuite probes.
        instanthmr_python: Optional Python executable for ``tools/instanthmr``.
        blender_bin: Optional Blender executable path or command name.
    """

    myosuite_root: str | None = None
    myosuite_python: str | None = None
    instanthmr_python: str | None = None
    blender_bin: str | None = None

    def resolved_python(self) -> str:
        """Return the configured MyoSuite interpreter or the current Python executable."""
        return self.myosuite_python or sys.executable

    def resolved_blender(self) -> str | None:
        """Return an executable Blender path if configured or on ``PATH``."""
        if self.blender_bin:
            found = shutil.which(self.blender_bin)
            if found:
                return found
            candidate = Path(self.blender_bin).expanduser()
            return str(candidate) if candidate.is_file() else None
        return shutil.which("blender")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration with resolved defaults included."""
        data = dataclasses.asdict(self)
        data["effective_python"] = self.resolved_python()
        data["effective_blender"] = self.resolved_blender()
        return data


def default_config_path() -> Path:
    """Return the path of the persistent JSON config file."""
    override = os.environ.get(CONFIG_ENV_VAR)
    if override:
        return Path(override).expanduser().resolve()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "myosuite-agentic" / "config.json"


def discover_myosuite_root(start: Path | None = None) -> Path | None:
    """Walk upward from *start* (default ``Path.cwd()``) looking for a MyoSuite checkout."""
    cur = (start or Path.cwd()).resolve()
    for directory in (cur, *cur.parents):
        if (directory / "myosuite" / "__init__.py").is_file() and (
            directory / "pyproject.toml"
        ).is_file():
            return directory
    return None


def load_config(config_path: Path | None = None) -> AgenticConfig:
    """Load persistent configuration overlaid with environment variables."""
    path = config_path or default_config_path()
    stored: dict[str, Any] = {}
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            stored = {k: v for k, v in raw.items() if k in VALID_CONFIG_KEYS}

    env_map = {
        "myosuite_root": os.environ.get("MYOSUITE_ROOT"),
        "myosuite_python": os.environ.get("MYOSUITE_PYTHON"),
        "instanthmr_python": os.environ.get("INSTANTHMR_PYTHON"),
        "blender_bin": os.environ.get("BLENDER_BIN"),
    }
    merged: dict[str, str | None] = {}
    for key in VALID_CONFIG_KEYS:
        val = env_map.get(key) or stored.get(key)
        merged[key] = str(val) if val else None

    if merged["myosuite_root"] is None:
        discovered = discover_myosuite_root()
        if discovered is not None:
            merged["myosuite_root"] = str(discovered)

    return AgenticConfig(
        myosuite_root=merged["myosuite_root"],
        myosuite_python=merged["myosuite_python"],
        instanthmr_python=merged["instanthmr_python"],
        blender_bin=merged["blender_bin"],
    )


def save_config_updates(
    updates: dict[str, str | None], config_path: Path | None = None
) -> AgenticConfig:
    """Validate and persist configuration updates to disk.

    Args:
        updates: Mapping of keys in ``VALID_CONFIG_KEYS`` to paths (or ``None``/``""`` to clear).
        config_path: Optional override for the config file path.

    Returns:
        Reloaded :class:`AgenticConfig`.

    Raises:
        ValueError: If an unknown key is provided or a filesystem path does not exist.
    """
    unknown = set(updates) - VALID_CONFIG_KEYS
    if unknown:
        raise ValueError(
            f"Unknown config keys {sorted(unknown)}; valid keys: {sorted(VALID_CONFIG_KEYS)}"
        )

    path = config_path or default_config_path()
    existing: dict[str, str] = {}
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            existing = {
                k: str(v) for k, v in raw.items() if k in VALID_CONFIG_KEYS and v
            }

    for key, value in updates.items():
        if value is None or value == "":
            existing.pop(key, None)
            continue
        if key == "myosuite_root":
            root = Path(value).expanduser().resolve()
            if not (root / "myosuite" / "__init__.py").is_file():
                raise ValueError(
                    f"myosuite_root {str(root)!r} does not contain myosuite/__init__.py"
                )
            existing[key] = str(root)
        elif key in {"myosuite_python", "instanthmr_python"}:
            # abspath, not resolve(): a venv's python is a symlink to its base interpreter.
            exe = os.path.abspath(shutil.which(value) or Path(value).expanduser())
            if not Path(exe).is_file():
                raise ValueError(f"{key} executable not found: {value!r}")
            existing[key] = exe
        elif key == "blender_bin":
            exe = os.path.abspath(shutil.which(value) or Path(value).expanduser())
            if not Path(exe).is_file():
                raise ValueError(f"blender_bin executable not found: {value!r}")
            existing[key] = exe

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return load_config(path)
