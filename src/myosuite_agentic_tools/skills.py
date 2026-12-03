"""Catalog and loader for vetted MyoSuite operational skills."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from myosuite_agentic_tools.config import AgenticConfig


@dataclass(frozen=True)
class SkillEntry:
    """Metadata for one ``SKILL.md`` procedure.

    Attributes:
        name: Skill slug (directory name).
        description: One-line summary from YAML frontmatter.
        requires: Capability tags needed to execute the skill (e.g. ``("cpu", "mjlab")``).
        path: Absolute path to ``SKILL.md``.
    """

    name: str
    description: str
    requires: tuple[str, ...]
    path: Path

    def evaluate_availability(self, capabilities: Mapping[str, bool]) -> dict[str, Any]:
        """Evaluate whether all required capabilities are satisfied."""
        missing = [req for req in self.requires if not capabilities.get(req, False)]
        return {
            "name": self.name,
            "description": self.description,
            "requires": list(self.requires),
            "available": len(missing) == 0,
            "missing_prerequisites": missing,
            "path": str(self.path),
        }


def default_skills_dir() -> Path:
    """Return the bundled ``skills/`` directory inside the package."""
    return Path(__file__).resolve().parent / "skills"


def parse_frontmatter(markdown: str) -> tuple[dict[str, Any], str]:
    """Parse minimal YAML frontmatter without external dependencies."""
    lines = markdown.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, markdown

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, markdown

    meta: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw in lines[1:end_idx]:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key is not None:
            meta.setdefault(current_list_key, []).append(stripped[2:].strip().strip("\"'"))
            continue
        current_list_key = None
        if ":" not in stripped:
            continue
        key, val = stripped.split(":", 1)
        key = key.strip()
        val = val.strip()
        if not val:
            meta[key] = []
            current_list_key = key
        elif val.startswith("[") and val.endswith("]"):
            items = [
                item.strip().strip("\"'")
                for item in val[1:-1].split(",")
                if item.strip()
            ]
            meta[key] = items
        else:
            meta[key] = val.strip("\"'")

    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


def discover_skills(skills_dir: Path | None = None) -> list[SkillEntry]:
    """Discover all ``SKILL.md`` files under *skills_dir*."""
    root = skills_dir or default_skills_dir()
    if not root.is_dir():
        return []
    entries: list[SkillEntry] = []
    for skill_md in sorted(root.glob("*/SKILL.md")):
        text = skill_md.read_text(encoding="utf-8")
        meta, _ = parse_frontmatter(text)
        name = str(meta.get("name") or skill_md.parent.name)
        description = str(meta.get("description") or "").strip()
        raw_req = meta.get("requires", [])
        requires = (
            tuple(str(r) for r in raw_req)
            if isinstance(raw_req, list)
            else (str(raw_req),)
            if raw_req
            else ()
        )
        entries.append(
            SkillEntry(
                name=name,
                description=description,
                requires=requires,
                path=skill_md.resolve(),
            )
        )
    return entries


def render_skill(
    name: str, config: AgenticConfig, skills_dir: Path | None = None
) -> dict[str, Any]:
    """Load a skill by name and substitute local path placeholders.

    Args:
        name: Skill identifier as returned by :func:`discover_skills`.
        config: Current :class:`AgenticConfig` used for placeholder substitution.
        skills_dir: Optional custom skills root.

    Returns:
        Dict with ``name``, ``description``, ``requires``, ``path``, and ``content``.

    Raises:
        KeyError: If no skill matches *name*.
    """
    entries = {entry.name: entry for entry in discover_skills(skills_dir)}
    if name not in entries:
        available = sorted(entries)
        raise KeyError(f"Unknown skill {name!r}; available skills: {available}")

    entry = entries[name]
    raw = entry.path.read_text(encoding="utf-8")
    replacements = {
        "<MYOSUITE_ROOT>": config.myosuite_root or ".",
        "<MYOSUITE_PYTHON>": config.resolved_python(),
        "<INSTANTHMR_PYTHON>": config.instanthmr_python or "python",
        "<BLENDER_BIN>": config.resolved_blender() or "blender",
    }
    rendered = raw
    for placeholder, target in replacements.items():
        rendered = rendered.replace(placeholder, target)

    return {
        "name": entry.name,
        "description": entry.description,
        "requires": list(entry.requires),
        "path": str(entry.path),
        "content": rendered,
    }
