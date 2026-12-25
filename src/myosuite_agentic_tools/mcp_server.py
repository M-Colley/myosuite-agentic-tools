"""Zero-dependency Model Context Protocol (MCP) stdio server for MyoSuite."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, BinaryIO

from myosuite_agentic_tools import __version__
from myosuite_agentic_tools.config import (
    AgenticConfig,
    load_config,
    save_config_updates,
)
from myosuite_agentic_tools.runner import ProbeExecutionError, ProbeRunner
from myosuite_agentic_tools.skills import discover_skills, render_skill

SUPPORTED_PROTOCOLS = ("2025-03-26", "2024-11-05")

TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "name": "get_config",
        "description": (
            "Read active paths (myosuite_root, myosuite_python, instanthmr_python, blender_bin)."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "set_config",
        "description": (
            "Persist validated paths for MyoSuite checkout, Python virtualenvs, or Blender."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "myosuite_root": {"type": ["string", "null"]},
                "myosuite_python": {"type": ["string", "null"]},
                "instanthmr_python": {"type": ["string", "null"]},
                "blender_bin": {"type": ["string", "null"]},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "check_environment",
        "description": (
            "Check installed MyoSuite, MuJoCo, mjlab/Warp, biomechanics solvers, "
            "InstantHMR, and Blender."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "list_skills",
        "description": (
            "List vetted MyoSuite operational skills and whether local prerequisites are met."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "read_skill",
        "description": "Fetch a vetted SKILL.md procedure with local path placeholders resolved.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Skill slug from list_skills."},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "inspect_model_anatomy",
        "description": (
            "Inspect exact body, joint (with anchored regex and coupling flags), site, actuator, "
            "resolved peak force, and functional muscle group names for an env_id or recipe."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "env_id": {"type": "string", "description": "Registered MyoSuite env_id."},
                "recipe": {"type": "string", "description": "Registered ModelBuilder recipe name."},
                "list_recipes": {"type": "boolean", "description": "List all recipe names."},
                "query": {"type": "string", "description": "Case-insensitive regex filter."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500, "default": 100},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "search_envs_and_terms",
        "description": (
            "Search registered MyoSuite env_ids, ModelBuilder recipes, and pure MDP terms/wrappers "
            "(obs, reward, action, event, termination, track, multiplayer, feature)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Substring or regex query."},
                "kind": {
                    "type": "string",
                    "enum": [
                        "all",
                        "env",
                        "recipe",
                        "obs",
                        "reward",
                        "action",
                        "event",
                        "termination",
                        "track",
                        "multiplayer",
                        "feature",
                    ],
                },
                "limit": {"type": "integer", "minimum": 1, "maximum": 250, "default": 50},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "validate_env_contract",
        "description": (
            "Verify MyoSuite CPU env contract (float32 unbounded obs, 5-tuple step, seeded reset "
            "determinism, rwd_dict keys, optional parity baseline and mjlab timestep parity)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "env_id": {"type": "string"},
                "steps": {"type": "integer", "minimum": 1, "maximum": 200, "default": 5},
                "seed": {"type": "integer", "default": 42},
                "check_parity_baseline": {"type": "boolean", "default": True},
                "check_mjlab_cfg": {"type": "boolean", "default": False},
            },
            "required": ["env_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "summarize_rollout_biomechanics",
        "description": (
            "Run seeded CPU episode(s) and return solve rate, squared muscle activation, "
            "saturation fraction, wasted antagonist torque, and top co-contracting DOFs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "env_id": {"type": "string"},
                "steps": {"type": "integer", "minimum": 1, "maximum": 1000, "default": 50},
                "episodes": {"type": "integer", "minimum": 1, "maximum": 20, "default": 1},
                "seed": {"type": "integer", "default": 0},
                "policy": {
                    "type": "string",
                    "description": (
                        "'zero', 'random', or checkpoint path. "
                        "Load trusted files only: a checkpoint can run code."
                    ),
                    "default": "zero",
                },
                "features": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Feature specs such as 'sarcopenia' or 'fatigue'.",
                },
                "scales": {
                    "type": "object",
                    "additionalProperties": {"type": "number"},
                },
                "total_mass": {"type": "number"},
            },
            "required": ["env_id"],
            "additionalProperties": False,
        },
    },
]


class McpServer:
    """JSON-RPC 2.0 MCP server exposing MyoSuite skills and runtime introspection tools."""

    def __init__(
        self,
        config_path: Path | None = None,
        skills_dir: Path | None = None,
    ) -> None:
        self.config_path = config_path
        self.skills_dir = skills_dir

    def _config(self) -> AgenticConfig:
        return load_config(self.config_path)

    def _capabilities_snapshot(self, cfg: AgenticConfig) -> dict[str, bool]:
        try:
            env_info = ProbeRunner(cfg, timeout_s=30.0).run("probe_environment")
            caps = env_info.get("capabilities", {})
            return {str(k): bool(v) for k, v in caps.items()}
        except ProbeExecutionError:
            return {
                "checkout": bool(
                    cfg.myosuite_root
                    and (Path(cfg.myosuite_root) / "myosuite" / "__init__.py").is_file()
                ),
                "cpu": False,
                "biomechanics": False,
                "mjlab": False,
                "cuda": False,
                "instanthmr": False,
                "blender": cfg.resolved_blender() is not None,
            }

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Dispatch one MCP tool call and return its structured JSON payload."""
        cfg = self._config()
        if name == "get_config":
            return cfg.to_dict()
        if name == "set_config":
            updated = save_config_updates(arguments, self.config_path)
            return updated.to_dict()
        if name == "check_environment":
            info = ProbeRunner(cfg).run("probe_environment")
            caps = {str(k): bool(v) for k, v in info.get("capabilities", {}).items()}
            info["skills"] = [
                s.evaluate_availability(caps) for s in discover_skills(self.skills_dir)
            ]
            return info
        if name == "list_skills":
            caps = self._capabilities_snapshot(cfg)
            skills = [s.evaluate_availability(caps) for s in discover_skills(self.skills_dir)]
            return {"skills": skills, "capabilities": caps}
        if name == "read_skill":
            return render_skill(str(arguments["name"]), cfg, self.skills_dir)
        if name == "inspect_model_anatomy":
            return ProbeRunner(cfg).run("inspect_anatomy", arguments)
        if name == "search_envs_and_terms":
            return ProbeRunner(cfg).run("search_envs_and_terms", arguments)
        if name == "validate_env_contract":
            return ProbeRunner(cfg).run("validate_env_contract", arguments)
        if name == "summarize_rollout_biomechanics":
            return ProbeRunner(cfg).run("summarize_rollout_biomechanics", arguments)
        raise KeyError(f"Unknown tool: {name!r}")

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request or notification."""
        method = message.get("method")
        msg_id = message.get("id")
        params = message.get("params") or {}

        if msg_id is None:
            return None

        try:
            if method == "initialize":
                requested = str(params.get("protocolVersion") or "")
                version = requested if requested in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[1]
                result: dict[str, Any] = {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}, "resources": {}},
                    "serverInfo": {
                        "name": "myosuite-agentic-tools",
                        "version": __version__,
                    },
                }
                return {"jsonrpc": "2.0", "id": msg_id, "result": result}

            if method == "ping":
                return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"tools": TOOL_DEFINITIONS},
                }

            if method == "tools/call":
                tool_name = str(params.get("name") or "")
                tool_args = dict(params.get("arguments") or {})
                try:
                    payload = self.call_tool(tool_name, tool_args)
                    text = (
                        str(payload["content"])
                        if tool_name == "read_skill" and "content" in payload
                        else json.dumps(payload, indent=2)
                    )
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "content": [{"type": "text", "text": text}],
                            "isError": False,
                        },
                    }
                except Exception as exc:
                    return {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {
                            "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}],
                            "isError": True,
                        },
                    }

            if method == "resources/list":
                resources = [
                    {
                        "uri": f"skill://myosuite/{entry.name}",
                        "name": entry.name,
                        "description": entry.description,
                        "mimeType": "text/markdown",
                    }
                    for entry in discover_skills(self.skills_dir)
                ]
                return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": resources}}

            if method == "resources/read":
                uri = str(params.get("uri") or "")
                prefix = "skill://myosuite/"
                if not uri.startswith(prefix):
                    raise ValueError(f"Unsupported resource URI: {uri!r}")
                skill_name = uri[len(prefix) :]
                rendered = render_skill(skill_name, self._config(), self.skills_dir)
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "text/markdown",
                                "text": rendered["content"],
                            }
                        ]
                    },
                }

            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32603, "message": f"{type(exc).__name__}: {exc}"},
            }


def _read_message(stream: BinaryIO) -> tuple[dict[str, Any] | None, bool]:
    """Read one JSON-RPC message supporting both newline JSON and Content-Length framing."""
    while True:
        line = stream.readline()
        if not line:
            return None, False
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith(b"content-length:"):
            length = int(stripped.split(b":", 1)[1].strip())
            while True:
                hdr = stream.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stream.read(length)
            return json.loads(body.decode("utf-8")), True
        return json.loads(stripped.decode("utf-8")), False


def _write_message(stream: BinaryIO, payload: dict[str, Any], framed: bool) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framed:
        header = f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii")
        stream.write(header + encoded)
    else:
        stream.write(encoded + b"\n")
    stream.flush()


def serve_stdio(server: McpServer | None = None) -> None:
    """Run the MCP JSON-RPC loop while isolating C-level stdout writes onto stderr."""
    srv = server or McpServer()
    stdin = sys.stdin.buffer
    proto_fd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    sys.stdout = sys.stderr
    with os.fdopen(proto_fd, "wb", buffering=0) as proto_out:
        while True:
            msg, framed = _read_message(stdin)
            if msg is None:
                break
            resp = srv.handle_request(msg)
            if resp is not None:
                _write_message(proto_out, resp, framed)


def main() -> None:
    """CLI entry point for ``myosuite-mcp``."""
    serve_stdio()


if __name__ == "__main__":
    main()
