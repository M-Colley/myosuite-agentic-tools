"""Tests for the JSON-RPC 2.0 MCP server and stdio wire framing."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from myosuite_agentic_tools import probes, runner
from myosuite_agentic_tools.config import AgenticConfig
from myosuite_agentic_tools.mcp_server import McpServer


def test_in_memory_jsonrpc_lifecycle(tmp_path: Path) -> None:
    srv = McpServer(config_path=tmp_path / "cfg.json")

    init = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
    )
    assert init is not None
    assert init["result"]["protocolVersion"] == "2024-11-05"
    assert "tools" in init["result"]["capabilities"]

    notif = srv.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif is None

    tools_resp = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools_resp is not None
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert {
        "get_config",
        "set_config",
        "check_environment",
        "list_skills",
        "read_skill",
        "inspect_model_anatomy",
        "search_envs_and_terms",
        "validate_env_contract",
        "summarize_rollout_biomechanics",
    } == tool_names

    res_list = srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
    assert res_list is not None
    uris = {r["uri"] for r in res_list["result"]["resources"]}
    assert "skill://myosuite/author-paired-task" in uris

    res_read = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "resources/read",
            "params": {"uri": "skill://myosuite/author-paired-task"},
        }
    )
    assert res_read is not None
    assert "mujoco_cfg_from_model" in res_read["result"]["contents"][0]["text"]

    bad_call = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "read_skill", "arguments": {"name": "nonexistent"}},
        }
    )
    assert bad_call is not None
    assert bad_call["result"]["isError"] is True


def test_stdio_subprocess_newline_and_content_length_framing(tmp_path: Path) -> None:
    env = dict(os.environ)
    env["MYOSUITE_AGENTIC_CONFIG"] = str(tmp_path / "cfg.json")

    newline_req = json.dumps({"jsonrpc": "2.0", "id": 10, "method": "ping"}).encode("utf-8") + b"\n"
    framed_body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "get_config", "arguments": {}},
        }
    ).encode("utf-8")
    framed_req = f"Content-Length: {len(framed_body)}\r\n\r\n".encode("ascii") + framed_body

    proc = subprocess.run(
        [sys.executable, "-m", "myosuite_agentic_tools.mcp_server"],
        input=newline_req + framed_req,
        capture_output=True,
        env=env,
        timeout=30,
        check=True,
    )
    out = proc.stdout
    first_line, rest = out.split(b"\n", 1)
    assert json.loads(first_line.decode("utf-8")) == {"jsonrpc": "2.0", "id": 10, "result": {}}

    assert rest.startswith(b"Content-Length:")
    _, body = rest.split(b"\r\n\r\n", 1)
    parsed = json.loads(body.decode("utf-8"))
    assert parsed["id"] == 11
    assert parsed["result"]["isError"] is False


def test_probe_subprocess_ignores_packages_next_to_the_server(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A regular install: the package sits in a site-packages with other distributions.
    site = tmp_path / "site-packages"
    package = shutil.copytree(Path(runner.__file__).parent, site / "myosuite_agentic_tools")
    dist = site / "mink-999.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Name: mink\nVersion: 999.0\n", encoding="utf-8")
    monkeypatch.setattr(runner, "__file__", str(package / "runner.py"))
    monkeypatch.setattr(probes, "__file__", str(package / "probes.py"))
    monkeypatch.setattr(runner.ProbeRunner, "_same_interpreter", lambda self: False)

    info = runner.ProbeRunner(AgenticConfig()).run("probe_environment")

    assert info["versions"]["mink"] != "999.0"


def test_list_skills_survives_a_missing_interpreter(tmp_path: Path) -> None:
    cfg_file = tmp_path / "cfg.json"
    cfg_file.write_text(
        json.dumps({"myosuite_python": str(tmp_path / "removed-venv" / "python")}), encoding="utf-8"
    )
    out = McpServer(config_path=cfg_file).call_tool("list_skills", {})
    assert out["capabilities"]["cpu"] is False
    assert out["skills"]


def test_probe_timeout_raises_probe_execution_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner.ProbeRunner, "_same_interpreter", lambda self: False)
    with pytest.raises(runner.ProbeExecutionError, match="TimeoutExpired"):
        runner.ProbeRunner(AgenticConfig(), timeout_s=0.001).run("probe_environment")
