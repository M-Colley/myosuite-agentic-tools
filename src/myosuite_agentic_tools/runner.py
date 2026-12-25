"""Execution bridge dispatching probes in-process or via a configured MyoSuite Python."""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from myosuite_agentic_tools import probes
from myosuite_agentic_tools.config import AgenticConfig


class ProbeExecutionError(RuntimeError):
    """Raised when a runtime MyoSuite probe fails."""


class ProbeRunner:
    """Runs deterministic MyoSuite probes in-process or in ``config.myosuite_python``."""

    def __init__(self, config: AgenticConfig, timeout_s: float = 120.0) -> None:
        self.config = config
        self.timeout_s = timeout_s

    def _same_interpreter(self) -> bool:
        def identity(exe: str) -> tuple[Path, Path]:
            # The directory counts: venvs of one base Python link to the same file.
            return Path(exe).parent.resolve(), Path(exe).resolve()

        return identity(self.config.resolved_python()) == identity(sys.executable)

    def run(self, op_name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute *op_name* with *payload* and return the JSON-serializable result."""
        if op_name not in probes.OPERATIONS:
            raise ValueError(f"Unknown probe operation: {op_name!r}")

        req = dict(payload or {})
        req.setdefault("myosuite_root", self.config.myosuite_root)
        req.setdefault("instanthmr_python", self.config.instanthmr_python)
        req.setdefault("blender_bin", self.config.blender_bin)

        if self._same_interpreter():
            if self.config.myosuite_root:
                root_str = str(Path(self.config.myosuite_root).resolve())
                if root_str not in sys.path:
                    sys.path.insert(0, root_str)
            try:
                with contextlib.redirect_stdout(sys.stderr):
                    return probes.OPERATIONS[op_name](req)
            except Exception as exc:
                raise ProbeExecutionError(f"{type(exc).__name__}: {exc}") from exc

        py_paths = []
        if self.config.myosuite_root:
            py_paths.append(str(Path(self.config.myosuite_root).resolve()))
        existing_py_path = os.environ.get("PYTHONPATH")
        if existing_py_path:
            py_paths.append(existing_py_path)

        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(py_paths)

        try:
            proc = subprocess.run(
                # By path: the directory of this package may be the server's site-packages.
                [self.config.resolved_python(), probes.__file__, op_name],
                input=json.dumps(req),
                text=True,
                capture_output=True,
                env=env,
                timeout=self.timeout_s,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ProbeExecutionError(f"{type(exc).__name__}: {exc}") from exc

        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(probes._STDOUT_SENTINEL):
                envelope = json.loads(line[len(probes._STDOUT_SENTINEL) :])
                if envelope.get("ok"):
                    return dict(envelope["result"])
                raise ProbeExecutionError(str(envelope.get("error", "Unknown probe error")))

        stderr_tail = proc.stderr.strip()[-600:] if proc.stderr else ""
        raise ProbeExecutionError(
            f"Probe {op_name!r} exited with code {proc.returncode}. {stderr_tail}".strip()
        )
