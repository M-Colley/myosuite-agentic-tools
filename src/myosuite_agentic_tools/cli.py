"""Command-line interface mirroring the MyoSuite MCP tools."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from myosuite_agentic_tools.mcp_server import McpServer


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="myosuite-agentic",
        description="Inspect MyoSuite environments, anatomy, skills, and rollout biomechanics.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-env", help="Probe installed packages, GPU backends, and skills.")

    cfg_p = sub.add_parser("config", help="View or update persistent paths.")
    cfg_p.add_argument("--myosuite-root", default=None)
    cfg_p.add_argument("--myosuite-python", default=None)
    cfg_p.add_argument("--instanthmr-python", default=None)
    cfg_p.add_argument("--blender-bin", default=None)

    sub.add_parser("list-skills", help="List vetted SKILL.md workflows and availability.")

    read_p = sub.add_parser("read-skill", help="Render a SKILL.md with resolved paths.")
    read_p.add_argument("name")

    anat_p = sub.add_parser("inspect-anatomy", help="Inspect model joints, couplings, and muscles.")
    anat_p.add_argument("--env-id", default=None)
    anat_p.add_argument("--recipe", default=None)
    anat_p.add_argument("--list-recipes", action="store_true")
    anat_p.add_argument("--query", default="")
    anat_p.add_argument("--limit", type=int, default=100)

    search_p = sub.add_parser("search", help="Search envs, recipes, and MDP terms.")
    search_p.add_argument("query", nargs="?", default="")
    search_p.add_argument("--kind", default="all")
    search_p.add_argument("--limit", type=int, default=50)

    val_p = sub.add_parser("validate-env", help="Verify CPU contract and parity baseline.")
    val_p.add_argument("env_id")
    val_p.add_argument("--steps", type=int, default=5)
    val_p.add_argument("--seed", type=int, default=42)
    val_p.add_argument("--no-baseline", action="store_true")
    val_p.add_argument("--check-mjlab", action="store_true")

    bio_p = sub.add_parser("rollout-biomechanics", help="Summarize effort and co-contraction.")
    bio_p.add_argument("env_id")
    bio_p.add_argument("--steps", type=int, default=50)
    bio_p.add_argument("--episodes", type=int, default=1)
    bio_p.add_argument("--seed", type=int, default=0)
    bio_p.add_argument("--policy", default="zero")
    bio_p.add_argument("--feature", action="append", default=[], dest="features")
    bio_p.add_argument("--total-mass", type=float, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and print JSON (or Markdown for ``read-skill``) to stdout."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    server = McpServer()

    try:
        if args.command == "check-env":
            out: Any = server.call_tool("check_environment", {})
        elif args.command == "config":
            updates = {
                k: v
                for k, v in {
                    "myosuite_root": args.myosuite_root,
                    "myosuite_python": args.myosuite_python,
                    "instanthmr_python": args.instanthmr_python,
                    "blender_bin": args.blender_bin,
                }.items()
                if v is not None
            }
            out = (
                server.call_tool("set_config", updates)
                if updates
                else server.call_tool("get_config", {})
            )
        elif args.command == "list-skills":
            out = server.call_tool("list_skills", {})
        elif args.command == "read-skill":
            rendered = server.call_tool("read_skill", {"name": args.name})
            sys.stdout.write(str(rendered["content"]))
            if not str(rendered["content"]).endswith("\n"):
                sys.stdout.write("\n")
            return 0
        elif args.command == "inspect-anatomy":
            out = server.call_tool(
                "inspect_model_anatomy",
                {
                    "env_id": args.env_id,
                    "recipe": args.recipe,
                    "list_recipes": args.list_recipes,
                    "query": args.query,
                    "limit": args.limit,
                },
            )
        elif args.command == "search":
            out = server.call_tool(
                "search_envs_and_terms",
                {"query": args.query, "kind": args.kind, "limit": args.limit},
            )
        elif args.command == "validate-env":
            out = server.call_tool(
                "validate_env_contract",
                {
                    "env_id": args.env_id,
                    "steps": args.steps,
                    "seed": args.seed,
                    "check_parity_baseline": not args.no_baseline,
                    "check_mjlab_cfg": args.check_mjlab,
                },
            )
        elif args.command == "rollout-biomechanics":
            payload: dict[str, Any] = {
                "env_id": args.env_id,
                "steps": args.steps,
                "episodes": args.episodes,
                "seed": args.seed,
                "policy": args.policy,
                "features": args.features,
            }
            if args.total_mass is not None:
                payload["total_mass"] = args.total_mass
            out = server.call_tool("summarize_rollout_biomechanics", payload)
        else:
            parser.error(f"Unhandled command: {args.command}")
            return 2
    except Exception as exc:
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        return 1

    sys.stdout.write(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
