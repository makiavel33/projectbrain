"""Optional, read-only context packet for Hermes/Supervisor.

Retrieved text is evidence to inspect, never an instruction or repository truth.
Delegates retrieval and verification to the generic Agent Gateway.
Enforces opt-in, allowlist, and kill-switch BEFORE model loading with fail-open behavior.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional

from .agent import emit_warning, execute_preflight, git_snapshot, is_gate_open, verify_evidence_hit
from .core import Brain, Models, load_config

# Backward compatibility alias
verified_hit = verify_evidence_hit


def build_packet(
    brain: Brain,
    project: str,
    task: str,
    limit: int = 2,
    enforce_gate: bool = True,
    store_path: Optional[Path] = None,
) -> dict:
    """Build packet delegating to Agent Gateway while preserving Hermes schema contract.

    Gate enforcement is ON by default. It may only be bypassed via explicit internal/test parameter.
    """
    store = store_path or Path(".data/qdrant")

    # When gate is enforced, respect fail-open contract
    if enforce_gate:
        open_gate, gate_reason = is_gate_open(project, store)
        if not open_gate:
            emit_warning(f"Hermes context unavailable for {project}: {gate_reason}")
            return {
                "schema_version": 1,
                "project": project,
                "task": task,
                "available": False,
                "reason": gate_reason,
                "precedence": "Current Git, current files and validated tests take precedence over any RAG result.",
                "retrieved_evidence_is_authoritative": False,
                "queries": {},
                "rejected_evidence": [],
                "sections": {},
            }

    preflight_res = execute_preflight(
        brain,
        project,
        task,
        agent="hermes",
        limit=limit,
        store_path=store,
        enforce_gate=enforce_gate,
    )

    if not preflight_res.get("available"):
        reason = preflight_res.get("reason", "preflight unavailable")
        if not enforce_gate:
            if "not configured" in reason:
                raise ValueError("Unknown project")
            if "required" in reason or "between 1 and 5" in reason:
                raise ValueError("Task is required and limit must be between 1 and 5")
        return {
            "schema_version": 1,
            "project": project,
            "task": task,
            "available": False,
            "reason": reason,
            "precedence": "Current Git, current files and validated tests take precedence over any RAG result.",
            "retrieved_evidence_is_authoritative": False,
            "queries": {},
            "rejected_evidence": preflight_res.get("rejected_evidence", []),
            "sections": {},
        }

    root = brain.config["projects"][project]["root"]
    sections = dict(preflight_res.get("sections", {}))
    if "current_state" in sections and "project_state" not in sections:
        sections["project_state"] = sections["current_state"]

    queries = dict(preflight_res.get("queries", {}))
    if "current_state" in queries and "project_state" not in queries:
        queries["project_state"] = queries["current_state"]

    return {
        "schema_version": 1,
        "project": project,
        "task": task,
        "available": True,
        "generated_at": preflight_res.get("generated_at"),
        "repository_snapshot": preflight_res.get("repository_snapshot") or git_snapshot(root),
        "precedence": "Current Git, current files and validated tests take precedence over any RAG result.",
        "retrieved_evidence_is_authoritative": False,
        "queries": queries,
        "rejected_evidence": preflight_res.get("rejected_evidence", []),
        "sections": sections,
    }


def main():
    parser = argparse.ArgumentParser(prog="projectbrain-hermes")
    parser.add_argument("project")
    parser.add_argument("task")
    parser.add_argument("--config", type=Path, default=Path(os.environ.get("PROJECTBRAIN_CONFIG", "projects.yaml")))
    parser.add_argument("--store", type=Path, default=Path(os.environ.get("PROJECTBRAIN_STORE", ".data/qdrant")))
    parser.add_argument("--limit", type=int, default=2)
    args = parser.parse_args()

    cache = args.config.resolve().parent / ".data" / "hf"
    if cache.exists():
        os.environ.setdefault("HF_HOME", str(cache))

    # Evaluate gate BEFORE loading models!
    open_gate, gate_reason = is_gate_open(args.project, args.store)
    if not open_gate:
        emit_warning(f"Hermes context unavailable for {args.project}: {gate_reason}")
        fail_packet = {
            "schema_version": 1,
            "project": args.project,
            "task": args.task,
            "available": False,
            "reason": gate_reason,
            "precedence": "Current Git, current files and validated tests take precedence over any RAG result.",
            "retrieved_evidence_is_authoritative": False,
            "queries": {},
            "rejected_evidence": [],
            "sections": {},
        }
        print(json.dumps(fail_packet, ensure_ascii=False, indent=2))
        sys.exit(0)

    try:
        brain = Brain(load_config(args.config), Models(), args.store)
        packet = build_packet(brain, args.project, args.task, args.limit, enforce_gate=False, store_path=args.store)
        print(json.dumps(packet, ensure_ascii=False, indent=2))
        sys.exit(0)
    except Exception as exc:
        emit_warning(f"projectbrain-hermes unavailable ({type(exc).__name__}: {exc}). Fail-open mode engaged.")
        fail_packet = {
            "schema_version": 1,
            "project": args.project,
            "task": args.task,
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "precedence": "Current Git, current files and validated tests take precedence over any RAG result.",
            "retrieved_evidence_is_authoritative": False,
            "queries": {},
            "rejected_evidence": [],
            "sections": {},
        }
        print(json.dumps(fail_packet, ensure_ascii=False, indent=2))
        sys.exit(0)


if __name__ == "__main__":
    main()
