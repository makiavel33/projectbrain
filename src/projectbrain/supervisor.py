"""Supervisor review workflow integration for ProjectBrain.

Performs independent review:
1. Invokes ProjectBrain preflight
2. Inspects current repository state and tests independently
3. Issues structured review verdict with concrete empirical evidence
Fail-open: if ProjectBrain is unavailable, review continues using direct repository inspection.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .agent import emit_warning, execute_preflight, get_repository_evidence, is_gate_open
from .core import Brain, Models, load_config


def run_supervisor_review(
    project: str,
    task: str,
    config_path: Path,
    store_path: Path,
    run_tests: bool = False,
    session_id: Optional[str] = None,
) -> dict:
    """Execute official Supervisor review workflow."""
    started = time.perf_counter()
    config = load_config(config_path)
    if project not in config["projects"]:
        raise ValueError(f"Project '{project}' is not configured in projects.yaml")

    root = config["projects"][project]["root"]

    session_audit = None
    if session_id:
        from .session import SessionManager
        sm = SessionManager(config_path=config_path, store_path=store_path)
        sess_data = sm.get_session(session_id, project=project)
        if sess_data:
            tests_executed = sess_data.get("tests_executed", [])
            ev_map = {t.get("evidence_id"): t for t in tests_executed if t.get("evidence_id")}
            
            claims_audited = []
            for c in sess_data.get("claims", []):
                refs = c.get("evidence_refs", [])
                ref_audits = []
                supports = True
                for ref in refs:
                    ev = ev_map.get(ref)
                    if not ev:
                        ref_audits.append({"evidence_id": ref, "valid": False, "reason": "evidence_id not found in session tests"})
                        supports = False
                    else:
                        is_runner = ev.get("evidence_generated_by") == "projectbrain_test_runner"
                        is_pass = ev.get("exit_code") == 0
                        is_verified = ev.get("machine_verified") is True
                        valid = is_runner and is_pass and is_verified
                        if not valid:
                            supports = False
                        ref_audits.append({
                            "evidence_id": ref,
                            "command": ev.get("command"),
                            "exit_code": ev.get("exit_code"),
                            "stdout_sha256": ev.get("stdout_sha256"),
                            "stderr_sha256": ev.get("stderr_sha256"),
                            "evidence_generated_by": ev.get("evidence_generated_by"),
                            "machine_verified": is_verified,
                            "valid": valid
                        })
                claims_audited.append({
                    "claim_id": c.get("claim_id"),
                    "statement": c.get("statement"),
                    "claim_type": c.get("claim_type"),
                    "verification_status": c.get("verification_status"),
                    "evidence_refs": refs,
                    "evidence_audits": ref_audits,
                    "evidence_supports_statement": supports if refs else False
                })
            
            session_audit = {
                "session_id": session_id,
                "status": sess_data.get("status"),
                "agent": sess_data.get("agent"),
                "checkpoint_id": sess_data.get("checkpoint_id"),
                "tests_verified": len(tests_executed),
                "validation_passed": (sess_data.get("validation_report") or {}).get("passed", False),
                "claims_audit": claims_audited
            }

    # Step 1: ProjectBrain preflight (Fail-open)
    preflight_result = None
    open_gate, gate_reason = is_gate_open(project, store_path)
    if open_gate:
        try:
            brain = Brain(config, None, store_path)
            preflight_result = execute_preflight(
                brain,
                project,
                task,
                agent="supervisor",
                limit=2,
                store_path=store_path,
                enforce_gate=False,
                use_lexical=True,
            )
        except Exception as exc:
            emit_warning(f"Failed to run preflight for supervisor: {exc}. Continuing with direct inspection.")
            preflight_result = {"available": False, "reason": str(exc)}
    else:
        preflight_result = {"available": False, "reason": gate_reason}

    # Step 2: Independent current repository evidence
    repo_snapshot = get_repository_evidence(root)

    # Optional: run the project test suite (executes project code)
    test_results = {"executed": False}
    if run_tests and repo_snapshot["test_files_present"] > 0:
        try:
            venv_python = root / ".venv" / "bin" / "python"
            cmd = [str(venv_python) if venv_python.exists() else sys.executable, "-m", "pytest", "-q"]
            res = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True, timeout=600)
            test_results = {
                "executed": True,
                "exit_code": res.returncode,
                "summary": res.stdout.strip().splitlines()[-1] if res.stdout else "",
            }
        except Exception as e:
            test_results = {"executed": False, "error": str(e)}

    # Step 3: Issue structured review assessment
    known_regressions = []
    if preflight_result and preflight_result.get("available"):
        known_regressions = preflight_result.get("known_regressions", [])

    verdict, rationale = "UNVERIFIED", "No test result supports an approval; run again with --run-tests."
    if not (repo_snapshot["git"].get("available") or repo_snapshot["current_files"]):
        verdict, rationale = "BLOCKED", "No Git repository or known project file was found."
    elif session_audit and session_audit.get("status") != "OPEN" and not session_audit.get("validation_passed"):
        verdict, rationale = "BLOCKED", "The audited session did not pass validation."
    elif test_results.get("executed"):
        if test_results["exit_code"] == 0:
            verdict, rationale = "APPROVED", "The project's pytest suite passed."
        else:
            verdict, rationale = "BLOCKED", f"The project's pytest suite failed (exit {test_results['exit_code']})."
    elif test_results.get("error"):
        rationale = f"The test suite could not finish: {test_results['error']}"

    review_report = {
        "workflow": "supervisor_independent_review",
        "project": project,
        "review_goal": task,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "preflight_context": {
            "available": preflight_result.get("available", False),
            "citations_count": len(preflight_result.get("citations", [])),
            "stale_evidence_count": len(preflight_result.get("stale_evidence", [])),
            "known_regressions_flagged": len(known_regressions),
            "reason": preflight_result.get("reason"),
        },
        "independent_repository_evidence": {
            "git_head": repo_snapshot["git"].get("head"),
            "git_branch": repo_snapshot["git"].get("branch"),
            "current_files_verified": list(repo_snapshot["current_files"].keys()),
            "tests_present_count": repo_snapshot["test_files_present"],
            "test_inspection": test_results,
        },
        "session_audit": session_audit,
        "verdict": verdict,
        "verdict_rationale": rationale,
        "precedence_applied": "Current Git/code/runtime/tests > validated current evidence > ProjectBrain historical context",
        "duration_ms": round((time.perf_counter() - started) * 1000, 1),
    }

    return review_report


def main():
    from .agent import resolve_default_config, resolve_default_store

    parser = argparse.ArgumentParser(prog="projectbrain-supervisor", description="Supervisor Review Integration")
    parser.add_argument("project")
    parser.add_argument("task")
    parser.add_argument("--config", type=Path, default=resolve_default_config())
    parser.add_argument("--store", type=Path, default=resolve_default_store())
    parser.add_argument("--session-id", type=str, default=None, help="Optional session ID to audit")
    parser.add_argument("--run-tests", action="store_true", default=False, help="Run the project pytest suite; required for APPROVED")
    args = parser.parse_args()

    cache = args.config.resolve().parent / ".data" / "hf"
    if cache.exists():
        os.environ.setdefault("HF_HOME", str(cache))

    try:
        report = run_supervisor_review(
            args.project,
            args.task,
            args.config,
            args.store,
            args.run_tests,
            session_id=args.session_id,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        sys.exit(0)
    except Exception as exc:
        emit_warning(f"Supervisor review error ({type(exc).__name__}: {exc}). Fail-open mode engaged.")
        fail_report = {
            "workflow": "supervisor_independent_review",
            "project": args.project,
            "review_goal": args.task,
            "verdict": "BLOCKED",
            "error": f"{type(exc).__name__}: {exc}",
        }
        print(json.dumps(fail_report, ensure_ascii=False, indent=2))
        sys.exit(0)


if __name__ == "__main__":
    main()
