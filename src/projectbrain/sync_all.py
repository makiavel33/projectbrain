"""Synchronize the configured, opt-in projects without exposing write tools to MCP."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

from .agent import ALLOWED_PROJECTS, execute_sync, is_gate_open
from .core import Brain, Models, get_models, candidates, load_config


def source_fingerprint(config: dict, config_path: Path, projects: list[str]) -> str:
    """Notice source changes before loading the embedding and reranking models."""
    digest = hashlib.sha256(config_path.read_bytes())
    for project in projects:
        entry = config["projects"][project]
        sources = entry.get("sources") or [{"path": entry["root"], "include": ["*"]}]
        for source in sources:
            items = [
                (str(path), hashlib.sha256(text.encode()).hexdigest())
                for path, text in candidates(source["path"], source.get("include"))
            ]
            for path, content_hash in sorted(items):
                digest.update(f"{project}\0{path}\0{content_hash}\n".encode())
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m projectbrain.sync_all")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--provider", type=str, default="local", choices=["local", "dashscope"], help="Embedding/rerank provider: local (sentence-transformers) or dashscope (Alibaba Model Studio)")
    args = parser.parse_args()

    config_path = args.config.expanduser().resolve(strict=True)
    store_path = args.store.expanduser().resolve()
    store_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = store_path.parent / "sync-all.lock"
    with lock_path.open("a+") as lock_file:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(json.dumps({"skipped": True, "reason": "synchronization already running"}))
            return

        config = load_config(config_path)
        projects = sorted(set(config["projects"]) & ALLOWED_PROJECTS)
        cache_path = config_path.parent / ".data" / "hf"
        if cache_path.is_dir():
            os.environ.setdefault("HF_HOME", str(cache_path))

        enabled_projects = []
        results = {}
        failures = 0
        for project in projects:
            enabled, reason = is_gate_open(project, store_path)
            if enabled:
                enabled_projects.append(project)
            else:
                results[project] = {"synced": False, "reason": reason}

        if not enabled_projects:
            print(json.dumps({"projects": results, "skipped": True}, ensure_ascii=False))
            return

        fingerprint = source_fingerprint(config, config_path, enabled_projects)
        stamp_path = store_path.parent / "sync-all-fingerprint.json"
        # Open Qdrant without models: most timer runs find nothing to embed.
        from qdrant_client import QdrantClient
        brain = Brain(config, None, store_path)
        brain._client = QdrantClient(path=str(store_path))
        try:
            if stamp_path.is_file() and brain.client.collection_exists(brain.collection):
                try:
                    if json.loads(stamp_path.read_text()).get("fingerprint") == fingerprint:
                        print(json.dumps({"projects": enabled_projects, "skipped": True, "reason": "sources unchanged"}, ensure_ascii=False))
                        return
                except (OSError, ValueError):
                    pass

            # Adopt an existing current index without forcing model startup.
            if not stamp_path.is_file() and brain.client.collection_exists(brain.collection):
                index_matches = True
                for project in enabled_projects:
                    entry = config["projects"][project]
                    sources = entry.get("sources") or [{"name": "", "path": entry["root"], "include": ["*"], "evidence_class": "reference"}]
                    expected = {}
                    for source in sources:
                        base = Path(source["path"])
                        for path, text in candidates(source["path"], source.get("include")):
                            relative = path.relative_to(base).as_posix() if base.is_dir() else path.name
                            name = f"{source.get('name', '')}/{relative}" if source.get("name") else relative
                            expected[name] = (hashlib.sha256(text.encode()).hexdigest(), str(path))
                    indexed = {}
                    for point in brain._points(project):
                        indexed.setdefault(point.payload["source"], []).append(point.payload)
                    if set(indexed) != set(expected):
                        index_matches = False
                        break
                    for name, (content_hash, source_path) in expected.items():
                        if not all(
                            payload.get("file_hash") == content_hash
                            and payload.get("source_path") == source_path
                            and payload.get("index_schema_version") == 3
                            for payload in indexed[name]
                        ):
                            index_matches = False
                            break
                    if not index_matches:
                        break
                if index_matches:
                    temporary = stamp_path.with_suffix(".tmp")
                    temporary.write_text(json.dumps({"fingerprint": fingerprint, "projects": enabled_projects}))
                    os.replace(temporary, stamp_path)
                    print(json.dumps({"projects": enabled_projects, "skipped": True, "reason": "existing index matches current sources"}, ensure_ascii=False))
                    return

            brain.models = get_models(args.provider)
            for project in enabled_projects:
                result = execute_sync(brain, project, store_path, enforce_gate=True)
                results[project] = {
                    "synced": result.get("synced", False),
                    "stats": result.get("stats", {}),
                    "reason": result.get("reason") or result.get("error"),
                }
                failures += bool(result.get("error"))
            if not failures and all(results[project]["synced"] for project in enabled_projects):
                temporary = stamp_path.with_suffix(".tmp")
                temporary.write_text(json.dumps({"fingerprint": fingerprint, "projects": enabled_projects}))
                os.replace(temporary, stamp_path)
        finally:
            brain.client.close()

        print(json.dumps({"projects": results, "failures": failures, "provider": args.provider}, ensure_ascii=False))
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
