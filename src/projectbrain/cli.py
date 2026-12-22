import argparse
import json
import logging
import os
from pathlib import Path

from .core import Brain, Models, load_config


def main():
    parser = argparse.ArgumentParser(prog="projectbrain")
    default_config = os.environ.get("PROJECTBRAIN_CONFIG") or ("projects.yaml" if Path("projects.yaml").exists() else "~/.config/projectbrain/projects.yaml")
    parser.add_argument("--config", type=Path, default=Path(default_config).expanduser())
    parser.add_argument("--store", type=Path, default=Path(os.environ.get("PROJECTBRAIN_STORE", ".data/qdrant")).expanduser())
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("ingest", "search", "context", "status"):
        p = sub.add_parser(name)
        p.add_argument("project")
        if name in ("search", "context"):
            p.add_argument("query")
        if name == "context":
            p.add_argument("--token-budget", type=int, default=1500)
        if name == "search":
            p.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    try:
        local_cache = args.config.resolve().parent / ".data" / "hf"
        if local_cache.exists():
            os.environ.setdefault("HF_HOME", str(local_cache))
        brain = Brain(load_config(args.config), None if args.command == "status" else Models(args.device), args.store)
        if args.command == "ingest":
            out = brain.ingest(args.project)
        elif args.command == "search":
            out = brain.search(args.project, args.query, args.limit)
        elif args.command == "context":
            out = brain.context(args.project, args.query, args.token_budget)
        else:
            out = brain.status(args.project)
        print(out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, indent=2))
    except Exception as exc:
        logging.error("%s: %s", type(exc).__name__, exc)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
