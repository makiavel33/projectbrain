import argparse
import json
import logging
import os
from pathlib import Path

# The agent gateway forces offline mode on import; the CLI may download models once.
_OFFLINE = {key: os.environ.get(key) for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
from .agent import check_kill_switch  # noqa: E402
for _key, _value in _OFFLINE.items():
    if _value is None:
        os.environ.pop(_key, None)
from .core import Brain, Models, load_config  # noqa: E402
from .setup_project import USER_CONFIG, USER_STORE, initialize  # noqa: E402


def main():
    parser = argparse.ArgumentParser(prog="projectbrain")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--store", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    parser.add_argument("--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("init", help="Add a repository, index it and show how to connect it")
    setup.add_argument("path", nargs="?", type=Path, default=Path("."))
    setup.add_argument("--name", help="Project name; the folder name by default")
    for name in ("ingest", "search", "context", "status"):
        p = sub.add_parser(name)
        p.add_argument("project")
        if name != "status":
            mode = p.add_mutually_exclusive_group()
            mode.add_argument("--semantic", action="store_true", help="Also use the embedding model (loads it)")
            mode.add_argument("--lexical", action="store_true", help="Keywords only; this is the default")
        if name in ("search", "context"):
            p.add_argument("query")
        if name == "context":
            p.add_argument("--token-budget", type=int, default=1500)
        if name == "search":
            p.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    # `init` never picks up a projects.yaml that happens to be in the repository.
    local = args.command != "init" and Path("projects.yaml").exists()
    chosen = args.config or os.environ.get("PROJECTBRAIN_CONFIG")
    args.config = Path(chosen or ("projects.yaml" if local else USER_CONFIG)).expanduser()
    shared = args.config.absolute() == USER_CONFIG.expanduser().absolute()
    args.store = Path(args.store or os.environ.get("PROJECTBRAIN_STORE") or (USER_STORE if shared else args.config.parent / ".data/qdrant")).expanduser()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s %(message)s")
    try:
        local_cache = args.config.resolve().parent / ".data" / "hf"
        if local_cache.exists():
            os.environ.setdefault("HF_HOME", str(local_cache))
        if args.command != "status":
            killed, reason = check_kill_switch(args.store)
            if killed:
                raise RuntimeError(reason)
        if args.command == "init":
            print(initialize(args.path, args.name, args.config, args.store))
            return
        semantic = getattr(args, "semantic", False)
        models = Models(args.device) if semantic else None
        brain = Brain(load_config(args.config), models, args.store)
        if args.command == "ingest":
            out = brain.ingest(args.project)
        elif args.command == "search":
            if semantic:
                out = brain.hybrid_search(args.project, args.query, args.limit)
            else:
                out = brain.search(args.project, args.query, args.limit, use_lexical=True)
        elif args.command == "context":
            out = brain.context(args.project, args.query, args.token_budget, use_lexical=not semantic, hybrid=semantic)
        else:
            out = brain.status(args.project)
        print(out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, indent=2))
    except ModuleNotFoundError as exc:
        logging.error("%s. Semantic search needs: pip install -e '.[semantic]'; or drop --semantic", exc)
        raise SystemExit(1)
    except Exception as exc:
        logging.error("%s: %s", type(exc).__name__, exc)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
