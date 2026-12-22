# ProjectBrain

Local RAG for software repositories. It indexes documentation and code and hands AI assistants cited context over MCP.

## Features

- Optional hybrid search in the CLI: keywords plus semantic search (Qdrant + Qwen3 Embedding 0.6B)
- Keyword search (SQLite FTS5 / BM25), which needs no GPU or models at query time; the MCP server uses it
- Search tuned for questions in English and Portuguese
- Incremental indexing by SHA-256 hash
- Code split by function for Python, Rust, TypeScript, JavaScript, Go, Java and Kotlin
- Citations in the `project:path#Lline` format
- Evidence classes, authority ranking and checkpoints of past work
- Secret filter for files and snippets (not infallible: review folders before indexing)
- Kill switch for every entry point, and a project allowlist for the agent gateway and MCP server
- Runs entirely on your machine; the only download is the optional models

## Install

Linux, Python 3.10 to 3.13.

```bash
git clone https://github.com/makiavel33/projectbrain.git && cd projectbrain
python3 -m venv .venv
.venv/bin/pip install -e .
cp projects.example.yaml projects.yaml
```

Point `projects.yaml` at your project folders, then build the keyword index. This needs no models and is all the MCP server uses:

```bash
.venv/bin/projectbrain ingest demo_app
.venv/bin/projectbrain search demo_app "configuration"
```

For hybrid search, install the model dependencies. The first run downloads about 1.2 GB:

```bash
.venv/bin/pip install -e '.[semantic]'
.venv/bin/projectbrain ingest demo_app --semantic
.venv/bin/projectbrain search demo_app "how does the configuration work?" --semantic
```

## Use with Claude Code

Run inside the repository folder:

```bash
claude mcp add --scope user projectbrain -e PROJECTBRAIN_ENABLED=1 -e PROJECTBRAIN_ALLOWED_PROJECTS=demo_app -e PROJECTBRAIN_CONFIG="$PWD/projects.yaml" -e PROJECTBRAIN_STORE="$PWD/.data/qdrant" -- "$PWD/.venv/bin/projectbrain-mcp" --mode stdio
```

## Tests

```bash
.venv/bin/pip install -e '.[test]'
.venv/bin/pytest -q
```

The suite uses fake models by default. Set `PROJECTBRAIN_REAL_MODELS=1` to use the real ones.

## Verified claims

A claim is `VERIFIED` only when it is linked to a passing run of a recognized test runner (pytest, cargo test, go test, npm test and similar). Add your own test scripts per project:

```yaml
projects:
  demo_app:
    root: ~/code/demo-app
    test_commands: ["python tools/check.py"]
```

`projectbrain-supervisor <project> <task> --run-tests` runs the project's pytest suite, which executes its code. It returns `APPROVED` only if the suite passes, `BLOCKED` if it fails, and `UNVERIFIED` if it was not run.

## Measured results

Measured on seven private projects with questions written by a separate AI agent that did not use ProjectBrain. An answer counts only if the exact line is in the text sent back (top 5 results).

| Question set | Right file | Exact line delivered | Time |
|---|---|---|---|
| Realistic questions (40) | 37 | 30 | 30 ms |
| Deliberately hard questions (45) | 33 | 26 | 25 ms |

On the realistic set, keyword search beat hybrid search (30 against 27) at about an eighth of the time, so it is the default. Search was tuned while looking at these questions, so expect somewhat lower results on new ones. The private questions are not in this repository.

## Known limitations

- The secret filter skips the whole file when it finds something that looks like a literal secret.
- `VERIFIED` means the linked tests passed, not that they prove the statement.
- `.gitignore` is not read; use `include` patterns or the built-in exclusions.

## License

[MIT](LICENSE)
