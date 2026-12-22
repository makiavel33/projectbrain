# ProjectBrain

[![tests](https://github.com/makiavel33/projectbrain/actions/workflows/tests.yml/badge.svg)](https://github.com/makiavel33/projectbrain/actions/workflows/tests.yml)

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

## Quick start

Linux, Python 3.10 to 3.13 and Git.

```bash
git clone https://github.com/makiavel33/projectbrain.git
python3 -m venv ~/.projectbrain
~/.projectbrain/bin/pip install ./projectbrain
```

Then, inside any of your repositories:

```bash
~/.projectbrain/bin/projectbrain init
```

`init` indexes the repository, skips what `.gitignore` excludes and prints the command that connects Claude Code. Run that command once; it covers every project you add later. Nothing is written inside your repository.

Run `init` again to refresh the index. To search from the terminal, use the project name that `init` printed:

```bash
~/.projectbrain/bin/projectbrain search my-app "storage timeout"
```

## Optional semantic search

Keyword search needs no models. For hybrid search, install the model dependencies. The first run downloads about 1.2 GB:

```bash
~/.projectbrain/bin/pip install './projectbrain[semantic]'
~/.projectbrain/bin/projectbrain ingest my-app --semantic
~/.projectbrain/bin/projectbrain search my-app "how does the configuration work?" --semantic
```

## Configuration

Projects live in `~/.config/projectbrain/projects.yaml` and the index in `~/.local/share/projectbrain`. Use `PROJECTBRAIN_CONFIG` and `PROJECTBRAIN_STORE` to move them.

```yaml
projects:
  my-app:
    root: ~/code/my-app
    respect_gitignore: true
```

The MCP server answers only when `PROJECTBRAIN_ENABLED=1` and the project is in `PROJECTBRAIN_ALLOWED_PROJECTS`: a comma-separated list, or `*` for every project in the configuration file. `init` sets both in the command it prints.

## Tests

```bash
python3 -m venv .venv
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
- `.gitignore` is read only for projects with `respect_gitignore: true`, which `init` sets. Git submodules are then skipped.
- The index is refreshed when you run `init` or `ingest`, not on every file change.

## License

[MIT](LICENSE)
