# Project Evidence Lab

**From project submissions to demonstrable human capability.**

Project Evidence Lab is an evidence-grounded technical claim auditing and capability assessment system built for the Atrisi **Amplify with AI** 7-day builder challenge (4-day execution sprint).

## Current Status: Milestone 1 Complete (Pending Verification Sign-Off)

Milestone 1 implements and verifies the deterministic **repository ingestion and AST evidence extraction engine**:

- Validated public GitHub URL parsing (`https://github.com/<owner>/<repo>`).
- Commit-pinned archive ingestion with explicit host allowlisting and redirect destination validation.
- In-memory ZIP extraction with zip-slip traversal rejection, symlink skipping, secret/binary/weight exclusions, and bounded file/size limits.
- Deterministic Python `ast` parsing (imports, aliases, classes, methods, functions, module blocks) with safe line-window fallback on syntax errors.
- Global repository inventory and commit-pinned GitHub permalinks (`blob/<commit_sha>/<path>#L<start>-L<end>`).

> **Note:** No downloaded repository code is ever executed.

## Quickstart (Milestone 1)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run unit tests
pytest -v

# Run real-world smoke test against a public GitHub repository
python cli_ingest.py https://github.com/dbader/schedule --out outputs/smoke_test_schedule.json
```

## Documentation

- [Architecture](docs/architecture.md)
- [Limitations & Security Boundaries](docs/limitations.md)
- [Development Progress Log](docs/PROGRESS.md)
