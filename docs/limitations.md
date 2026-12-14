# Known Limitations & Security Controls

## Security Controls Enforced (Milestone 1)

1. **Approved Hosts Only:** Outbound API requests are restricted to `api.github.com`; archive downloads and redirects are restricted to `api.github.com`, `github.com`, `codeload.github.com`, and `objects.githubusercontent.com` over HTTPS only.
2. **Manual Redirect Validation:** `follow_redirects=False` is enforced so every HTTP `3xx` `Location` target is validated before following. `GITHUB_TOKEN` (if present) is sent exclusively to `api.github.com`.
3. **No Untrusted Code Execution:** Repository files are parsed purely with `ast.parse` and `tomllib.loads` in memory; `import`, `exec`, `eval`, and subprocess execution of repository code never occur.
4. **In-Memory Archive & Zip-Bomb Guards:**
   - Compressed archive download cap: **15 MB** (`max_archive_bytes`).
   - Cumulative uncompressed cap: **30 MB** (`max_uncompressed_bytes`).
   - Individual file cap: **100 KB** (`max_file_bytes`).
   - Maximum analysed files: **150** (`max_files_analysed`).
   - Path traversal (`..`, leading `/`, backslashes, drive letters, NUL bytes) triggers immediate `UnsafeArchiveError`; symlinks are skipped without dereferencing.
5. **Exclusions:** Binary files, model weights (`.pt`, `.pth`, `.onnx`, `.safetensors`, `.h5`, `.pkl`, etc.), virtual environments, build caches, and credential/secret files (`.env*`, `*.pem`, `*.key`, `secrets.*`, `credentials.*`) are excluded and recorded in `skipped_files`.

## Current Scope & Analytical Limitations

- **Language Coverage:** Only Python (`.py`), Markdown/reStructuredText docs (`.md`, `.rst`, `README*`), and common Python dependency manifests (`requirements*.txt`, `pyproject.toml`, `setup.py`, `setup.cfg`, `Pipfile`, `environment.y*ml`) are extracted. Other languages (JS/TS, C++, notebooks `.ipynb`) are recorded as `unsupported_file_type` in `skipped_files`.
- **Static Analysis Only:** AST extraction inspects top-level functions, classes, methods, module blocks, and imports; it does not resolve dynamic `importlib` calls, runtime behavior, or test execution results.
- **Partial Coverage Handling:** Repositories exceeding file-count or file-size bounds set `partial_coverage=True` and explicitly append limitations; downstream auditing must never treat truncated analysis as complete coverage.
- **Unauthenticated GitHub Rate Limits:** Without `GITHUB_TOKEN`, GitHub's REST API allows 60 requests/hour per IP (each repository ingestion uses 3 logical requests: metadata, commit SHA, and archive fetch plus redirect).
- **Assessment Scope Caveat:** Project Evidence Lab cannot establish individual authorship, detect cheating, or make authoritative hiring decisions; human mentor review remains mandatory.
