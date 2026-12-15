"""Deterministic AST and text-based evidence extraction (no code execution)."""

from __future__ import annotations

import ast
import hashlib
import json
import re
import tomllib
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import quote, urlparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from core.ingestion import is_test_file_path, parse_github_repo_url
from core.schemas import (
    EvidenceChunk,
    EvidenceType,
    FileInventoryEntry,
    GlobalRepoInventory,
    ImportRecord,
    IngestionSummary,
    ParseFailureRecord,
    RedactionNotice,
    RetrievalConfig,
    RetrievalResult,
    RetrievedEvidenceItem,
    SkippedFileRecord,
    SymbolRecord,
)

EVIDENCE_EXTRACTION_VERSION = "m1-ast-v1.1"

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_PEP508_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b")),
    ("google_aq_api_key", re.compile(r"\bAQ\.[0-9A-Za-z\-_]{20,}\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{20,}\b")),
    ("github_pat", re.compile(r"\bgithub_pat_[0-9A-Za-z_]{20,}\b")),
    ("openai_or_sk_key", re.compile(r"\bsk-(?:proj-)?[0-9A-Za-z\-_]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]{20,}=*")),
    ("url_key_param", re.compile(r"(?i)([?&](?:api_key|key|token|access_token)=)([^&\s]{12,})")),
    (
        "private_key_block",
        re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    ),
    (
        "credential_assignment",
        re.compile(
            r"(?i)(\b(?:api_key|apikey|secret_key|access_token|auth_token|password|passwd)\b\s*[:=]\s*['\"])([^'\"]{12,})(['\"])"
        ),
    ),
]

MAX_WINDOW_LINES = 50
MAX_AST_CHUNK_LINES = 80
AST_SPLIT_WINDOW_LINES = 60
LARGE_CLASS_THRESHOLD = 60


def compute_snapshot_id(repo_full_name: str, commit_sha: str) -> str:
    """Compute a deterministic snapshot identifier isolating repository + commit."""
    digest = hashlib.sha256(f"{repo_full_name.lower()}@{commit_sha.lower()}".encode("utf-8")).hexdigest()
    return digest[:12]


def compute_evidence_index_id(snapshot_id: str, chunks: list[EvidenceChunk]) -> str:
    """Compute a deterministic fingerprint of the exact evidence ID mapping and chunking config."""
    payload = {
        "extraction_version": EVIDENCE_EXTRACTION_VERSION,
        "chunking_config": {
            "max_window_lines": MAX_WINDOW_LINES,
            "max_ast_chunk_lines": MAX_AST_CHUNK_LINES,
            "ast_split_window_lines": AST_SPLIT_WINDOW_LINES,
            "large_class_threshold": LARGE_CLASS_THRESHOLD,
        },
        "snapshot_id": snapshot_id,
        "entries": [
            [
                c.evidence_id,
                c.file_path,
                c.start_line,
                c.end_line,
                c.evidence_type.value,
                hashlib.sha256(c.content.encode("utf-8")).hexdigest()[:16],
            ]
            for c in sorted(chunks, key=lambda x: x.evidence_id)
        ],
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def sanitize_text_for_model(
    text: str,
    evidence_id: str = "context",
    file_path: str = "",
) -> tuple[str, list[RedactionNotice]]:
    """Redact potential embedded credentials before sending text to an LLM or exporting reports.

    Note: Regex-based detection is defense-in-depth and cannot guarantee detection of every secret format.
    """
    sanitized = text
    notices: list[RedactionNotice] = []
    for pattern_name, regex in _SECRET_PATTERNS:
        if pattern_name == "credential_assignment":
            sanitized, count = regex.subn(
                lambda m: f"{m.group(1)}[REDACTED_SECRET:{pattern_name}]{m.group(3)}",
                sanitized,
            )
        elif pattern_name == "url_key_param":
            sanitized, count = regex.subn(
                lambda m: f"{m.group(1)}[REDACTED_SECRET:{pattern_name}]",
                sanitized,
            )
        else:
            sanitized, count = regex.subn(f"[REDACTED_SECRET:{pattern_name}]", sanitized)
        if count > 0:
            notices.append(
                RedactionNotice(
                    evidence_id=evidence_id,
                    file_path=file_path,
                    pattern_name=pattern_name,
                    redaction_count=count,
                )
            )
    return sanitized, notices


def _split_source_lines(content: str) -> list[str]:
    """Split source strictly on LF/CRLF boundaries to stay aligned with Python AST line numbers."""
    if not content:
        return []
    normalized = content.replace("\r\n", "\n")
    lines = normalized.split("\n")
    if normalized.endswith("\n"):
        lines = lines[:-1]
    return lines


def build_github_permalink(
    repo_full_name: str,
    commit_sha: str,
    file_path: str,
    start_line: int,
    end_line: int,
) -> str:
    """Build an immutable commit-pinned GitHub permalink for an exact line span."""
    encoded_path = quote(file_path.lstrip("/"), safe="/")
    return f"https://github.com/{repo_full_name}/blob/{commit_sha}/{encoded_path}#L{start_line}-L{end_line}"


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    return "\n".join(lines[start_line - 1 : end_line])


def _node_start_line(node: ast.AST) -> int:
    decorators = getattr(node, "decorator_list", None) or []
    decorator_lines = [getattr(d, "lineno", None) for d in decorators]
    valid_lines = [ln for ln in decorator_lines if isinstance(ln, int)]
    base = getattr(node, "lineno", 1)
    return min(valid_lines + [base])


def _format_import_label(rec: ImportRecord) -> str:
    target = f"{rec.module}.{rec.name}" if rec.name else rec.module
    return f"{target} as {rec.alias}" if rec.alias else target


def _collect_imports(tree: ast.Module) -> tuple[list[ImportRecord], dict[str, str]]:
    records: list[ImportRecord] = []
    bound_name_to_label: dict[str, str] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias_node in node.names:
                rec = ImportRecord(module=alias_node.name, alias=alias_node.asname, line=node.lineno)
                records.append(rec)
                local_name = alias_node.asname or alias_node.name.split(".")[0]
                bound_name_to_label[local_name] = _format_import_label(rec)
        elif isinstance(node, ast.ImportFrom):
            mod = "." * node.level + (node.module or "")
            for alias_node in node.names:
                rec = ImportRecord(
                    module=mod or ".",
                    name=alias_node.name,
                    alias=alias_node.asname,
                    line=node.lineno,
                )
                records.append(rec)
                local_name = alias_node.asname or alias_node.name
                if local_name != "*":
                    bound_name_to_label[local_name] = _format_import_label(rec)

    records.sort(key=lambda r: (r.line, r.module, r.name or ""))
    return records, bound_name_to_label


def _referenced_imports(node: ast.AST, bound_map: dict[str, str]) -> list[str]:
    names_used: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name):
            names_used.add(child.id)
    found = {bound_map[name] for name in names_used if name in bound_map}
    return sorted(found)


def _chunk_line_ranges(
    lines: list[str],
    start_line: int,
    end_line: int,
    window_size: int = MAX_WINDOW_LINES,
) -> list[tuple[int, int]]:
    if start_line > end_line or not lines:
        return []
    ranges: list[tuple[int, int]] = []
    cur = start_line
    while cur <= end_line:
        win_end = min(cur + window_size - 1, end_line)
        ranges.append((cur, win_end))
        cur = win_end + 1
    return ranges


def _emit_windowed_chunks(
    raw_chunks: list[dict[str, object]],
    lines: list[str],
    file_path: str,
    start_line: int,
    end_line: int,
    evidence_type: EvidenceType,
    symbols: list[str],
    imports: list[str],
    is_test: bool,
    window_size: int = MAX_WINDOW_LINES,
) -> None:
    for s_line, e_line in _chunk_line_ranges(lines, start_line, end_line, window_size=window_size):
        raw_chunks.append(
            {
                "file_path": file_path,
                "start_line": s_line,
                "end_line": e_line,
                "content": _slice_lines(lines, s_line, e_line),
                "evidence_type": evidence_type,
                "symbols": symbols,
                "imports": imports,
                "is_test": is_test,
            }
        )


def _emit_bounded_ast_chunk(
    raw_chunks: list[dict[str, object]],
    lines: list[str],
    file_path: str,
    start_line: int,
    end_line: int,
    evidence_type: EvidenceType,
    symbols: list[str],
    imports: list[str],
    is_test: bool,
) -> None:
    if (end_line - start_line + 1) > MAX_AST_CHUNK_LINES:
        _emit_windowed_chunks(
            raw_chunks=raw_chunks,
            lines=lines,
            file_path=file_path,
            start_line=start_line,
            end_line=end_line,
            evidence_type=evidence_type,
            symbols=symbols,
            imports=imports,
            is_test=is_test,
            window_size=AST_SPLIT_WINDOW_LINES,
        )
    else:
        raw_chunks.append(
            {
                "file_path": file_path,
                "start_line": start_line,
                "end_line": end_line,
                "content": _slice_lines(lines, start_line, end_line),
                "evidence_type": evidence_type,
                "symbols": symbols,
                "imports": imports,
                "is_test": is_test,
            }
        )


def _extract_python_file(
    file_path: str,
    content: str,
    size_bytes: int,
    is_test: bool,
) -> tuple[FileInventoryEntry, list[dict[str, object]], Optional[ParseFailureRecord]]:
    lines = _split_source_lines(content)
    line_count = len(lines)
    category = "test" if is_test else "source"

    if line_count == 0:
        entry = FileInventoryEntry(
            file_path=file_path,
            category=category,
            line_count=0,
            size_bytes=size_bytes,
            parse_status="ast_ok",
        )
        return entry, [], None

    try:
        tree = ast.parse(content, filename=file_path)
    except (SyntaxError, ValueError, RecursionError) as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        failure = ParseFailureRecord(
            file_path=file_path,
            error_type=type(exc).__name__,
            message=str(exc),
            fallback_applied=True,
        )
        raw_chunks: list[dict[str, object]] = []
        _emit_windowed_chunks(
            raw_chunks=raw_chunks,
            lines=lines,
            file_path=file_path,
            start_line=1,
            end_line=line_count,
            evidence_type=EvidenceType.TEST_CODE if is_test else EvidenceType.PYTHON_FALLBACK,
            symbols=[],
            imports=[],
            is_test=is_test,
        )
        entry = FileInventoryEntry(
            file_path=file_path,
            category=category,
            line_count=line_count,
            size_bytes=size_bytes,
            parse_status="ast_fallback",
            parse_error=err_msg,
        )
        return entry, raw_chunks, failure

    imports, bound_map = _collect_imports(tree)
    all_import_labels = sorted({_format_import_label(r) for r in imports})
    symbols: list[SymbolRecord] = []
    raw_chunks = []
    covered_lines: set[int] = set()

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            s_line = _node_start_line(node)
            e_line = getattr(node, "end_lineno", None) or s_line
            symbols.append(
                SymbolRecord(
                    name=node.name,
                    qualified_name=node.name,
                    kind="function",
                    start_line=s_line,
                    end_line=e_line,
                )
            )
            covered_lines.update(range(s_line, e_line + 1))
            _emit_bounded_ast_chunk(
                raw_chunks=raw_chunks,
                lines=lines,
                file_path=file_path,
                start_line=s_line,
                end_line=e_line,
                evidence_type=EvidenceType.TEST_CODE if is_test else EvidenceType.PYTHON_FUNCTION,
                symbols=[node.name],
                imports=_referenced_imports(node, bound_map),
                is_test=is_test,
            )
        elif isinstance(node, ast.ClassDef):
            c_start = _node_start_line(node)
            c_end = getattr(node, "end_lineno", None) or c_start
            symbols.append(
                SymbolRecord(
                    name=node.name,
                    qualified_name=node.name,
                    kind="class",
                    start_line=c_start,
                    end_line=c_end,
                )
            )
            methods = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            for method in methods:
                m_start = _node_start_line(method)
                m_end = getattr(method, "end_lineno", None) or m_start
                symbols.append(
                    SymbolRecord(
                        name=method.name,
                        qualified_name=f"{node.name}.{method.name}",
                        kind="method",
                        start_line=m_start,
                        end_line=m_end,
                    )
                )

            covered_lines.update(range(c_start, c_end + 1))
            if not methods or (c_end - c_start + 1) <= LARGE_CLASS_THRESHOLD:
                class_syms = [node.name] + [f"{node.name}.{m.name}" for m in methods]
                raw_chunks.append(
                    {
                        "file_path": file_path,
                        "start_line": c_start,
                        "end_line": c_end,
                        "content": _slice_lines(lines, c_start, c_end),
                        "evidence_type": EvidenceType.TEST_CODE if is_test else EvidenceType.PYTHON_CLASS,
                        "symbols": class_syms,
                        "imports": _referenced_imports(node, bound_map),
                        "is_test": is_test,
                    }
                )
            else:
                first_m_start = min(_node_start_line(m) for m in methods)
                if first_m_start > c_start:
                    raw_chunks.append(
                        {
                            "file_path": file_path,
                            "start_line": c_start,
                            "end_line": first_m_start - 1,
                            "content": _slice_lines(lines, c_start, first_m_start - 1),
                            "evidence_type": EvidenceType.TEST_CODE if is_test else EvidenceType.PYTHON_CLASS,
                            "symbols": [node.name],
                            "imports": _referenced_imports(node, bound_map),
                            "is_test": is_test,
                        }
                    )
                for method in methods:
                    m_start = _node_start_line(method)
                    m_end = getattr(method, "end_lineno", None) or m_start
                    _emit_bounded_ast_chunk(
                        raw_chunks=raw_chunks,
                        lines=lines,
                        file_path=file_path,
                        start_line=m_start,
                        end_line=m_end,
                        evidence_type=EvidenceType.TEST_CODE if is_test else EvidenceType.PYTHON_METHOD,
                        symbols=[f"{node.name}.{method.name}"],
                        imports=_referenced_imports(method, bound_map),
                        is_test=is_test,
                    )

    # Capture contiguous module-level blocks (imports, constants, routes, main guards)
    uncovered_spans: list[tuple[int, int]] = []
    span_start: Optional[int] = None
    for idx in range(1, line_count + 1):
        if idx not in covered_lines and lines[idx - 1].strip():
            if span_start is None:
                span_start = idx
        elif idx in covered_lines and span_start is not None:
            uncovered_spans.append((span_start, idx - 1))
            span_start = None
    if span_start is not None:
        # Trim trailing blank lines from module span
        end_idx = line_count
        while end_idx >= span_start and not lines[end_idx - 1].strip():
            end_idx -= 1
        if end_idx >= span_start:
            uncovered_spans.append((span_start, end_idx))

    for s_line, e_line in uncovered_spans:
        # Trim trailing blank lines inside span
        while e_line >= s_line and not lines[e_line - 1].strip():
            e_line -= 1
        if e_line < s_line:
            continue
        _emit_windowed_chunks(
            raw_chunks=raw_chunks,
            lines=lines,
            file_path=file_path,
            start_line=s_line,
            end_line=e_line,
            evidence_type=EvidenceType.TEST_CODE if is_test else EvidenceType.PYTHON_MODULE,
            symbols=[PurePosixPath(file_path).stem],
            imports=all_import_labels,
            is_test=is_test,
        )

    entry = FileInventoryEntry(
        file_path=file_path,
        category=category,
        line_count=line_count,
        size_bytes=size_bytes,
        imports=imports,
        symbols=symbols,
        parse_status="ast_ok",
    )
    return entry, raw_chunks, None


def _extract_markdown_file(
    file_path: str,
    content: str,
    size_bytes: int,
) -> tuple[FileInventoryEntry, list[dict[str, object]]]:
    lines = _split_source_lines(content)
    line_count = len(lines)
    if line_count == 0:
        return (
            FileInventoryEntry(
                file_path=file_path,
                category="documentation",
                line_count=0,
                size_bytes=size_bytes,
                parse_status="text_ok",
            ),
            [],
        )

    headings: list[str] = []
    sections: list[tuple[Optional[str], int, int]] = []
    cur_heading: Optional[str] = None
    cur_start = 1

    for idx, line in enumerate(lines, start=1):
        match = _HEADING_RE.match(line)
        if match:
            heading_text = match.group(2).strip()
            headings.append(heading_text)
            if idx > cur_start:
                sections.append((cur_heading, cur_start, idx - 1))
            cur_heading = heading_text
            cur_start = idx
    if cur_start <= line_count:
        sections.append((cur_heading, cur_start, line_count))

    symbols = [
        SymbolRecord(name=h or "intro", qualified_name=h or "intro", kind="section", start_line=s, end_line=e)
        for h, s, e in sections
        if h
    ]
    raw_chunks: list[dict[str, object]] = []
    for heading, s_line, e_line in sections:
        _emit_windowed_chunks(
            raw_chunks=raw_chunks,
            lines=lines,
            file_path=file_path,
            start_line=s_line,
            end_line=e_line,
            evidence_type=EvidenceType.DOCUMENTATION,
            symbols=[heading] if heading else [],
            imports=[],
            is_test=False,
        )

    entry = FileInventoryEntry(
        file_path=file_path,
        category="documentation",
        line_count=line_count,
        size_bytes=size_bytes,
        symbols=symbols,
        headings=headings,
        parse_status="text_ok",
    )
    return entry, raw_chunks


def _dedupe_ci(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        norm = item.lower()
        if norm not in seen:
            seen.add(norm)
            out.append(item)
    return out


def _parse_dependencies(file_path: str, content: str) -> tuple[list[str], list[str], list[str]]:
    """Return (runtime_deps, optional_deps, dev_deps) distinguished by manifest role."""
    lower_name = PurePosixPath(file_path).name.lower()
    runtime_deps: list[str] = []
    optional_deps: list[str] = []
    dev_deps: list[str] = []

    if lower_name == "pyproject.toml":
        try:
            data = tomllib.loads(content)
            project = data.get("project", {})
            if isinstance(project, dict):
                for raw_dep in project.get("dependencies", []) or []:
                    if isinstance(raw_dep, str):
                        m = _PEP508_NAME_RE.match(raw_dep)
                        if m:
                            runtime_deps.append(m.group(1))
                opt_deps = project.get("optional-dependencies", {}) or {}
                if isinstance(opt_deps, dict):
                    for group_name, group_list in opt_deps.items():
                        target = dev_deps if str(group_name).lower() in {"dev", "test", "tests", "docs", "lint"} else optional_deps
                        if isinstance(group_list, list):
                            for raw_dep in group_list:
                                if isinstance(raw_dep, str):
                                    m = _PEP508_NAME_RE.match(raw_dep)
                                    if m:
                                        target.append(m.group(1))
        except tomllib.TOMLDecodeError:
            pass
    elif lower_name.startswith("requirements") and lower_name.endswith(".txt"):
        is_dev_req = any(tok in lower_name for tok in ("dev", "test", "lint", "doc"))
        target = dev_deps if is_dev_req else runtime_deps
        for line in _split_source_lines(content):
            stripped = line.split("#", 1)[0].strip()
            if not stripped or stripped.startswith(("-", "--")):
                continue
            m = _REQ_NAME_RE.match(stripped)
            if m:
                target.append(m.group(1))
    elif lower_name == "setup.py":
        try:
            tree = ast.parse(content, filename=file_path)
            for node in ast.walk(tree):
                if isinstance(node, ast.keyword) and node.arg == "install_requires":
                    if isinstance(node.value, (ast.List, ast.Tuple)):
                        for elt in node.value.elts:
                            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                                m = _PEP508_NAME_RE.match(elt.value)
                                if m:
                                    runtime_deps.append(m.group(1))
        except SyntaxError:
            pass

    return _dedupe_ci(runtime_deps), _dedupe_ci(optional_deps), _dedupe_ci(dev_deps)


def _extract_manifest_file(
    file_path: str,
    content: str,
    size_bytes: int,
) -> tuple[FileInventoryEntry, list[dict[str, object]]]:
    lines = _split_source_lines(content)
    line_count = len(lines)
    runtime_deps, optional_deps, dev_deps = _parse_dependencies(file_path, content)
    all_deps = _dedupe_ci(runtime_deps + optional_deps + dev_deps)
    raw_chunks: list[dict[str, object]] = []
    if line_count > 0:
        _emit_windowed_chunks(
            raw_chunks=raw_chunks,
            lines=lines,
            file_path=file_path,
            start_line=1,
            end_line=line_count,
            evidence_type=EvidenceType.DEPENDENCY_MANIFEST,
            symbols=all_deps[:20],
            imports=[],
            is_test=False,
        )

    entry = FileInventoryEntry(
        file_path=file_path,
        category="manifest",
        line_count=line_count,
        size_bytes=size_bytes,
        dependencies=all_deps,
        runtime_dependencies=runtime_deps,
        optional_dependencies=optional_deps,
        dev_dependencies=dev_deps,
        parse_status="text_ok",
    )
    return entry, raw_chunks


def _is_manifest_file(file_path: str) -> bool:
    name = PurePosixPath(file_path).name.lower()
    return (
        name in {"pyproject.toml", "setup.py", "setup.cfg", "pipfile", "environment.yml", "environment.yaml"}
        or (name.startswith("requirements") and name.endswith(".txt"))
    )


def extract_evidence(
    repo_full_name: str,
    repo_url: str,
    default_branch: str,
    commit_sha: str,
    license_spdx: Optional[str],
    files: dict[str, str],
    files_discovered: int,
    skipped_files: list[SkippedFileRecord],
    partial_coverage: bool = False,
    initial_limitations: Optional[list[str]] = None,
) -> tuple[GlobalRepoInventory, list[EvidenceChunk]]:
    """Build a global repository inventory and deterministic line-pinned evidence chunks."""
    snapshot_id = compute_snapshot_id(repo_full_name, commit_sha)
    analysed_entries: list[FileInventoryEntry] = []
    parse_failures: list[ParseFailureRecord] = []
    raw_chunks: list[dict[str, object]] = []
    test_files: list[str] = []
    manifest_files: list[str] = []
    runtime_deps: list[str] = []
    optional_deps: list[str] = []
    dev_deps: list[str] = []
    limitations = list(initial_limitations or [])

    for file_path in sorted(files.keys()):
        content = files[file_path]
        size_bytes = len(content.encode("utf-8"))
        suffix = PurePosixPath(file_path).suffix.lower()

        if _is_manifest_file(file_path):
            entry, chunks = _extract_manifest_file(file_path, content, size_bytes)
            manifest_files.append(file_path)
            runtime_deps.extend(entry.runtime_dependencies)
            optional_deps.extend(entry.optional_dependencies)
            dev_deps.extend(entry.dev_dependencies)
        elif suffix == ".py":
            is_test = is_test_file_path(file_path)
            if is_test:
                test_files.append(file_path)
            entry, chunks, failure = _extract_python_file(file_path, content, size_bytes, is_test)
            if failure is not None:
                parse_failures.append(failure)
                limitations.append(
                    f"AST parse failed for {file_path} ({failure.error_type}); deterministic text chunking applied."
                )
        else:
            entry, chunks = _extract_markdown_file(file_path, content, size_bytes)

        analysed_entries.append(entry)
        raw_chunks.extend(chunks)

    raw_chunks.sort(
        key=lambda c: (
            str(c["file_path"]),
            int(c["start_line"]),  # type: ignore[arg-type]
            int(c["end_line"]),  # type: ignore[arg-type]
            EvidenceType(c["evidence_type"]).value,
        )
    )

    width = max(3, len(str(len(raw_chunks))))
    evidence_chunks: list[EvidenceChunk] = []
    for idx, chunk in enumerate(raw_chunks, start=1):
        file_path = str(chunk["file_path"])
        start_line = int(chunk["start_line"])  # type: ignore[arg-type]
        end_line = int(chunk["end_line"])  # type: ignore[arg-type]
        evidence_chunks.append(
            EvidenceChunk(
                evidence_id=f"E{idx:0{width}d}",
                snapshot_id=snapshot_id,
                repository=repo_full_name,
                commit_sha=commit_sha,
                file_path=file_path,
                start_line=start_line,
                end_line=end_line,
                content=str(chunk["content"]),
                evidence_type=EvidenceType(chunk["evidence_type"]),
                symbols=list(chunk["symbols"]),  # type: ignore[arg-type]
                imports=list(chunk["imports"]),  # type: ignore[arg-type]
                permalink=build_github_permalink(repo_full_name, commit_sha, file_path, start_line, end_line),
                is_test=bool(chunk["is_test"]),
            )
        )

    runtime_unique = _dedupe_ci(runtime_deps)
    optional_unique = _dedupe_ci(optional_deps)
    dev_unique = _dedupe_ci(dev_deps)
    discovered_deps = _dedupe_ci(runtime_unique + optional_unique + dev_unique)

    evidence_index_id = compute_evidence_index_id(snapshot_id, evidence_chunks)
    for chunk in evidence_chunks:
        chunk.evidence_index_id = evidence_index_id

    inventory = GlobalRepoInventory(
        snapshot_id=snapshot_id,
        evidence_index_id=evidence_index_id,
        repository=repo_full_name,
        repo_url=repo_url,
        default_branch=default_branch,
        commit_sha=commit_sha,
        license_spdx=license_spdx,
        files_discovered=files_discovered,
        files_analysed=len(analysed_entries),
        files_excluded=len(skipped_files),
        partial_coverage=partial_coverage,
        analysis_limitations=limitations,
        analysed_files=analysed_entries,
        skipped_files=skipped_files,
        parse_failures=parse_failures,
        test_files=sorted(test_files),
        dependency_manifests=sorted(manifest_files),
        discovered_dependencies=discovered_deps,
        runtime_dependencies=runtime_unique,
        optional_dependencies=optional_unique,
        dev_dependencies=dev_unique,
    )
    return inventory, evidence_chunks


# ---------------------------------------------------------------------------
# Milestone 2: Hybrid Lexical + AST Evidence Retrieval & Inventory Formatting
# ---------------------------------------------------------------------------

_CAMEL_SPLIT_1 = re.compile(r"([a-z0-9])([A-Z])")
_CAMEL_SPLIT_2 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_TOKEN_RE = re.compile(r"[A-Za-z0-9_.]+")
_SUBQUERY_SPLIT_RE = re.compile(r"(?:\s+and\s+|\s+while\s+|\s+because\s+|[;,])", re.IGNORECASE)

_STOPWORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "that",
        "this",
        "these",
        "those",
        "to",
        "of",
        "in",
        "on",
        "for",
        "with",
        "by",
        "as",
        "at",
        "from",
        "it",
        "its",
        "or",
        "and",
        "not",
        "can",
        "does",
        "do",
        "has",
        "have",
        "if",
        "into",
        "only",
        "also",
        "when",
        "where",
        "which",
        "using",
        "used",
        "uses",
    }
)

_DEPENDENCY_QUERY_CUES = frozenset(
    {"dependency", "dependencies", "requirement", "requirements", "dev", "development", "optional", "install", "package", "pyproject"}
)
_DOC_QUERY_CUES = frozenset({"readme", "documentation", "docs", "documented", "changelog", "guide"})
_TEST_QUERY_CUES = frozenset({"test", "tests", "suite", "pytest", "unittest", "assert", "passed", "passing"})


def split_identifier_tokens(text: str) -> list[str]:
    """Tokenize code/prose by splitting snake_case, camelCase, PascalCase, and dotted names."""
    tokens: list[str] = []
    for raw_tok in _TOKEN_RE.findall(text):
        cleaned = raw_tok.strip("._")
        if not cleaned:
            continue
        low_full = cleaned.lower()
        if low_full not in _STOPWORDS and len(low_full) > 1:
            tokens.append(low_full)
        for dot_part in cleaned.split("."):
            if not dot_part:
                continue
            step1 = _CAMEL_SPLIT_2.sub(r"\1_\2", dot_part)
            step2 = _CAMEL_SPLIT_1.sub(r"\1_\2", step1)
            for sub in step2.split("_"):
                sub_low = sub.lower()
                if sub_low and sub_low not in _STOPWORDS and len(sub_low) > 1:
                    tokens.append(sub_low)
    return tokens


def split_claim_subqueries(claim_text: str) -> list[str]:
    """Produce the full claim plus meaningful clause sub-queries for multi-component claims."""
    stripped = claim_text.strip()
    if not stripped:
        return []
    parts = [p.strip() for p in _SUBQUERY_SPLIT_RE.split(stripped) if len(p.strip().split()) >= 3]
    queries = [stripped]
    for part in parts:
        if part.lower() != stripped.lower() and part not in queries:
            queries.append(part)
    return queries[:4]


def _build_alias_expansion(inventory: GlobalRepoInventory) -> dict[str, set[str]]:
    """Map canonical module/symbol names to aliases and vice versa across the repo."""
    expansion: dict[str, set[str]] = {}
    for entry in inventory.analysed_files:
        for imp in entry.imports:
            target_tokens = set(split_identifier_tokens(imp.module))
            if imp.name:
                target_tokens.update(split_identifier_tokens(imp.name))
            if imp.alias:
                alias_tokens = set(split_identifier_tokens(imp.alias))
                for tok in target_tokens:
                    expansion.setdefault(tok, set()).update(alias_tokens)
                for a_tok in alias_tokens:
                    expansion.setdefault(a_tok, set()).update(target_tokens)
    return expansion


class SnapshotIsolationError(ValueError):
    """Raised when evidence chunks do not match the target repository snapshot or index."""


class SnapshotIntegrityError(ValueError):
    """Raised when a loaded repository snapshot fails deterministic structural verification."""


def validate_loaded_snapshot(summary: IngestionSummary) -> None:
    """Verify integrity of a loaded snapshot JSON before trusting any paths, ranges, or URLs."""
    inv = summary.inventory
    ref = parse_github_repo_url(inv.repo_url)
    if ref.full_name != inv.repository:
        raise SnapshotIntegrityError(
            f"Inventory repository {inv.repository!r} disagrees with repo_url {inv.repo_url!r}."
        )
    if not re.match(r"^[0-9a-fA-F]{40}$", inv.commit_sha):
        raise SnapshotIntegrityError(f"Invalid commit SHA in loaded snapshot: {inv.commit_sha!r}.")

    expected_snap = compute_snapshot_id(inv.repository, inv.commit_sha)
    if inv.snapshot_id != expected_snap or (summary.snapshot_id and summary.snapshot_id != expected_snap):
        raise SnapshotIntegrityError(
            f"Snapshot ID mismatch in loaded snapshot: expected {expected_snap!r}, got {inv.snapshot_id!r}."
        )

    files_by_path = {entry.file_path: entry for entry in inv.analysed_files}
    seen_ids: set[str] = set()
    for chunk in summary.evidence_chunks:
        if chunk.evidence_id in seen_ids:
            raise SnapshotIntegrityError(f"Duplicate evidence_id {chunk.evidence_id!r} in snapshot.")
        seen_ids.add(chunk.evidence_id)

        if chunk.snapshot_id != expected_snap or chunk.repository != inv.repository or chunk.commit_sha != inv.commit_sha:
            raise SnapshotIntegrityError(f"Chunk {chunk.evidence_id} fails snapshot scope verification.")

        file_entry = files_by_path.get(chunk.file_path)
        if file_entry is None:
            raise SnapshotIntegrityError(
                f"Chunk {chunk.evidence_id} references unknown file {chunk.file_path!r} absent from inventory."
            )
        if chunk.start_line < 1 or chunk.end_line < chunk.start_line or chunk.end_line > file_entry.line_count:
            raise SnapshotIntegrityError(
                f"Chunk {chunk.evidence_id} line range {chunk.start_line}-{chunk.end_line} exceeds "
                f"file line count ({file_entry.line_count}) for {chunk.file_path!r}."
            )
        actual_line_count = len(chunk.content.split("\n"))
        declared_span = chunk.end_line - chunk.start_line + 1
        if actual_line_count != declared_span:
            raise SnapshotIntegrityError(
                f"Chunk {chunk.evidence_id} excerpt has {actual_line_count} lines but declares {declared_span}."
            )
        expected_permalink = build_github_permalink(
            inv.repository, inv.commit_sha, chunk.file_path, chunk.start_line, chunk.end_line
        )
        parsed_link = urlparse(expected_permalink)
        if parsed_link.scheme != "https" or (parsed_link.hostname or "").lower() != "github.com":
            raise SnapshotIntegrityError(f"Regenerated permalink is not a trusted GitHub HTTPS URL: {expected_permalink}")
        if chunk.permalink != expected_permalink:
            raise SnapshotIntegrityError(
                f"Chunk {chunk.evidence_id} permalink {chunk.permalink!r} does not match trusted {expected_permalink!r}."
            )

    expected_index = compute_evidence_index_id(expected_snap, summary.evidence_chunks)
    if not inv.evidence_index_id or inv.evidence_index_id != expected_index:
        raise SnapshotIntegrityError(
            f"Evidence index fingerprint mismatch: expected {expected_index!r}, got {inv.evidence_index_id!r}."
        )
    if summary.evidence_index_id and summary.evidence_index_id != expected_index:
        raise SnapshotIntegrityError("Summary evidence_index_id disagrees with computed index fingerprint.")
    for chunk in summary.evidence_chunks:
        if chunk.evidence_index_id != expected_index:
            raise SnapshotIntegrityError(
                f"Chunk {chunk.evidence_id} evidence_index_id {chunk.evidence_index_id!r} != {expected_index!r}."
            )


class HybridEvidenceRetriever:
    """Deterministic hybrid lexical (TF-IDF) + AST-symbol/import retriever."""

    def __init__(
        self,
        inventory: GlobalRepoInventory,
        chunks: list[EvidenceChunk],
        config: Optional[RetrievalConfig] = None,
    ) -> None:
        self.inventory = inventory
        self.config = config or RetrievalConfig()
        self.snapshot_id = inventory.snapshot_id or compute_snapshot_id(inventory.repository, inventory.commit_sha)
        expected_index_id = compute_evidence_index_id(self.snapshot_id, chunks)
        if inventory.evidence_index_id and inventory.evidence_index_id != expected_index_id:
            raise SnapshotIsolationError(
                f"Inventory evidence_index_id {inventory.evidence_index_id!r} does not match chunks index {expected_index_id!r}."
            )
        self.evidence_index_id = inventory.evidence_index_id or expected_index_id
        self.chunks: list[EvidenceChunk] = []

        for chunk in chunks:
            chunk_snap = chunk.snapshot_id or compute_snapshot_id(chunk.repository, chunk.commit_sha)
            if (
                chunk_snap != self.snapshot_id
                or chunk.repository != inventory.repository
                or chunk.commit_sha != inventory.commit_sha
            ):
                raise SnapshotIsolationError(
                    f"Evidence chunk {chunk.evidence_id} ({chunk.repository}@{chunk.commit_sha}) "
                    f"does not match target snapshot {inventory.repository}@{inventory.commit_sha}."
                )
            if chunk.evidence_index_id and chunk.evidence_index_id != self.evidence_index_id:
                raise SnapshotIsolationError(
                    f"Evidence chunk {chunk.evidence_id} index {chunk.evidence_index_id!r} "
                    f"does not match target index {self.evidence_index_id!r}."
                )
            self.chunks.append(chunk)

        self.alias_map = _build_alias_expansion(inventory)
        self._chunk_symbol_tokens = [set(split_identifier_tokens(" ".join(c.symbols))) for c in self.chunks]
        self._chunk_import_tokens = [set(split_identifier_tokens(" ".join(c.imports))) for c in self.chunks]
        self._chunk_path_tokens = [set(split_identifier_tokens(c.file_path)) for c in self.chunks]

        corpus_docs: list[str] = []
        for chunk in self.chunks:
            sanitized_content, _ = sanitize_text_for_model(chunk.content, chunk.evidence_id, chunk.file_path)
            doc_parts = [
                chunk.file_path,
                " ".join(chunk.symbols),
                " ".join(chunk.symbols),  # mild weight on AST symbols
                " ".join(chunk.imports),
                chunk.evidence_type.value,
                sanitized_content,
            ]
            corpus_docs.append(" ".join(doc_parts))

        if corpus_docs:
            self._vectorizer: Optional[TfidfVectorizer] = TfidfVectorizer(
                tokenizer=split_identifier_tokens,
                token_pattern=None,
                lowercase=False,
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            self._tfidf_matrix = self._vectorizer.fit_transform(corpus_docs)
        else:
            self._vectorizer = None
            self._tfidf_matrix = None

    def _expand_query_tokens(self, query: str) -> set[str]:
        base = set(split_identifier_tokens(query))
        expanded = set(base)
        for tok in base:
            if tok in self.alias_map:
                expanded.update(self.alias_map[tok])
        return expanded

    def _score_query(self, query: str) -> list[tuple[float, float, float]]:
        if not self.chunks or self._vectorizer is None or self._tfidf_matrix is None:
            return []

        q_tokens = self._expand_query_tokens(query)
        if not q_tokens:
            return [(0.0, 0.0, 0.0) for _ in self.chunks]

        expanded_query_text = " ".join(sorted(q_tokens))
        q_vec = self._vectorizer.transform([expanded_query_text])
        lex_scores = cosine_similarity(q_vec, self._tfidf_matrix)[0]

        wants_dep = bool(q_tokens & _DEPENDENCY_QUERY_CUES)
        wants_doc = bool(q_tokens & _DOC_QUERY_CUES)
        wants_test = bool(q_tokens & _TEST_QUERY_CUES)

        scored: list[tuple[float, float, float]] = []
        for idx, chunk in enumerate(self.chunks):
            lex = float(lex_scores[idx])
            sym_overlap = len(q_tokens & self._chunk_symbol_tokens[idx])
            imp_overlap = len(q_tokens & self._chunk_import_tokens[idx])
            path_overlap = len(q_tokens & self._chunk_path_tokens[idx])

            ast_boost = 0.0
            if sym_overlap:
                ast_boost += min(0.30, 0.12 * sym_overlap)
            if imp_overlap:
                ast_boost += min(0.22, 0.10 * imp_overlap)
            if path_overlap:
                ast_boost += min(0.14, 0.07 * path_overlap)

            if wants_dep and chunk.evidence_type == EvidenceType.DEPENDENCY_MANIFEST:
                ast_boost += 0.22
            if wants_doc and chunk.evidence_type == EvidenceType.DOCUMENTATION:
                ast_boost += 0.14
            if chunk.evidence_type == EvidenceType.TEST_CODE:
                ast_boost += 0.10 if wants_test else (-0.04 if lex > 0 else 0.0)

            # Avoid boosting purely on evidence_type when there is zero token/lexical relevance.
            if lex == 0.0 and sym_overlap == 0 and imp_overlap == 0 and path_overlap == 0:
                ast_boost = 0.0

            total = max(0.0, lex + ast_boost)
            scored.append((round(total, 4), round(lex, 4), round(max(0.0, ast_boost), 4)))
        return scored

    def retrieve(self, claim_id: str, query: str, top_k: Optional[int] = None) -> RetrievalResult:
        """Retrieve relevant, deduplicated, sanitized evidence within strict context budget."""
        effective_k = top_k if top_k is not None else self.config.top_k
        sanitized_query, query_redactions = sanitize_text_for_model(
            query, evidence_id=f"claim:{claim_id}", file_path="submitted_claim"
        )
        sub_queries = split_claim_subqueries(sanitized_query)

        if not self.chunks or not sub_queries:
            return RetrievalResult(
                claim_id=claim_id,
                query=sanitized_query,
                snapshot_id=self.snapshot_id,
                evidence_index_id=self.evidence_index_id,
                repository=self.inventory.repository,
                commit_sha=self.inventory.commit_sha,
                sub_queries=sub_queries,
                match_strength="none",
                items=[],
                context_budget_used_chars=0,
                truncated_by_budget=False,
                coverage_limitations=list(self.inventory.analysis_limitations),
            )

        best_per_chunk: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0) for _ in self.chunks]
        for q_idx, sub_q in enumerate(sub_queries):
            weight = 1.0 if q_idx == 0 else 0.9
            scores = self._score_query(sub_q)
            for idx, (tot, lex, boost) in enumerate(scores):
                weighted_tot = round(tot * weight, 4)
                if weighted_tot > best_per_chunk[idx][0]:
                    best_per_chunk[idx] = (weighted_tot, round(lex * weight, 4), round(boost * weight, 4))

        ranked_indices = [
            idx
            for idx, (tot, _, _) in enumerate(best_per_chunk)
            if tot >= self.config.min_score_threshold
        ]
        ranked_indices.sort(key=lambda i: (-best_per_chunk[i][0], self.chunks[i].evidence_id))

        selected_items: list[RetrievedEvidenceItem] = []
        seen_ids: set[str] = set()
        seen_spans: set[tuple[str, int, int]] = set()
        used_chars = 0
        truncated_by_budget = False

        for idx in ranked_indices:
            if len(selected_items) >= effective_k:
                break
            chunk = self.chunks[idx]
            span = (chunk.file_path, chunk.start_line, chunk.end_line)
            if chunk.evidence_id in seen_ids or span in seen_spans:
                continue

            sanitized_excerpt, redactions = sanitize_text_for_model(
                chunk.content, evidence_id=chunk.evidence_id, file_path=chunk.file_path
            )
            # Strict budget check: even the first chunk must NOT bypass max_context_chars.
            if (used_chars + len(sanitized_excerpt)) > self.config.max_context_chars:
                truncated_by_budget = True
                continue

            seen_ids.add(chunk.evidence_id)
            seen_spans.add(span)
            used_chars += len(sanitized_excerpt)
            tot, lex, boost = best_per_chunk[idx]
            all_redactions = list(redactions) + (list(query_redactions) if not selected_items else [])
            selected_items.append(
                RetrievedEvidenceItem(
                    evidence_id=chunk.evidence_id,
                    snapshot_id=self.snapshot_id,
                    evidence_index_id=self.evidence_index_id,
                    repository=chunk.repository,
                    commit_sha=chunk.commit_sha,
                    file_path=chunk.file_path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    excerpt=sanitized_excerpt,
                    raw_score=tot,
                    lexical_score=lex,
                    ast_boost_score=boost,
                    symbols=chunk.symbols,
                    imports=chunk.imports,
                    evidence_type=chunk.evidence_type,
                    permalink=build_github_permalink(
                        self.inventory.repository,
                        self.inventory.commit_sha,
                        chunk.file_path,
                        chunk.start_line,
                        chunk.end_line,
                    ),
                    is_test=chunk.is_test,
                    redactions=all_redactions,
                )
            )

        if not selected_items:
            strength = "none"
        elif selected_items[0].raw_score >= 0.35:
            strength = "strong"
        elif selected_items[0].raw_score >= 0.16:
            strength = "moderate"
        else:
            strength = "weak"

        limitations = list(self.inventory.analysis_limitations)
        if truncated_by_budget and not selected_items:
            limitations.append(
                f"Matching evidence exceeded retrieval max_context_chars ({self.config.max_context_chars}); no chunks fit within budget."
            )
        elif strength == "none":
            limitations.append(
                "No retrieved chunks met the minimum lexical/AST relevance threshold; absence from top retrieval does not prove absence from the repository."
            )
        elif strength == "weak":
            limitations.append(
                "Retrieval match strength is weak; verify against the global repository inventory before concluding absence."
            )

        return RetrievalResult(
            claim_id=claim_id,
            query=sanitized_query,
            snapshot_id=self.snapshot_id,
            evidence_index_id=self.evidence_index_id,
            repository=self.inventory.repository,
            commit_sha=self.inventory.commit_sha,
            sub_queries=sub_queries,
            match_strength=strength,
            items=selected_items,
            context_budget_used_chars=used_chars,
            truncated_by_budget=truncated_by_budget,
            coverage_limitations=limitations,
        )


def format_global_inventory_for_prompt(
    inventory: GlobalRepoInventory,
    max_chars: int = 8000,
) -> tuple[str, list[RedactionNotice]]:
    """Build a compact, sanitized summary of the entire analysed repository snapshot."""
    lines = [
        f"Repository: {inventory.repository} (commit {inventory.commit_sha}, snapshot_id={inventory.snapshot_id}, index_id={inventory.evidence_index_id})",
        f"Coverage: analysed={inventory.files_analysed}/{inventory.files_discovered} files, "
        f"excluded={inventory.files_excluded}, partial_coverage={inventory.partial_coverage}",
        f"Runtime dependencies: {inventory.runtime_dependencies or ['(none declared)']}",
        f"Optional dependencies: {inventory.optional_dependencies or ['(none declared)']}",
        f"Development dependencies: {inventory.dev_dependencies or ['(none declared)']}",
        f"Dependency manifests: {inventory.dependency_manifests or ['(none)']}",
        f"Test files detected (static only; execution unverified): {inventory.test_files or ['(none)']}",
    ]
    if inventory.analysis_limitations:
        lines.append(f"Limitations: {'; '.join(inventory.analysis_limitations)}")

    lines.append("Analysed file symbols & imports:")
    for entry in inventory.analysed_files:
        syms = ", ".join(s.qualified_name for s in entry.symbols[:15])
        if len(entry.symbols) > 15:
            syms += f" (+{len(entry.symbols) - 15} more)"
        imps = ", ".join(
            f"{i.module}.{i.name}" if i.name else i.module for i in entry.imports[:10]
        )
        row = f"- {entry.file_path} [{entry.category}, {entry.line_count}L, {entry.parse_status}]"
        if syms:
            row += f" symbols=[{syms}]"
        if imps:
            row += f" imports=[{imps}]"
        if entry.headings:
            row += f" headings={entry.headings[:6]}"
        lines.append(row)

    if inventory.skipped_files:
        skip_preview = ", ".join(f"{s.file_path}({s.reason})" for s in inventory.skipped_files[:20])
        if len(inventory.skipped_files) > 20:
            skip_preview += f" (+{len(inventory.skipped_files) - 20} more)"
        lines.append(f"Skipped files: {skip_preview}")

    raw_text = "\n".join(lines)
    if len(raw_text) > max_chars:
        raw_text = raw_text[: max_chars - 60] + "\n...[inventory truncated to fit context budget]"

    return sanitize_text_for_model(raw_text, evidence_id="global_inventory", file_path="inventory")
