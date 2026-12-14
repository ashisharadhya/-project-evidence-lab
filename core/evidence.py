"""Deterministic AST and text-based evidence extraction (no code execution)."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import PurePosixPath
from typing import Optional
from urllib.parse import quote

from core.ingestion import is_test_file_path
from core.schemas import (
    EvidenceChunk,
    EvidenceType,
    FileInventoryEntry,
    GlobalRepoInventory,
    ImportRecord,
    ParseFailureRecord,
    SkippedFileRecord,
    SymbolRecord,
)

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_REQ_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
_PEP508_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

MAX_WINDOW_LINES = 50
LARGE_CLASS_THRESHOLD = 60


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
) -> None:
    for s_line, e_line in _chunk_line_ranges(lines, start_line, end_line):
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


def _extract_python_file(
    file_path: str,
    content: str,
    size_bytes: int,
    is_test: bool,
) -> tuple[FileInventoryEntry, list[dict[str, object]], Optional[ParseFailureRecord]]:
    lines = content.splitlines()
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
            raw_chunks.append(
                {
                    "file_path": file_path,
                    "start_line": s_line,
                    "end_line": e_line,
                    "content": _slice_lines(lines, s_line, e_line),
                    "evidence_type": EvidenceType.TEST_CODE if is_test else EvidenceType.PYTHON_FUNCTION,
                    "symbols": [node.name],
                    "imports": _referenced_imports(node, bound_map),
                    "is_test": is_test,
                }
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
                    raw_chunks.append(
                        {
                            "file_path": file_path,
                            "start_line": m_start,
                            "end_line": m_end,
                            "content": _slice_lines(lines, m_start, m_end),
                            "evidence_type": EvidenceType.TEST_CODE if is_test else EvidenceType.PYTHON_METHOD,
                            "symbols": [f"{node.name}.{method.name}"],
                            "imports": _referenced_imports(method, bound_map),
                            "is_test": is_test,
                        }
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
    lines = content.splitlines()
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


def _parse_dependencies(file_path: str, content: str) -> list[str]:
    lower_name = PurePosixPath(file_path).name.lower()
    deps: list[str] = []

    if lower_name == "pyproject.toml":
        try:
            data = tomllib.loads(content)
            project = data.get("project", {})
            if isinstance(project, dict):
                for raw_dep in project.get("dependencies", []) or []:
                    if isinstance(raw_dep, str):
                        m = _PEP508_NAME_RE.match(raw_dep)
                        if m:
                            deps.append(m.group(1))
                opt_deps = project.get("optional-dependencies", {}) or {}
                if isinstance(opt_deps, dict):
                    for group_list in opt_deps.values():
                        if isinstance(group_list, list):
                            for raw_dep in group_list:
                                if isinstance(raw_dep, str):
                                    m = _PEP508_NAME_RE.match(raw_dep)
                                    if m:
                                        deps.append(m.group(1))
        except tomllib.TOMLDecodeError:
            pass
    elif lower_name.startswith("requirements") and lower_name.endswith(".txt"):
        for line in content.splitlines():
            stripped = line.split("#", 1)[0].strip()
            if not stripped or stripped.startswith(("-", "--")):
                continue
            m = _REQ_NAME_RE.match(stripped)
            if m:
                deps.append(m.group(1))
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
                                    deps.append(m.group(1))
        except SyntaxError:
            pass

    seen: set[str] = set()
    unique_deps: list[str] = []
    for dep in deps:
        norm = dep.lower()
        if norm not in seen:
            seen.add(norm)
            unique_deps.append(dep)
    return unique_deps


def _extract_manifest_file(
    file_path: str,
    content: str,
    size_bytes: int,
) -> tuple[FileInventoryEntry, list[dict[str, object]]]:
    lines = content.splitlines()
    line_count = len(lines)
    deps = _parse_dependencies(file_path, content)
    raw_chunks: list[dict[str, object]] = []
    if line_count > 0:
        _emit_windowed_chunks(
            raw_chunks=raw_chunks,
            lines=lines,
            file_path=file_path,
            start_line=1,
            end_line=line_count,
            evidence_type=EvidenceType.DEPENDENCY_MANIFEST,
            symbols=deps[:20],
            imports=[],
            is_test=False,
        )

    entry = FileInventoryEntry(
        file_path=file_path,
        category="manifest",
        line_count=line_count,
        size_bytes=size_bytes,
        dependencies=deps,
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
    analysed_entries: list[FileInventoryEntry] = []
    parse_failures: list[ParseFailureRecord] = []
    raw_chunks: list[dict[str, object]] = []
    test_files: list[str] = []
    manifest_files: list[str] = []
    discovered_deps_set: set[str] = set()
    discovered_deps: list[str] = []
    limitations = list(initial_limitations or [])

    for file_path in sorted(files.keys()):
        content = files[file_path]
        size_bytes = len(content.encode("utf-8"))
        suffix = PurePosixPath(file_path).suffix.lower()

        if _is_manifest_file(file_path):
            entry, chunks = _extract_manifest_file(file_path, content, size_bytes)
            manifest_files.append(file_path)
            for dep in entry.dependencies:
                if dep.lower() not in discovered_deps_set:
                    discovered_deps_set.add(dep.lower())
                    discovered_deps.append(dep)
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

    inventory = GlobalRepoInventory(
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
    )
    return inventory, evidence_chunks
