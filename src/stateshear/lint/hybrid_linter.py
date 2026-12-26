"""Non-executing Python AST hybrid-cache & SSM glue linter (SS000-SS005).

Zero code execution; safe on untrusted Python repositories (including deep AST recursion
protection -> `SS000`). Uses real AST node inspection (`ast.Attribute`, `ast.Name`,
`ast.Call`, `ast.Assign`, `ast.Subscript`) rather than docstring/string substring matching,
preventing both docstring-bypass false negatives and read-only/advanced-indexing false positives!
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Literal

from stateshear.models import LintFinding, LintReport

_LINE_SPLIT_RE = re.compile(r"\r\n|\r|\n")


def _snippet(lines: list[str], lineno: int) -> str:
    if 1 <= lineno <= len(lines):
        return lines[lineno - 1].strip()
    return ""


def _collect_code_identifiers(node: ast.AST) -> tuple[set[str], set[str], set[str], bool]:
    """Collect `(all_names_and_attrs, written_attrs, called_names, has_subscript_index)` ignoring docstrings/strings."""
    names: set[str] = set()
    written_attrs: set[str] = set()
    called: set[str] = set()
    has_advanced_copy = False

    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.add(sub.attr)
            if isinstance(sub.ctx, ast.Store):
                written_attrs.add(sub.attr)
        elif isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Attribute):
                called.add(sub.func.attr)
                if sub.func.attr in ("index_select", "clone", "copy", "gather", "to"):
                    has_advanced_copy = True
            elif isinstance(sub.func, ast.Name):
                called.add(sub.func.id)
                if sub.func.id in ("index_select", "gather"):
                    has_advanced_copy = True
        elif isinstance(sub, ast.Assign):
            # Detect mutation of self.conv_states[...] or self.conv_states = ...
            for tgt in sub.targets:
                if isinstance(tgt, ast.Attribute):
                    written_attrs.add(tgt.attr)
                elif isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Attribute):
                    written_attrs.add(tgt.value.attr)
            # Detect safe advanced indexing copy on RHS: `x[beam_idx]` (where index is a Name/Call, not a Slice!)
            if isinstance(sub.value, ast.Subscript) and not isinstance(sub.value.slice, ast.Slice):
                has_advanced_copy = True
            if (
                isinstance(sub.value, ast.ListComp)
                and isinstance(sub.value.elt, ast.Subscript)
                and not isinstance(sub.value.elt.slice, ast.Slice)
            ):
                has_advanced_copy = True

    return names, written_attrs, called, has_advanced_copy


class _HybridCacheLintVisitor(ast.NodeVisitor):
    """AST-node-aware static visitor for SS001-SS005."""

    def __init__(self, lines: list[str], file_path: str) -> None:
        self.lines = lines
        self.file_path = file_path
        self.findings: list[LintFinding] = []
        self._seen: set[tuple[str, int, int]] = set()
        self._class_stack: list[str] = []

    def _emit(
        self,
        rule_id: str,
        severity: Literal["error", "warning"],
        node: ast.AST,
        message: str,
        remediation: str,
    ) -> None:
        line = int(getattr(node, "lineno", 1))
        col = int(getattr(node, "col_offset", 0))
        key = (rule_id, line, col)
        if key in self._seen:
            return
        self._seen.add(key)
        self.findings.append(
            LintFinding(
                rule_id=rule_id,
                severity=severity,
                file_path=self.file_path,
                line=line,
                col=col,
                message=message,
                snippet=_snippet(self.lines, line),
                remediation=remediation,
            )
        )

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_stack.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._class_stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        names, written_attrs, called, has_advanced_copy = _collect_code_identifiers(node)
        fname = node.name
        mutates_live_state = bool(written_attrs & {"conv_states", "recurrent_states"})
        mentions_history_code = any(
            h in names or h in called
            for h in ("recurrent_states_history", "past_recurrent", "_reorder_history", "reorder_history")
        )

        # SS002: reorder_cache / _reorder_cache mutates live states without touching history in AST code
        if fname in ("reorder_cache", "_reorder_cache") and mutates_live_state and not mentions_history_code:
            self._emit(
                "SS002",
                "warning",
                node,
                "reorder_cache() reorders live conv_states/recurrent_states without reordering "
                "recurrent_states_history; subsequent crop(-k) will graft the wrong beam's state.",
                "Also index_select(0, beam_idx) every snapshot stored in `recurrent_states_history`.",
            )

        # SS004: reorder_cache mutates live states via shallow slice/alias without copy/index_select/advanced-index
        if fname in ("reorder_cache", "_reorder_cache") and mutates_live_state and not has_advanced_copy:
            self._emit(
                "SS004",
                "warning",
                node,
                "reorder_cache() mutates beam cache slots without index_select/clone/advanced-indexing; "
                "duplicated beam indices may alias the same underlying mutable tensor storage.",
                "Use `tensor.index_select(0, beam_idx)` or `.clone()` to guarantee disjoint beam storage.",
            )

        # SS005: crop() adjusts cumulative_length/seq_len while popping recurrent_states_history without length check
        has_assert_stmt = any(isinstance(sub, ast.Assert) for sub in ast.walk(node))
        if (
            fname == "crop"
            and "recurrent_states_history" in names
            and bool(names & {"cumulative_length", "cumulative_length_linear", "seq_len"})
            and not has_assert_stmt
            and "len" not in called
        ):
            self._emit(
                "SS005",
                "warning",
                node,
                "crop() adjusts length metadata independently of recurrent_states_history depth; "
                "multi-token forward snapshots can cause reported length to disagree with restored recurrent state.",
                "Verify snapshot token horizon matches requested crop depth before restoring.",
            )

        # SS001: update_recurrent_state inside chunked/gated-delta forward without intermediate-state recording
        lower_names = {n.lower() for n in names}
        if (
            "update_recurrent_state" in called
            and any("chunk" in n or "gated_delta" in n for n in lower_names)
            and "recurrent_states_to_keep" not in names
            and not any("intermediate" in n for n in lower_names)
        ):
            for sub in ast.walk(node):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "update_recurrent_state"
                ):
                    self._emit(
                        "SS001",
                        "warning",
                        sub,
                        "update_recurrent_state() called in chunked linear-attention forward without "
                        "recording intermediate per-token states; crop(-k) after a multi-token chunk will time-shear.",
                        "Pass `recurrent_states_to_keep` intermediate states or record per-token recurrent snapshots.",
                    )

        # SS003: masking hidden_states before conv/SSM scan while computing dt/softplus without masking dt
        if (
            bool(names & {"conv_states", "ssm_states", "recurrent_states"})
            and "attention_mask" in names
            and any("conv1d" in n or "causal_conv" in n for n in lower_names)
            and bool(names & {"dt_bias", "softplus"} or called & {"softplus"})
            and not bool(called & {"masked_fill", "where"})
        ):
            self._emit(
                "SS003",
                "warning",
                node,
                "SSM/Conv1d layer applies attention_mask to inputs while computing dt/softplus "
                "without freezing conv_states or dt decay gate on padded tokens (risk of PAD_NONZERO_DT_DECAY).",
                "Freeze both `conv_states` shift and `dt` (set A_t=I, B_t=0) wherever `attention_mask == 0`.",
            )

        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_func(node)


def lint_source(source: str | bytes, file_path: str = "<string>") -> list[LintFinding]:
    """Lint Python source text or raw bytes (honoring PEP 263 cookies) without executing code."""
    try:
        tree = ast.parse(source, filename=file_path)
        text = source.decode("utf-8", errors="replace") if isinstance(source, bytes) else source
        lines = _LINE_SPLIT_RE.split(text)
        visitor = _HybridCacheLintVisitor(lines, file_path)
        visitor.visit(tree)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        line = int(getattr(exc, "lineno", 1) or 1)
        raw_offset = int(getattr(exc, "offset", 1) or 1)
        col_zero_based = max(0, raw_offset - 1)
        return [
            LintFinding(
                rule_id="SS000",
                severity="error",
                file_path=file_path,
                line=max(1, line),
                col=col_zero_based,
                message=f"Failed to parse or traverse Python file: {type(exc).__name__}: {exc}",
                remediation="Verify Python syntax/version compatibility or reduce expression nesting depth.",
            )
        ]

    visitor.findings.sort(key=lambda f: (f.file_path, f.line, f.col, f.rule_id))
    return visitor.findings


def lint_path(path: Path) -> LintReport:
    """Lint a Python file or recursively lint `.py` files under a directory (relative dot-filter)."""
    files: list[Path] = []
    if path.is_file():
        if path.suffix == ".py":
            files.append(path)
    elif path.is_dir():
        for p in sorted(path.rglob("*.py")):
            rel_parts = p.relative_to(path).parts
            if any(part.startswith(".") or part == "__pycache__" for part in rel_parts[:-1]):
                continue
            files.append(p)
    else:
        raise FileNotFoundError(f"Path not found: {path}")

    all_findings: list[LintFinding] = []
    parse_errors = 0
    for f in files:
        try:
            raw = f.read_bytes()
        except OSError as exc:
            parse_errors += 1
            all_findings.append(
                LintFinding(
                    rule_id="SS000",
                    severity="error",
                    file_path=str(f),
                    line=1,
                    col=0,
                    message=f"Failed to read file: {exc}",
                    remediation="Ensure file is readable.",
                )
            )
            continue
        file_findings = lint_source(raw, str(f))
        if any(ff.rule_id == "SS000" for ff in file_findings):
            parse_errors += 1
        all_findings.extend(file_findings)

    return LintReport(
        files_scanned=len(files),
        parse_errors=parse_errors,
        findings=all_findings,
    )
