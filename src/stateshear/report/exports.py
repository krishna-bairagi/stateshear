"""XSS-safe HTML report renderer and SARIF 2.1.0 serializer for stateshear."""

from __future__ import annotations

import html
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

from stateshear.models import LintReport, Verdict, VerificationReport

_HTML_CAP = 50

_RULE_DESCS: dict[str, str] = {
    "SS000": "Python file parse, encoding, or AST traversal failure during static hybrid-cache lint.",
    "SS001": "Single-tensor update_recurrent_state in chunked forward risks crop(-k) time-shear.",
    "SS002": "reorder_cache reorders live states without reordering recurrent_states_history.",
    "SS003": "SSM/Conv1d layer masks inputs without freezing conv_states or dt decay on padding.",
    "SS004": "reorder_cache mutates beam slots without index_select/clone (storage alias risk).",
    "SS005": "crop() decrements length counter independently of recurrent snapshot history depth.",
}


def render_html_report(report: VerificationReport) -> str:
    """Render a standalone, HTML-escaped verification report including substate horizons."""
    color = {
        Verdict.PROVEN: "#16a34a",
        Verdict.BOUNDED: "#16a34a",
        Verdict.COUNTEREXAMPLE: "#dc2626",
        Verdict.UNKNOWN: "#ca8a04",
        Verdict.CONTRACT_VIOLATION: "#9333ea",
    }[report.verdict]
    causes = ", ".join(html.escape(c.value) for c in report.causes) or "none"
    omitted = max(0, len(report.findings) - _HTML_CAP)
    rows = "".join(
        f"<tr><td>{f.step_idx}</td><td>{f.layer_idx}</td><td>{f.beam_idx}</td>"
        f"<td><code>{html.escape(f.cause.value)}</code></td>"
        f"<td><code>{html.escape(f.expected)}</code></td>"
        f"<td><code>{html.escape(f.observed)}</code></td>"
        f"<td>{html.escape(f.detail)}</td></tr>"
        for f in report.findings[:_HTML_CAP]
    )
    note = f"<p><em>... and {omitted} more finding(s) omitted.</em></p>" if omitted else ""
    table = (
        "<h2>Findings</h2><table><thead><tr><th>Step</th><th>Layer</th><th>Beam</th><th>Cause</th>"
        f"<th>Expected</th><th>Observed</th><th>Detail</th></tr></thead><tbody>{rows}</tbody></table>{note}"
        if rows
        else ""
    )
    sub_rows = "".join(
        f"<tr><td>{s.layer_idx}</td><td><code>{html.escape(s.layer_kind.value)}</code></td>"
        f"<td>{s.beam_idx}</td><td>{s.expected_horizon}</td>"
        f"<td>{s.kv_horizon if s.kv_horizon is not None else '-'}</td>"
        f"<td>{s.conv_horizon if s.conv_horizon is not None else '-'}</td>"
        f"<td>{s.recurrent_horizon if s.recurrent_horizon is not None else '-'}</td>"
        f"<td>{s.reported_seq_length if s.reported_seq_length is not None else '-'}</td></tr>"
        for s in report.substates[:_HTML_CAP]
    )
    sub_table = (
        "<h2>Substate Horizons</h2><table><thead><tr><th>Layer</th><th>Kind</th><th>Beam</th>"
        "<th>Expected</th><th>KV</th><th>Conv1d</th><th>Recurrent</th><th>Reported</th></tr></thead>"
        f"<tbody>{sub_rows}</tbody></table>"
        if sub_rows
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8" /><title>stateshear Report</title>
<style>body{{font-family:-apple-system,sans-serif;margin:2rem;color:#111827}}.badge{{display:inline-block;padding:.3rem .7rem;border-radius:.35rem;color:#fff;font-weight:700;background:{color}}}table{{border-collapse:collapse;width:100%;margin-top:1rem;font-size:.9rem}}th,td{{border:1px solid #e5e7eb;padding:.45rem .6rem;text-align:left}}th{{background:#f3f4f6}}code{{background:#f3f4f6;padding:.1rem .3rem;border-radius:.25rem}}</style>
</head><body>
<h1>stateshear Verification Report</h1>
<p><span class="badge">{html.escape(report.verdict.value)}</span> &nbsp; Causes: <code>{causes}</code></p>
<p>{html.escape(report.summary)}</p>
{sub_table}
{table}
</body></html>
"""


def _artifact_location(raw: str, *, base_dir: Path | None = None) -> dict[str, str]:
    """Build a valid SARIF 2.1.0 artifactLocation preserving relative or file:// URI semantics."""
    normalized = raw.replace("\\", "/")
    p = Path(normalized)
    if p.is_absolute():
        root = (base_dir or Path.cwd()).resolve()
        try:
            rel = p.resolve().relative_to(root).as_posix()
            return {"uri": quote(rel, safe="/:@-._~"), "uriBaseId": "%SRCROOT%"}
        except ValueError:
            return {"uri": p.resolve().as_uri()}
    rel_clean = os.path.normpath(normalized).replace("\\", "/")
    return {"uri": quote(rel_clean, safe="/:@-._~"), "uriBaseId": "%SRCROOT%"}


def lint_report_to_sarif(
    report: LintReport,
    version: str = "0.1.0",
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    rules: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for f in report.findings:
        rules.setdefault(
            f.rule_id,
            {
                "id": f.rule_id,
                "shortDescription": {"text": _RULE_DESCS.get(f.rule_id, f.rule_id)},
                "help": {"text": f.remediation or f.message},
            },
        )
        results.append(
            {
                "ruleId": f.rule_id,
                "level": "error" if f.severity == "error" else "warning",
                "message": {"text": f.message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": _artifact_location(f.file_path, base_dir=base_dir),
                            "region": {"startLine": f.line, "startColumn": f.col + 1},
                        }
                    }
                ],
            }
        )
    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "stateshear",
                        "version": version,
                        "informationUri": "https://github.com/krishna-bairagi/stateshear",
                        "rules": list(rules.values()),
                    }
                },
                "invocations": [
                    {
                        "executionSuccessful": report.parse_errors == 0,
                        "properties": {
                            "files_scanned": report.files_scanned,
                            "parse_errors": report.parse_errors,
                        },
                    }
                ],
                "results": results,
            }
        ],
    }


def verification_report_to_sarif(
    report: VerificationReport,
    artifact_uri: str = "schedule.json",
    version: str = "0.1.0",
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    loc = _artifact_location(artifact_uri, base_dir=base_dir)
    rules: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    emitted: set[str] = set()

    for f in report.findings:
        rid = f.cause.value
        emitted.add(rid)
        lvl = "error" if report.verdict == Verdict.COUNTEREXAMPLE else "warning"
        rules.setdefault(rid, {"id": rid, "shortDescription": {"text": rid}})
        results.append(
            {
                "ruleId": rid,
                "level": lvl,
                "message": {"text": f.detail},
                "locations": [
                    {
                        "physicalLocation": {"artifactLocation": loc},
                        "logicalLocations": [
                            {
                                "name": f"step[{f.step_idx}].layer[{f.layer_idx}].beam[{f.beam_idx}]",
                                "kind": "cache-state",
                            }
                        ],
                    }
                ],
            }
        )

    for c in report.causes:
        if c.value in emitted:
            continue
        rid = c.value
        rules.setdefault(rid, {"id": rid, "shortDescription": {"text": rid}})
        results.append(
            {
                "ruleId": rid,
                "level": "warning" if report.verdict != Verdict.COUNTEREXAMPLE else "error",
                "message": {"text": report.summary or f"{report.verdict.value}: {rid}"},
                "locations": [{"physicalLocation": {"artifactLocation": loc}}],
            }
        )

    if report.verdict == Verdict.UNKNOWN and not results:
        rid = "VERIFICATION_UNKNOWN"
        rules.setdefault(rid, {"id": rid, "shortDescription": {"text": "Verification abstained (UNKNOWN)"}})
        results.append(
            {
                "ruleId": rid,
                "level": "note",
                "message": {"text": report.summary or "Verification returned UNKNOWN."},
                "locations": [{"physicalLocation": {"artifactLocation": loc}}],
            }
        )

    return {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": "stateshear",
                        "version": version,
                        "informationUri": "https://github.com/krishna-bairagi/stateshear",
                        "rules": list(rules.values()),
                    }
                },
                "invocations": [
                    {
                        # Tool execution succeeded (counterexamples are valid analysis results, not tool crashes!)
                        "executionSuccessful": True,
                        "properties": {
                            "verdict": report.verdict.value,
                            "causes": [c.value for c in report.causes],
                        },
                    }
                ],
                "results": results,
            }
        ],
    }


def dumps_sarif(doc: dict[str, Any]) -> str:
    return json.dumps(doc, indent=2)
