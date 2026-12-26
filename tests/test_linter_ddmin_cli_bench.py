"""Tests for AST linter, ddmin + python -O reproducer, CLI exit codes, HTML/SARIF, testing helpers & bench."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from stateshear.bench.suite import run_benchmark
from stateshear.cli import app
from stateshear.demo import run_demo
from stateshear.lint.hybrid_linter import lint_path, lint_source
from stateshear.models import CacheOp, CacheOpKind, ShearCause, Verdict
from stateshear.report.exports import (
    lint_report_to_sarif,
    render_html_report,
    verification_report_to_sarif,
)
from stateshear.testing import (
    assert_conv_window_provenance,
    assert_hybrid_schedule_clean,
    assert_padding_stutter_frozen,
)

runner = CliRunner()


def test_stateshear_bench_26_of_26_exact_causes() -> None:
    summary = run_benchmark()
    assert summary.total_cases == 26
    assert summary.passed_cases == 26, [r for r in summary.results if not r.passed]
    assert summary.failed_cases == 0
    assert summary.false_positives == 0
    assert summary.false_negatives == 0
    assert summary.unknown_matched == summary.unknown_expected == 4
    assert summary.contract_matched == summary.contract_expected == 2


def test_demo_ddmin_and_standalone_reproducer_survives_python_O(tmp_path: Path) -> None:
    outcome = run_demo()
    assert outcome.qwen3_shear_report.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.HYBRID_HORIZON_SHEAR in outcome.qwen3_shear_report.causes
    assert outcome.beam_graft_report.verdict == Verdict.COUNTEREXAMPLE
    assert ShearCause.BEAM_HISTORY_UNREORDERED in outcome.beam_graft_report.causes
    assert outcome.padding_decay_report.verdict == Verdict.COUNTEREXAMPLE
    assert outcome.exact_semigroup_report.verdict == Verdict.PROVEN
    assert outcome.bounded_sweep.verdict == Verdict.BOUNDED
    assert outcome.minimization.minimized_ops <= outcome.minimization.original_ops

    script = tmp_path / "repro.py"
    script.write_text(outcome.minimization.reproducer_code, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-O", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "REPRODUCED STATESHEAR FAILURE" in proc.stdout


def test_cli_replay_sweep_minimize_lint_and_reports(tmp_path: Path) -> None:
    # replay qwen3-next -> exit 1 (COUNTEREXAMPLE) + HTML + SARIF
    html_p = tmp_path / "rep.html"
    sarif_p = tmp_path / "rep.sarif"
    r1 = runner.invoke(app, ["replay", "qwen3-next", "--html-out", str(html_p), "--sarif-out", str(sarif_p)])
    assert r1.exit_code == 1
    assert "HYBRID_HORIZON_SHEAR" in html_p.read_text(encoding="utf-8")
    sarif = json.loads(sarif_p.read_text(encoding="utf-8"))
    assert sarif["version"] == "2.1.0"
    assert len(sarif["runs"][0]["results"]) >= 1

    # replay qwen3-next-fixed -> exit 0 (PROVEN)
    r0 = runner.invoke(app, ["replay", "qwen3-next-fixed", "--json"])
    assert r0.exit_code == 0
    assert json.loads(r0.stdout)["verdict"] == "PROVEN"

    # replay unknown preset -> exit 2 (ERROR)
    r2 = runner.invoke(app, ["replay", "nope"])
    assert r2.exit_code == 2

    # Unwritable --sarif-out -> exit 2 (never exit 1!)
    r_io = runner.invoke(app, ["replay", "qwen3-next-fixed", "--sarif-out", str(tmp_path)])
    assert r_io.exit_code == 2

    # sweep clean -> exit 0; sweep keep=0 -> exit 1
    assert runner.invoke(app, ["sweep", "--max-added", "4"]).exit_code == 0
    assert runner.invoke(app, ["sweep", "--max-added", "4", "--keep", "0"]).exit_code == 1

    # lint hidden parent dir + syntax error -> SS000 -> exit 2
    hidden = tmp_path / ".work" / "pkg"
    hidden.mkdir(parents=True)
    (hidden / "bad.py").write_text("def broken(:\n", encoding="utf-8")
    rep = lint_path(hidden)
    assert rep.files_scanned == 1
    assert rep.parse_errors == 1
    assert runner.invoke(app, ["lint", str(hidden)]).exit_code == 2

    # HTML XSS escaping + SARIF lint
    xss = render_html_report(
        run_demo().qwen3_shear_report.model_copy(update={"summary": "<script>alert(1)</script>"})
    )
    assert "<script>" not in xss and "&lt;script&gt;" in xss
    assert lint_report_to_sarif(rep)["version"] == "2.1.0"
    assert verification_report_to_sarif(run_demo().exact_semigroup_report)["version"] == "2.1.0"


def test_pytest_contract_helpers_and_linter_rules() -> None:
    assert_hybrid_schedule_clean(
        [
            CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
            CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
            CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
        ]
    )
    with pytest.raises(AssertionError, match="HYBRID_HORIZON_SHEAR"):
        from stateshear.horizon.automaton import HybridCacheConfig

        assert_hybrid_schedule_clean(
            [
                CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
                CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
                CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
            ],
            HybridCacheConfig(recurrent_states_to_keep=0),
        )

    assert_padding_stutter_frozen(
        np.array([1, 1, 0], dtype=np.int64),
        recurrent_states=np.array([[0.0], [1.0], [2.0], [2.0]]),
    )
    assert_conv_window_provenance(
        np.array([1, 1, 1, 1], dtype=np.int64),
        np.array([2, 3, 4], dtype=np.int64),
    )

    findings = lint_source(
        """\
def reorder_cache(self, beam_idx):
    self.conv_states = self.conv_states[:]
    self.recurrent_states = self.recurrent_states[:]
""",
        "bad_cache.py",
    )
    rules = {f.rule_id for f in findings}
    assert {"SS002", "SS004"}.issubset(rules)
