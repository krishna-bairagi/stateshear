"""Rich terminal renderers for stateshear reports, replay cards, matrices, lint & bench."""

from __future__ import annotations

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from stateshear.demo import DemoOutcome, format_replay_card
from stateshear.models import (
    BenchSummary,
    CompatibilityRow,
    LintReport,
    Verdict,
    VerificationReport,
)


def _verdict_style(verdict: Verdict) -> str:
    if verdict in (Verdict.PROVEN, Verdict.BOUNDED):
        return "bold green"
    if verdict == Verdict.COUNTEREXAMPLE:
        return "bold red"
    if verdict == Verdict.CONTRACT_VIOLATION:
        return "bold magenta"
    return "bold yellow"


def render_verification_report(report: VerificationReport, console: Console | None = None) -> None:
    out = console or Console()
    style = _verdict_style(report.verdict)
    causes = ", ".join(c.value for c in report.causes) if report.causes else "none"
    out.print(
        Panel(
            f"[{style}]{report.verdict.value}[/{style}]  (causes: {causes})\n{report.summary}",
            title="stateshear Verification Report",
            border_style="red" if report.verdict == Verdict.COUNTEREXAMPLE else "green",
        )
    )
    if report.findings:
        tbl = Table(title="Witness Findings (first 12)")
        tbl.add_column("Step", justify="right")
        tbl.add_column("Layer", justify="right")
        tbl.add_column("Beam", justify="right")
        tbl.add_column("Cause")
        tbl.add_column("Expected")
        tbl.add_column("Observed")
        for f in report.findings[:12]:
            tbl.add_row(
                str(f.step_idx),
                str(f.layer_idx),
                str(f.beam_idx),
                f.cause.value,
                f.expected,
                f.observed,
            )
        out.print(tbl)


def render_lint_report(report: LintReport, console: Console | None = None) -> None:
    out = console or Console()
    tbl = Table(
        title=f"stateshear Static Hybrid-Cache Lint ({report.files_scanned} file(s), "
        f"{report.error_count} error(s), {report.warning_count} warning(s))"
    )
    tbl.add_column("Rule")
    tbl.add_column("Severity")
    tbl.add_column("Location")
    tbl.add_column("Message")
    for f in report.findings:
        sev_style = "bold red" if f.severity == "error" else "yellow"
        tbl.add_row(
            f.rule_id,
            f"[{sev_style}]{f.severity.upper()}[/{sev_style}]",
            f"{f.file_path}:{f.line}:{f.col}",
            f.message,
        )
    out.print(tbl)


def render_compatibility_matrix(rows: list[CompatibilityRow], console: Console | None = None) -> None:
    out = console or Console()
    tbl = Table(title="StateShear Live Model x Cache-Behavior Compatibility Matrix (Offline CPU)")
    tbl.add_column("Model Family")
    tbl.add_column("Scenario")
    tbl.add_column("Verdict")
    tbl.add_column("Max Logit Err", justify="right")
    tbl.add_column("Causes")
    for r in rows:
        st = _verdict_style(r.verdict)
        tbl.add_row(
            r.model_family,
            r.scenario,
            f"[{st}]{r.verdict.value}[/{st}]",
            f"{r.max_logit_err:.6f}" if r.max_logit_err is not None else "-",
            ", ".join(c.value for c in r.causes) or "none",
        )
    out.print(tbl)


def render_bench_summary(summary: BenchSummary, console: Console | None = None) -> None:
    out = console or Console()
    tbl = Table(
        title=f"StateShearBench ({summary.passed_cases}/{summary.total_cases} passed in {summary.total_elapsed_ms:.1f} ms)"
    )
    tbl.add_column("ID")
    tbl.add_column("Category")
    tbl.add_column("Expected")
    tbl.add_column("Observed")
    tbl.add_column("Status")
    tbl.add_column("ms", justify="right")
    tbl.add_column("Description")
    for r in summary.results:
        st = "[green]PASS[/green]" if r.passed else "[red]FAIL[/red]"
        tbl.add_row(
            r.case_id,
            r.category,
            r.expected_verdict.value,
            r.observed_verdict.value,
            st,
            f"{r.elapsed_ms:.2f}",
            r.description,
        )
    out.print(tbl)
    out.print(
        f"Metrics: TP={summary.true_positives}  FP={summary.false_positives}  "
        f"TN={summary.true_negatives}  FN={summary.false_negatives}  "
        f"UNKNOWN={summary.unknown_matched}/{summary.unknown_expected}  "
        f"CONTRACT={summary.contract_matched}/{summary.contract_expected}"
    )


def render_demo_outcome(outcome: DemoOutcome, console: Console | None = None) -> None:
    out = console or Console()
    out.print(
        Panel(
            "stateshear — Hybrid SSM / Linear-Attention / Mamba-2 / Qwen3-Next Cache Verifier\n"
            "Zero GPUs • Exact Integer Horizon Lattice • Exact Fraction Semigroup • 3-Way Padding Diagnosis",
            border_style="cyan",
        )
    )
    out.print(
        Panel(
            format_replay_card(
                outcome.qwen3_shear_report.substates,
                outcome.qwen3_shear_report.causes,
            ),
            title="1. Qwen3-Next / Qwen3.5 Rollback Time-Shear (prefill 3 -> draft +3 -> crop -1)",
            border_style="red",
        )
    )
    out.print("\n[bold]2. Beam reorder_cache([1, 0]) + crop(-1) Stale History Graft:[/bold]")
    render_verification_report(outcome.beam_graft_report, out)

    out.print("\n[bold]3. 3-Way Physical Right-Padding Diagnosis (Conv1d + dt_bias decay):[/bold]")
    render_verification_report(outcome.padding_decay_report, out)

    out.print("\n[bold]4. Exact Rational Fraction Semigroup Proof:[/bold]")
    render_verification_report(outcome.exact_semigroup_report, out)

    sw = outcome.bounded_sweep
    m = outcome.minimization
    out.print(
        Panel(
            f"Bounded Sweep: {sw.verdict.value} ({sw.passing_schedules}/{sw.total_schedules} rollback partitions clean in {sw.elapsed_ms:.1f} ms)\n"
            f"Zeller ddmin: shrunk {m.original_ops} ops -> {m.minimized_ops} ops in {m.probes_executed} probes "
            f"(preserved {[c.value for c in m.preserved_causes]})",
            title="5. Exhaustive Bounded Sweep & Fixpoint Zeller ddmin",
            border_style="magenta",
        )
    )
    out.print("\n[bold]6. Static Non-Executing Hybrid-Cache AST Linter:[/bold]")
    render_lint_report(LintReport(files_scanned=1, findings=outcome.lint_findings), out)
