"""Typer CLI for stateshear with strict exit codes (2 > 1 > 4 > 3 > 0) and atomic file writes."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Literal

import typer
from rich.console import Console
from rich.panel import Panel

from stateshear.bench.suite import run_benchmark
from stateshear.demo import format_replay_card, run_demo
from stateshear.horizon.automaton import (
    HybridCacheConfig,
    enumerate_rollback_schedules,
    simulate_hybrid_schedule,
)
from stateshear.horizon.trace_verify import verify_captured_rollback_npz
from stateshear.lint.hybrid_linter import lint_path
from stateshear.minimizer.ddmin import minimize_failing_schedule
from stateshear.models import (
    CacheOp,
    CacheOpKind,
    Verdict,
    VerificationReport,
)
from stateshear.report.exports import (
    dumps_sarif,
    lint_report_to_sarif,
    render_html_report,
    verification_report_to_sarif,
)
from stateshear.report.terminal import (
    render_bench_summary,
    render_compatibility_matrix,
    render_demo_outcome,
    render_lint_report,
)

app = typer.Typer(
    name="stateshear",
    help="Catch hybrid LLM (SSM / Mamba-2 / Gated-DeltaNet / Qwen3-Next) recurrent-state time-shear & padding decay.",
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

# Exit codes: 0=PROVEN/BOUNDED, 1=COUNTEREXAMPLE, 2=ERROR, 3=UNKNOWN, 4=CONTRACT_VIOLATION
EXIT_OK = 0
EXIT_COUNTEREXAMPLE = 1
EXIT_ERROR = 2
EXIT_UNKNOWN = 3
EXIT_CONTRACT = 4


def _print_error(prefix: str, exc: Exception) -> None:
    """Safely emit errors to stderr with Rich markup disabled so `[...]` never triggers MarkupError."""
    Console(stderr=True, markup=False).print(f"{prefix}: {exc}")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".stateshear_tmp_")
    fd_owned = True
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fd_owned = False
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if fd_owned:
            os.close(fd)
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _verdict_exit(verdict: Verdict) -> int:
    if verdict in (Verdict.PROVEN, Verdict.BOUNDED):
        return EXIT_OK
    if verdict == Verdict.COUNTEREXAMPLE:
        return EXIT_COUNTEREXAMPLE
    if verdict == Verdict.CONTRACT_VIOLATION:
        return EXIT_CONTRACT
    return EXIT_UNKNOWN


def _aggregate_verdicts_exit(verdicts: list[Verdict]) -> int:
    """Aggregate multiple verdicts using strict precedence: COUNTEREXAMPLE(1) > CONTRACT(4) > UNKNOWN(3) > OK(0)."""
    if any(v == Verdict.COUNTEREXAMPLE for v in verdicts):
        return EXIT_COUNTEREXAMPLE
    if any(v == Verdict.CONTRACT_VIOLATION for v in verdicts):
        return EXIT_CONTRACT
    if any(v == Verdict.UNKNOWN for v in verdicts):
        return EXIT_UNKNOWN
    return EXIT_OK


def _panel_border(verdict: Verdict) -> str:
    if verdict in (Verdict.PROVEN, Verdict.BOUNDED):
        return "green"
    if verdict == Verdict.COUNTEREXAMPLE:
        return "red"
    if verdict == Verdict.CONTRACT_VIOLATION:
        return "magenta"
    return "yellow"


@app.command()
def demo(
    emit_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Run the <100ms zero-GPU hybrid time-shear, beam-graft & padding-decay demo."""
    try:
        outcome = run_demo()
        if emit_json:
            payload = {
                "qwen3_shear": outcome.qwen3_shear_report.model_dump(mode="json"),
                "beam_graft": outcome.beam_graft_report.model_dump(mode="json"),
                "padding_decay": outcome.padding_decay_report.model_dump(mode="json"),
                "exact_semigroup": outcome.exact_semigroup_report.model_dump(mode="json"),
                "bounded_sweep": outcome.bounded_sweep.model_dump(mode="json"),
                "minimization": outcome.minimization.model_dump(mode="json"),
                "lint_findings": [f.model_dump(mode="json") for f in outcome.lint_findings],
            }
            typer.echo(json.dumps(payload, indent=2))
        else:
            render_demo_outcome(outcome, Console())
    except Exception as exc:
        _print_error("stateshear demo error", exc)
        raise typer.Exit(EXIT_ERROR) from exc
    raise typer.Exit(EXIT_OK)


@app.command()
def replay(
    preset: str = typer.Argument(
        "qwen3-next",
        help="Preset replay scenario: qwen3-next | qwen3-next-fixed | beam-graft.",
    ),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write JSON report."),
    html_out: Path | None = typer.Option(None, "--html-out", help="Write HTML report."),
    sarif_out: Path | None = typer.Option(None, "--sarif-out", help="Write SARIF 2.1.0 report."),
    emit_json: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """Replay a canonical hybrid rollback / beam-reorder scenario and print the horizon card."""
    try:
        if preset == "qwen3-next":
            sched = [
                CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
                CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
                CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
            ]
            cfg = HybridCacheConfig(recurrent_states_to_keep=0)
        elif preset == "qwen3-next-fixed":
            sched = [
                CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
                CacheOp(kind=CacheOpKind.CHUNK_STEP, num_tokens=3),
                CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
            ]
            cfg = HybridCacheConfig(recurrent_states_to_keep=1)
        elif preset == "beam-graft":
            sched = [
                CacheOp(kind=CacheOpKind.PREFILL, num_tokens=3),
                CacheOp(kind=CacheOpKind.DECODE, num_tokens=1),
                CacheOp(kind=CacheOpKind.REORDER_BEAMS, beam_indices=(1, 0)),
                CacheOp(kind=CacheOpKind.CROP, crop_delta=-1),
            ]
            cfg = HybridCacheConfig(num_beams=2, unreordered_beam_history=True)
        else:
            raise ValueError(
                f"Unknown preset {preset!r}; expected qwen3-next | qwen3-next-fixed | beam-graft"
            )

        verdict, causes, findings, substates = simulate_hybrid_schedule(sched, cfg)
        report = VerificationReport(
            verdict=verdict,
            causes=causes,
            contract=cfg.padding_contract,
            total_steps_checked=len(sched),
            total_layers_checked=len(cfg.layer_kinds),
            findings=findings,
            substates=substates,
            metadata={"preset": preset},
            summary=format_replay_card(substates, causes).replace("\n", " | "),
        )
        if json_out is not None:
            _atomic_write_text(json_out, report.model_dump_json(indent=2))
        if html_out is not None:
            _atomic_write_text(html_out, render_html_report(report))
        if sarif_out is not None:
            _atomic_write_text(
                sarif_out,
                dumps_sarif(verification_report_to_sarif(report, artifact_uri=f"{preset}.json")),
            )

        if emit_json:
            typer.echo(report.model_dump_json(indent=2))
        else:
            Console().print(
                Panel(
                    f"Verdict: {verdict.value}\n" + format_replay_card(substates, causes),
                    title=f"stateshear replay {preset}",
                    border_style=_panel_border(verdict),
                )
            )
    except Exception as exc:
        _print_error("stateshear replay error", exc)
        raise typer.Exit(EXIT_ERROR) from exc
    raise typer.Exit(_verdict_exit(report.verdict))


@app.command()
def sweep(
    prefix_len: int = typer.Option(3, "--prefix-len", min=1, help="Initial prefill token length."),
    max_added: int = typer.Option(5, "--max-added", min=1, max=7, help="Max added tokens to partition."),
    keep: int | None = typer.Option(
        None, "--keep", min=0, help="Simulate recurrent_states_to_keep=k (omit for full per-token history)."
    ),
    emit_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Exhaustively verify all rollback schedule partitions up to --max-added tokens."""
    try:
        res = enumerate_rollback_schedules(
            prefix_len=prefix_len,
            max_added_tokens=max_added,
            config=HybridCacheConfig(recurrent_states_to_keep=keep),
        )
        if emit_json:
            typer.echo(res.model_dump_json(indent=2))
        else:
            Console().print(
                f"Sweep [{res.verdict.value}]: {res.passing_schedules}/{res.total_schedules} passed, "
                f"{res.failing_schedules} failed in {res.elapsed_ms:.1f} ms "
                f"(causes={[c.value for c in res.causes]})"
            )
    except Exception as exc:
        _print_error("stateshear sweep error", exc)
        raise typer.Exit(EXIT_ERROR) from exc
    raise typer.Exit(_verdict_exit(res.verdict))


@app.command()
def lint(
    target: Path = typer.Argument(..., exists=True, help="Python file or directory to statically lint."),
    fail_on: Literal["error", "warning"] = typer.Option(
        "error",
        "--fail-on",
        help="Exit 1 on `error` (default) or `warning` (gates CI on SS001-SS005 findings).",
    ),
    sarif_out: Path | None = typer.Option(None, "--sarif-out", help="Write SARIF 2.1.0 report."),
    emit_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Non-executing static AST linter for hybrid cache & SSM glue anti-patterns (SS000-SS005)."""
    try:
        report = lint_path(target)
        if sarif_out is not None:
            _atomic_write_text(sarif_out, dumps_sarif(lint_report_to_sarif(report)))
        if emit_json:
            typer.echo(report.model_dump_json(indent=2))
        else:
            render_lint_report(report, Console())
    except Exception as exc:
        _print_error("stateshear lint error", exc)
        raise typer.Exit(EXIT_ERROR) from exc

    if report.files_scanned == 0 or report.parse_errors > 0:
        raise typer.Exit(EXIT_ERROR)
    if fail_on == "warning" and (report.error_count > 0 or report.warning_count > 0):
        raise typer.Exit(EXIT_COUNTEREXAMPLE)
    raise typer.Exit(EXIT_COUNTEREXAMPLE if report.error_count > 0 else EXIT_OK)


@app.command()
def minimize(
    schedule_file: Path = typer.Argument(..., exists=True, readable=True, help="JSON list of CacheOp objects."),
    keep: int = typer.Option(0, "--keep", min=0, help="recurrent_states_to_keep setting."),
    keep_all: bool = typer.Option(False, "--keep-all", help="Use full per-token history (keep=None)."),
    num_beams: int = typer.Option(1, "--num-beams", min=1, help="Number of beams."),
    unreordered_beam_history: bool = typer.Option(False, "--unreordered-beam-history"),
    repro_out: Path | None = typer.Option(None, "--repro-out", help="Write standalone zero-stateshear script."),
    emit_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
) -> None:
    """Minimize a failing hybrid cache schedule with Zeller ddmin and emit a standalone reproducer."""
    try:
        raw_ops = json.loads(schedule_file.read_text(encoding="utf-8"))
        sched = [CacheOp.model_validate(item) for item in raw_ops]
        cfg = HybridCacheConfig(
            num_beams=num_beams,
            recurrent_states_to_keep=None if keep_all else keep,
            unreordered_beam_history=unreordered_beam_history,
        )
        res = minimize_failing_schedule(sched, cfg)
        if repro_out is not None:
            _atomic_write_text(repro_out, res.reproducer_code)
        if emit_json:
            typer.echo(res.model_dump_json(indent=2))
        else:
            Console().print(
                f"Minimized {res.original_ops} ops -> {res.minimized_ops} ops in {res.probes_executed} probes; "
                f"preserved: {[c.value for c in res.preserved_causes]}"
            )
    except Exception as exc:
        _print_error("stateshear minimize error", exc)
        raise typer.Exit(EXIT_ERROR) from exc
    raise typer.Exit(EXIT_OK)


@app.command()
def verify(
    trace_file: Path = typer.Argument(
        ...,
        exists=True,
        readable=True,
        help="Captured rollback `.npz` snapshot archive or `.json` schedule file.",
    ),
    keep: int = typer.Option(0, "--keep", min=0, help="For `.json` schedules: recurrent_states_to_keep."),
    keep_all: bool = typer.Option(False, "--keep-all", help="For `.json` schedules: full per-token history."),
    num_beams: int = typer.Option(1, "--num-beams", min=1, help="For `.json` schedules: beam count."),
    unreordered_beam_history: bool = typer.Option(False, "--unreordered-beam-history"),
    state_atol: float = typer.Option(1e-5, "--state-atol", help="State tensor tolerance for `.npz`."),
    json_out: Path | None = typer.Option(None, "--json-out", help="Write JSON report."),
    html_out: Path | None = typer.Option(None, "--html-out", help="Write HTML report."),
    sarif_out: Path | None = typer.Option(None, "--sarif-out", help="Write SARIF 2.1.0 report."),
    emit_json: bool = typer.Option(False, "--json", help="Print JSON output."),
) -> None:
    """Verify a captured `.npz` rollback snapshot or `.json` hybrid cache schedule."""
    try:
        if not math.isfinite(state_atol) or state_atol < 0.0:
            raise ValueError(f"--state-atol must be finite and >= 0.0, got {state_atol!r}")
        suffix = trace_file.suffix.lower()
        if suffix == ".npz":
            report = verify_captured_rollback_npz(trace_file, state_atol=state_atol)
        elif suffix == ".json":
            raw_ops = json.loads(trace_file.read_text(encoding="utf-8"))
            sched = [CacheOp.model_validate(item) for item in raw_ops]
            cfg = HybridCacheConfig(
                num_beams=num_beams,
                recurrent_states_to_keep=None if keep_all else keep,
                unreordered_beam_history=unreordered_beam_history,
            )
            verdict, causes, findings, substates = simulate_hybrid_schedule(sched, cfg)
            report = VerificationReport(
                verdict=verdict,
                causes=causes,
                contract=cfg.padding_contract,
                total_steps_checked=len(sched),
                total_layers_checked=len(cfg.layer_kinds),
                findings=findings,
                substates=substates,
                metadata={"source": str(trace_file)},
                summary=format_replay_card(substates, causes).replace("\n", " | ")
                if substates
                else f"{verdict.value}: {[c.value for c in causes]}",
            )
        else:
            raise ValueError(f"Unsupported trace extension {suffix!r}; expected .npz or .json")

        if json_out is not None:
            _atomic_write_text(json_out, report.model_dump_json(indent=2))
        if html_out is not None:
            _atomic_write_text(html_out, render_html_report(report))
        if sarif_out is not None:
            _atomic_write_text(
                sarif_out,
                dumps_sarif(verification_report_to_sarif(report, artifact_uri=str(trace_file))),
            )

        if emit_json:
            typer.echo(report.model_dump_json(indent=2))
        else:
            body = (
                f"Verdict: {report.verdict.value}\n" + format_replay_card(report.substates, report.causes)
                if report.substates
                else f"Verdict: {report.verdict.value}\n{report.summary}"
            )
            Console().print(
                Panel(
                    body,
                    title=f"stateshear verify {trace_file.name}",
                    border_style=_panel_border(report.verdict),
                )
            )
    except Exception as exc:
        _print_error("stateshear verify error", exc)
        raise typer.Exit(EXIT_ERROR) from exc
    raise typer.Exit(_verdict_exit(report.verdict))


@app.command()
def matrix(
    emit_json: bool = typer.Option(False, "--json", help="Emit JSON output."),
    fail_on_issues: bool = typer.Option(
        False,
        "--fail-on-issues",
        help="Apply strict aggregate exit precedence (1 > 4 > 3 > 0) across matrix rows.",
    ),
) -> None:
    """Run the live offline CPU Model x Cache-Behavior Compatibility Matrix (requires [transformers])."""
    try:
        from stateshear.adapters.matrix import run_compatibility_matrix

        rows = run_compatibility_matrix()
        if emit_json:
            typer.echo(json.dumps([r.model_dump(mode="json") for r in rows], indent=2))
        else:
            render_compatibility_matrix(rows, Console())
    except Exception as exc:
        _print_error("stateshear matrix error", exc)
        raise typer.Exit(EXIT_ERROR) from exc
    if fail_on_issues:
        raise typer.Exit(_aggregate_verdicts_exit([r.verdict for r in rows]))
    raise typer.Exit(EXIT_OK)


@app.command()
def bench(
    emit_json: bool = typer.Option(False, "--json", help="Emit JSON benchmark summary."),
) -> None:
    """Run the 26-case StateShearBench verification suite."""
    try:
        summary = run_benchmark()
        if emit_json:
            typer.echo(summary.model_dump_json(indent=2))
        else:
            render_bench_summary(summary, Console())
    except Exception as exc:
        _print_error("stateshear bench error", exc)
        raise typer.Exit(EXIT_ERROR) from exc
    raise typer.Exit(EXIT_OK if summary.failed_cases == 0 else EXIT_ERROR)


def main() -> None:
    try:
        app()
    except SystemExit:
        raise
    except Exception as exc:  # pragma: no cover
        _print_error("stateshear fatal error", exc)
        raise SystemExit(EXIT_ERROR) from exc


if __name__ == "__main__":
    main()
