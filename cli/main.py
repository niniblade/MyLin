"""Entry point: one-shot and REPL modes with /new, /clear and /undo."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from .audit import AuditLog
from .compactor import strip_ansi
from .context import ContextManager
from .engine import Engine, LlamaClient, RunResult
from verifier import policy, sandbox, snapshot

console = Console()


def _seed_ledger(audit: AuditLog) -> list[dict]:
    events = audit.query(outcome="executed", limit=3)
    return [
        {
            "goal": event.get("goal"),
            "mutated_paths": [],
            "snapshot_id": event.get("tx_id"),
            "outcome": "success",
            "artifact_log_path": event.get("artifact_path"),
        }
        for event in reversed(events)
    ]


def _confirm(decision: policy.PolicyDecision, route: sandbox.RouteResult) -> bool:
    """Interactive confirmation. Non-interactive sessions fail closed."""
    if route.commands:
        console.print("[bold]Proposed commands:[/]")
        for command in route.commands:
            console.print(f"  $ {command}")
    console.print(
        Panel(
            route.display[:3000],
            title=f"Tier {decision.tier} pre-flight",
            border_style="yellow",
        )
    )
    if not sys.stdin.isatty():
        console.print("[yellow]Non-interactive session: mutation not approved.[/]")
        return False
    try:
        answer = input("Execute this mutation? [y/N/inspect]: ").strip().lower()
    except EOFError:
        return False
    if answer in ("y", "yes"):
        return True
    if answer == "inspect":
        console.print(f"Full details: {route.display[:5000]}")
    return False


def _clean_output(result: RunResult) -> str:
    """Render the first 20 lines of raw stdout/stderr, not the retry envelope.

    Short outputs therefore appear exactly once. If the process produced no
    captured output (e.g. a restored session), fall back to the saved log.
    """
    if result.stdout or result.stderr:
        raw = f"{result.stdout or ''}\n{result.stderr or ''}"
        lines = [
            line.rstrip()
            for line in strip_ansi(raw).splitlines()
            if line.strip()
        ]
    elif result.artifact_path and Path(result.artifact_path).exists():
        text = strip_ansi(Path(result.artifact_path).read_text(
            encoding="utf-8", errors="replace"
        ))
        lines = [
            line.rstrip()
            for line in text.splitlines()
            if line.strip() and not line.startswith("===")
        ]
    else:
        return ""

    visible = lines[:20]
    if len(lines) > 20:
        visible.append(f"... ({len(lines) - 20} more lines)")
    if result.artifact_path:
        visible.append(f"Full log: {result.artifact_path}")
    return "\n".join(visible)


def _show(result: RunResult) -> None:
    style = "green" if result.success else ("red" if result.blocked else "yellow")
    console.print(
        Panel(
            Text(result.summary()),
            title="orchestrator result",
            border_style=style,
        )
    )
    if result.profile_triggered:
        console.print(f"[dim]Triggered probes: {', '.join(result.profile_triggered)}[/]")
    if result.commands:
        console.print("[bold]commands:[/]")
        for command in result.commands:
            console.print(f"  $ {command}")
    cleaned = _clean_output(result)
    if cleaned:
        console.print(
            Panel(
                Text(cleaned),
                title="compacted stdout/stderr",
                border_style="dim",
            )
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orchestrator",
        description="Hardened local Linux diagnostic and orchestration CLI",
    )
    parser.add_argument("goal", nargs="*", help="One-shot goal (omit for REPL)")
    parser.add_argument("--dry-run", action="store_true", help="Pre-flight only, no execution")
    parser.add_argument("--audit", action="store_true", help="Print recent audit events")
    parser.add_argument("--continue", dest="continue_session", action="store_true",
                        help="Seed the session ledger from the audit log")
    parser.add_argument("--rollback", metavar="TX_ID", help="Restore a snapshot by id")
    parser.add_argument("--no-model", action="store_true",
                        help="Use the deterministic offline planner only")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    audit = AuditLog()

    if args.rollback:
        try:
            snap = snapshot.load_snapshot(args.rollback)
        except FileNotFoundError:
            console.print(f"[red]Snapshot {args.rollback} not found[/]")
            return 1
        errors = snap.restore()
        if errors:
            console.print(f"[red]Rollback failed: {'; '.join(errors)}[/]")
            return 1
        audit.log("rollback", run_id="manual", tx_id=args.rollback, outcome="rollback")
        console.print(f"[green]Restored snapshot {args.rollback}[/]")
        return 0

    context_manager = ContextManager(
        seed_ledger=_seed_ledger(audit) if args.continue_session else None
    )
    client = LlamaClient(base_url=args.base_url)
    engine = Engine(
        client=client,
        context_manager=context_manager,
        audit=audit,
        use_model=not args.no_model,
        confirmation=_confirm,
    )

    if args.goal:
        goal = " ".join(args.goal)
        result = engine.run(goal, dry_run=args.dry_run)
        _show(result)
        if args.audit:
            for event in audit.recent(10):
                console.print(f"[dim]{event['phase']}: {event['outcome']}[/]")
        return 0 if result.success or result.blocked else 1

    console.print(
        Panel(
            "Interactive mode. Type a goal, or /new, /clear, /undo, /quit.",
            title="Linux Orchestrator",
            border_style="cyan",
        )
    )
    while True:
        try:
            line = input("orchestrator> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]bye[/]")
            return 0
        if not line:
            continue
        if line in ("/quit", "/exit"):
            return 0
        if line == "/new":
            context_manager.new()
            engine.ratchet.reset()
            engine.breaker.reset()
            console.print("[green]New episode started[/]")
            continue
        if line == "/clear":
            context_manager.clear()
            engine.ratchet.reset()
            engine.breaker.reset()
            console.print("[green]Context and ledger cleared[/]")
            continue
        if line == "/undo":
            ok, message = context_manager.undo()
            console.print(("[green]" if ok else "[red]") + message + "[/]")
            if ok:
                audit.log("undo", run_id="repl", outcome="undone")
            continue
        result = engine.run(line, dry_run=args.dry_run)
        _show(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
