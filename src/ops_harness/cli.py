"""Interactive CLI for the Operations Assistant Agent Harness."""

from __future__ import annotations

import asyncio
import json

import typer
import uvicorn
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from ops_harness.config import get_settings
from ops_harness.factory import build_harness, configure_logging
from ops_harness.models import RunStatus

app = typer.Typer(help="Operations Assistant Agent Harness CLI.")
console = Console()


@app.command()
def run(
    objective: str = typer.Argument(..., help="Operational objective for the assistant."),
    max_steps: int | None = typer.Option(None, "--max-steps", help="Override max execution steps."),
    max_duration: float | None = typer.Option(
        None, "--max-duration", help="Override max execution duration in seconds."
    ),
    auto_approve: bool = typer.Option(
        False, "--auto-approve", help="Automatically approve sensitive actions (non-interactive)."
    ),
    deny_approvals: bool = typer.Option(
        False, "--deny-approvals", help="Automatically reject sensitive actions (non-interactive)."
    ),
    provider: str | None = typer.Option(
        None, "--provider", help="Override LLM provider ('mock' or 'openai')."
    ),
) -> None:
    """Execute an operational objective through the Agent Harness."""
    if auto_approve and deny_approvals:
        console.print("[red]Error:[/red] --auto-approve and --deny-approvals are mutually exclusive.")
        raise typer.Exit(code=2)

    settings = get_settings()
    if provider:
        settings.llm_provider = provider  # type: ignore[assignment]
    configure_logging("WARNING")

    harness, _, _, tracer = build_harness(settings)

    async def _execute() -> None:
        agent_run = await harness.start_run(
            objective,
            max_steps=max_steps,
            max_duration_seconds=max_duration,
        )

        while agent_run.status == RunStatus.WAITING_APPROVAL and agent_run.pending_approval_id:
            approval = next(
                a for a in agent_run.approvals if a.id == agent_run.pending_approval_id
            )
            console.print(
                Panel(
                    f"[bold yellow]Tool:[/bold yellow] {approval.tool_name}\n"
                    f"[bold yellow]Rationale:[/bold yellow] {approval.rationale}\n"
                    f"[bold yellow]Arguments:[/bold yellow]\n{json.dumps(approval.arguments, indent=2)}",
                    title=f"Approval Required ({approval.id})",
                    border_style="yellow",
                )
            )
            if auto_approve:
                approved = True
                comment = "Auto-approved via CLI flag"
            elif deny_approvals:
                approved = False
                comment = "Auto-rejected via CLI flag"
            else:
                approved = typer.confirm("Approve execution of this action?", default=False)
                comment = "Approved via interactive CLI" if approved else "Rejected via interactive CLI"

            agent_run = await harness.resolve_approval(
                agent_run.run_id,
                approval.id,
                decision="approve" if approved else "reject",
                decided_by="cli-operator",
                comment=comment,
            )

        status_color = "green" if agent_run.status == RunStatus.COMPLETED else "red"
        body = agent_run.final_answer or agent_run.error_message or "(no output)"
        console.print(
            Panel(
                body,
                title=f"Run {agent_run.run_id} | Status: [{status_color}]{agent_run.status.value}[/{status_color}] | Steps: {agent_run.step_count}/{agent_run.max_steps}",
                border_style=status_color,
            )
        )
        console.print(f"[dim]Trace ID: {agent_run.trace_id} | Trace file: {tracer.trace_file_path(agent_run.run_id)}[/dim]")

    asyncio.run(_execute())


@app.command()
def serve(
    host: str | None = typer.Option(None, "--host", help="Bind host."),
    port: int | None = typer.Option(None, "--port", help="Bind port."),
) -> None:
    """Start the FastAPI HTTP server."""
    settings = get_settings()
    uvicorn.run(
        "ops_harness.api:create_app",
        factory=True,
        host=host or settings.api_host,
        port=port or settings.api_port,
        reload=False,
    )


@app.command()
def tools() -> None:
    """List registered tools and their approval policies."""
    settings = get_settings()
    _, _, registry, _ = build_harness(settings)
    table = Table(title="Registered Operations Tools")
    table.add_column("Name", style="cyan")
    table.add_column("Approval Required", style="yellow")
    table.add_column("Retryable", style="green")
    table.add_column("Description")
    for spec in registry.list_specs():
        table.add_row(
            spec.name,
            "YES" if spec.requires_approval else "no",
            "yes" if spec.retryable else "no",
            spec.description,
        )
    console.print(table)


@app.command()
def trace(run_id: str = typer.Argument(..., help="Run ID to inspect.")) -> None:
    """Display structured trace events for a given run."""
    settings = get_settings()
    _, store, _, _ = build_harness(settings)
    events = store.get_trace_events(run_id)
    if not events:
        console.print(f"[red]No trace events found for run '{run_id}'.[/red]")
        raise typer.Exit(code=1)
    table = Table(title=f"Execution Trace: {run_id}")
    table.add_column("Step", justify="right")
    table.add_column("Event", style="cyan")
    table.add_column("Duration (ms)", justify="right")
    table.add_column("Payload")
    for ev in events:
        table.add_row(
            str(ev.step),
            ev.event_type,
            f"{ev.duration_ms:.2f}" if ev.duration_ms is not None else "-",
            json.dumps(ev.payload, default=str),
        )
    console.print(table)


@app.command()
def incidents() -> None:
    """List incidents created in the mock incident store."""
    settings = get_settings()
    _, store, _, _ = build_harness(settings)
    items = store.list_incidents()
    if not items:
        console.print("[dim]No incidents recorded yet.[/dim]")
        return
    table = Table(title="Recorded Incidents")
    table.add_column("ID", style="cyan")
    table.add_column("Severity", style="red")
    table.add_column("Status", style="green")
    table.add_column("Title")
    for inc in items:
        table.add_row(inc.incident_id, inc.severity.value, inc.status, inc.title)
    console.print(table)


if __name__ == "__main__":
    app()
