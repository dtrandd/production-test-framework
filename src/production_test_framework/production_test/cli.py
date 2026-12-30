# SPDX-License-Identifier: FSL-1.1-ALv2
# Copyright (c) 2026 Delos Data, Inc.
"""The ``production-test`` command: run the production test's stages against a GPU cluster."""

import logging
import sys
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

from ..cluster_config import ClusterConfigError, load_cluster_config
from .discovery.stage import DiscoveryStage
from .log import setup_logging
from .runner import CredentialPrompt, RunContext, Runner, Stage, State
from .settings import RunSettings, SettingsError, load_settings, parse_override
from .status import Pause, status_display

__all__ = ["STAGES", "app", "main"]

_log = logging.getLogger(__name__)

#: Every stage a run can include, in the order a run performs them.
STAGES: dict[str, type] = {DiscoveryStage.name: DiscoveryStage}

BANNER = "Delos Data GPU Cluster Production Test"

EXIT_FAILED = 1
EXIT_USAGE = 2

app = typer.Typer(
    name="production-test",
    help="Production test for GPU clusters.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
inventory_app = typer.Typer(help="Work with cluster inventory files.", no_args_is_help=True)
app.add_typer(inventory_app, name="inventory")

ConfigOption = Annotated[Path | None, typer.Option("--config", "-c", help="Run configuration YAML.", dir_okay=False)]
SetOption = Annotated[
    list[str] | None,
    typer.Option("--set", help="Override a configuration value: key.path=value (repeatable).", metavar="KEY=VALUE"),
]
OutputOption = Annotated[Path | None, typer.Option("--output", "-o", help="Directory for results.", file_okay=False)]
LogLevelOption = Annotated[
    str | None, typer.Option("--log-level", help="Console log level: DEBUG, INFO, WARNING or ERROR.")
]
LogFileOption = Annotated[
    Path | None, typer.Option("--log-file", help="Log file (default: <output>/production-test.log).")
]
NoLiveOption = Annotated[bool, typer.Option("--no-live", help="Log status changes instead of a live table.")]
AskPasswordOption = Annotated[
    bool | None,
    typer.Option(
        "--ask-password",
        "-k",
        help="Prompt for a username and password for hosts that refuse SSH key authentication.",
    ),
]


def _shared_flags(
    output: Path | None, log_level: str | None, log_file: Path | None, ask_password: bool | None
) -> dict[str, Any]:
    return {
        "output.dir": output,
        "logging.level": log_level.upper() if log_level else None,
        "logging.file": log_file,
        "ssh.askPassword": ask_password,
    }


def _overrides(flags: dict[str, Any], sets: list[str] | None) -> list[tuple[str, Any]]:
    """Flags given on the command line, then ``--set`` values, as overrides in that order."""
    overrides = [(key, value) for key, value in flags.items() if value not in (None, [])]
    return overrides + [parse_override(text) for text in sets or []]


def _settings(config: Path | None, flags: dict[str, Any], sets: list[str] | None) -> RunSettings:
    try:
        return load_settings(config, _overrides(flags, sets))
    except SettingsError as exc:
        Console(stderr=True).print(f"[red]error:[/] {exc}")
        raise typer.Exit(EXIT_USAGE) from exc


def _can_prompt(console: Console) -> bool:
    return console.is_terminal and sys.stdin.isatty()


def _terminal_prompt(console: Console, pause: Pause) -> CredentialPrompt:
    """Ask on the terminal, with the live display paused, for credentials to retry *hosts* with."""

    def ask(hosts: list[str], default_user: str | None) -> tuple[str, str] | None:
        with pause():
            console.print(f"[yellow]{len(hosts)} host(s) refused SSH key authentication:[/] {', '.join(hosts)}")
            console.print("Enter a username and password to retry them, or leave the username empty to skip.")
            try:
                user = Prompt.ask(
                    "Username", console=console, default=default_user or "", show_default=bool(default_user)
                )
                if not user.strip():
                    return None
                return user.strip(), Prompt.ask("Password", console=console, password=True)
            except EOFError, KeyboardInterrupt:
                console.print()
                return None

    return ask


def _execute(settings: RunSettings, stage_names: list[str], live: bool) -> int:
    console = Console()
    console.print(Panel(BANNER, style="bold", expand=False))
    unknown = [name for name in stage_names if name not in STAGES]
    if unknown:
        Console(stderr=True).print(f"[red]error:[/] unknown stage(s) {', '.join(unknown)}; known: {', '.join(STAGES)}")
        return EXIT_USAGE
    setup_logging(settings.logging.level, settings.log_file, console)
    _log.debug("settings: %s", settings.model_dump_json(by_alias=True))
    stages: list[Stage] = [STAGES[name]() for name in STAGES if name in stage_names]
    ctx = RunContext(settings)
    with status_display(console, live) as (emit, pause):
        if settings.ssh.ask_password and _can_prompt(console):
            ctx.ask_credentials = _terminal_prompt(console, pause)
        outcomes = Runner(stages, emit).run(ctx)
    for stage in stages:
        if (summary := stage.summary(ctx)) is not None:
            console.print(summary)
    console.print(f"Log: {settings.log_file}")
    if any(state is State.FAIL for state in outcomes.values()):
        return EXIT_FAILED
    return 0


@app.command()
def run(
    config: ConfigOption = None,
    stage: Annotated[list[str] | None, typer.Option("--stage", "-s", help="Run only this stage (repeatable).")] = None,
    inventory: Annotated[Path | None, typer.Option("--inventory", "-i", help="Cluster inventory YAML.")] = None,
    output: OutputOption = None,
    set_: SetOption = None,
    log_level: LogLevelOption = None,
    log_file: LogFileOption = None,
    no_live: NoLiveOption = False,
    ask_password: AskPasswordOption = None,
) -> None:
    """Run the production test: every stage the configuration lists, in order."""
    flags = {"stages": stage, "inventory": inventory} | _shared_flags(output, log_level, log_file, ask_password)
    settings = _settings(config, flags, set_)
    raise typer.Exit(_execute(settings, settings.stages, live=not no_live))


@app.command()
def discover(
    config: ConfigOption = None,
    hosts: Annotated[
        list[str] | None, typer.Option("--host", "-H", help="Address to probe over SSH (repeatable).")
    ] = None,
    cidr: Annotated[list[str] | None, typer.Option("--cidr", help="Network to sweep for SSH (repeatable).")] = None,
    inventory: Annotated[
        Path | None, typer.Option("--inventory", "-i", help="Existing inventory to probe and complete.")
    ] = None,
    user: Annotated[str | None, typer.Option("--user", "-u", help="SSH user.")] = None,
    query_switches: Annotated[
        bool | None,
        typer.Option("--query-switches/--no-query-switches", help="Read inventory switches' MAC tables."),
    ] = None,
    output: OutputOption = None,
    set_: SetOption = None,
    log_level: LogLevelOption = None,
    log_file: LogFileOption = None,
    no_live: NoLiveOption = False,
    ask_password: AskPasswordOption = None,
) -> None:
    """Discover the cluster's hosts, GPUs, networks and switches, and write an inventory to review."""
    flags = {
        "seeds.hosts": hosts,
        "seeds.cidrs": cidr,
        "inventory": inventory,
        "ssh.user": user,
        "discovery.querySwitches": query_switches,
    } | _shared_flags(output, log_level, log_file, ask_password)
    settings = _settings(config, flags, set_)
    if not (settings.seeds.hosts or settings.seeds.cidrs or settings.inventory):
        Console(stderr=True).print("[red]error:[/] nothing to discover: give --host, --cidr or --inventory")
        raise typer.Exit(EXIT_USAGE)
    raise typer.Exit(_execute(settings, [DiscoveryStage.name], live=not no_live))


@inventory_app.command("validate")
def validate(
    file: Annotated[Path, typer.Argument(help="Inventory YAML to check.", dir_okay=False)],
) -> None:
    """Check that an inventory loads: no placeholders left, every field valid."""
    console = Console()
    try:
        config = load_cluster_config(file)
    except ClusterConfigError as exc:
        console.print(f"[red]{file}: invalid[/]")
        for problem in str(exc).split("; "):
            console.print(f"  - {problem}")
        raise typer.Exit(EXIT_FAILED) from exc
    gpus = sum(len(m.hardware.gpus) for m in config.machines if m.hardware)
    console.print(
        f"[green]{file}: valid[/] - {len(config.machines)} machine(s), {gpus} GPU(s), "
        f"{len(config.switches)} switch(es), {len(config.subnets)} subnet(s)"
    )


def main() -> None:
    app()
