"""Shared CLI helpers — console, API key resolution, model default."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import typer
from dotenv import load_dotenv
from rich.console import Console

DEFAULT_MODEL = "claude-sonnet-4-5"

# .env loaded once; CLI flags still take precedence
load_dotenv()

console = Console()


def resolve_vault(vault: Optional[Path] = None) -> Path:
    key = vault or os.environ.get("VAULT")
    if not key:
        console.print(
            "[red]Missing Vault.[/] Set [bold]VAULT[/] in a "
            "[bold].env[/] file in the current directory, in your shell "
            "environment, or pass [bold]--vault[/]."
        )
        raise typer.Exit(1)
    return Path(key).expanduser()


def resolve_api_key(api_key: Optional[str] = None) -> str:
    """Resolve the Anthropic API key from flag, env, or .env file. Exits on failure."""
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        console.print(
            "[red]Missing API key.[/] Set [bold]ANTHROPIC_API_KEY[/] in a "
            "[bold].env[/] file in the current directory, in your shell "
            "environment, or pass [bold]--api-key[/]."
        )
        raise typer.Exit(1)
    return key
