#!/usr/bin/env python3
"""
usage_cli — OpenRouter usage CLI (pure-Python replacement for the `credits`
bash function in ~/.functions).

Commands:
    (none)     Show OpenRouter credit balance (default)
    credits    Show OpenRouter credit balance

Adding a command: decorate a function with @cli.command() and register it on
the group below. Reuse _require_env / _http_get_json / _print_credits helpers.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request

import click

OPENROUTER_CREDITS_URL = "https://openrouter.ai/api/v1/credits"
API_KEY_ENV = "OPENROUTER_API_KEY"

# ANSI styles — match the original bash function's output byte-for-byte.
BOLD_CYAN = "\033[1;36m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
RESET = "\033[0m"


def _require_env(name: str) -> str:
    """Return the value of an environment variable, or exit with a hint."""
    value = os.environ.get(name)
    if not value:
        sys.exit(f"usage_cli: {name} is not set (source ~/.secrets?)")
    return value


def _http_get_json(url: str, headers: dict) -> dict:
    """GET a JSON document. Shared by all commands that hit an API."""
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        sys.exit(f"usage_cli: GET {url} -> HTTP {exc.code}: {detail}")
    except urllib.error.URLError as exc:
        sys.exit(f"usage_cli: GET {url} failed: {exc.reason}")
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        sys.exit(f"usage_cli: GET {url} returned invalid JSON: {body[:200]!r}")


def _fetch_openrouter_credits() -> dict:
    """Fetch the OpenRouter credit balance for the configured API key."""
    key = _require_env(API_KEY_ENV)
    return _http_get_json(OPENROUTER_CREDITS_URL, {"Authorization": f"Bearer {key}"})


def _print_credits(payload: dict) -> None:
    """Print the credit summary in the original `credits` layout."""
    data = payload.get("data")
    total_credits = data.get("total_credits") if isinstance(data, dict) else None
    total_usage = data.get("total_usage") if isinstance(data, dict) else None
    if total_credits is None or total_usage is None:
        sys.exit(f"usage_cli: unexpected credits payload: {json.dumps(payload)[:200]}")
    remaining = total_credits - total_usage
    print(f"{BOLD_CYAN}OpenRouter Credits{RESET}")
    print(f"  Used:      {YELLOW}${total_usage:.2f}{RESET}")
    print(f"  Remaining: {GREEN}${remaining:.2f}{RESET}")


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx: click.Context) -> None:
    """OpenRouter usage CLI."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(credits)


@cli.command()
def credits() -> None:
    """Show OpenRouter credit balance (loaded vs. used)."""
    _print_credits(_fetch_openrouter_credits())


def main():
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
