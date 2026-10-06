"""Tests for usage_cli.

No network, no secrets: _fetch_openrouter_credits is stubbed. The expected
string is the byte-for-byte layout of the original `credits` bash function
(~/.functions): bold-cyan header, yellow used, green remaining.
"""
from __future__ import annotations

import os
import subprocess
import sys

from click.testing import CliRunner
from conduit.apps.scripts import usage_cli

FAKE_PAYLOAD = {"data": {"total_credits": 100.0, "total_usage": 12.34}}

EXPECTED = (
    "\x1b[1;36mOpenRouter Credits\x1b[0m\n"
    "  Used:      \x1b[33m$12.34\x1b[0m\n"
    "  Remaining: \x1b[32m$87.66\x1b[0m\n"
)


def _run(*args: str) -> str:
    """Invoke the CLI with the OpenRouter fetch stubbed; return stdout."""
    runner = CliRunner()
    orig = usage_cli._fetch_openrouter_credits
    usage_cli._fetch_openrouter_credits = lambda: FAKE_PAYLOAD
    try:
        result = runner.invoke(usage_cli.cli, list(args))
    finally:
        usage_cli._fetch_openrouter_credits = orig
    assert result is not None
    assert result.exit_code == 0, result.output
    return result.output


def test_bare_invocation_matches_bash_credits_layout():
    assert _run() == EXPECTED


def test_credits_subcommand_matches_bash_credits_layout():
    assert _run("credits") == EXPECTED


def test_bare_and_subcommand_outputs_identical():
    assert _run() == _run("credits")


def test_help_lists_credits_command():
    result = CliRunner().invoke(usage_cli.cli, ["--help"])
    assert result is not None
    assert result.exit_code == 0
    assert "credits" in result.output


def test_missing_api_key_exits_cleanly():
    env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
    proc = subprocess.run(
        [sys.executable, "-m", "conduit.apps.scripts.usage_cli"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 1
    assert "OPENROUTER_API_KEY is not set" in proc.stderr
