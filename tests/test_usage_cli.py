"""Tests for usage_cli.

No network, no secrets: API fetches are stubbed. The expected credits string
is the byte-for-byte layout of the original `credits` bash function
(~/.functions): bold-cyan header, yellow used, green remaining.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from contextlib import contextmanager
from datetime import datetime, timedelta, UTC

from click.testing import CliRunner
from conduit.apps.scripts import usage_cli

FAKE_PAYLOAD = {"data": {"total_credits": 100.0, "total_usage": 12.34}}

EXPECTED = (
    "\x1b[1;36mOpenRouter Credits\x1b[0m\n"
    "  Used:      \x1b[33m$12.34\x1b[0m\n"
    "  Remaining: \x1b[32m$87.66\x1b[0m\n"
)


def _strip_ansi(text: str) -> str:
    """Remove ANSI escapes so assertions can target visible text."""
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@contextmanager
def _stub_attr(obj, name, value):
    orig = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, orig)


def _run(*args: str) -> str:
    """Invoke the CLI with the OpenRouter fetch stubbed; return stdout."""
    runner = CliRunner()
    with _stub_attr(usage_cli, "_fetch_openrouter_credits", lambda: FAKE_PAYLOAD):
        result = runner.invoke(usage_cli.cli, list(args))
    assert result is not None
    assert result.exit_code == 0, result.output
    return result.output


def _run_chart(rows, *args: str):
    """Invoke `chart` with the analytics fetch stubbed; return (stdout, captured)."""
    captured = {}

    def fake_fetch(span: str):
        captured["span"] = span
        return rows

    with _stub_attr(usage_cli, "_fetch_analytics", fake_fetch):
        result = CliRunner().invoke(usage_cli.cli, ["chart", *args])
    assert result is not None
    assert result.exit_code == 0, result.output
    return result.output, captured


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


def test_span_table_matches_design():
    assert usage_cli.SPANS == {
        "day": (1, "hour"),
        "week": (7, "day"),
        "month": (30, "day"),
        "3m": (90, "day"),
        "6m": (180, "week"),
        "year": (365, "week"),
        "all": (365, "month"),
    }


def test_chart_month_default_zero_fills_and_totals():
    today = datetime.now(UTC).date()
    yesterday = today - timedelta(days=1)
    rows = [
        {
            "date__day": yesterday.isoformat(),
            "total_usage": 10.5,
            "request_count": "100",
        },
        {"date__day": today.isoformat(), "total_usage": 2.25, "request_count": "5"},
    ]
    output, captured = _run_chart(rows)
    plain = _strip_ansi(output)
    assert captured["span"] == "month"
    assert "last 30 days" in plain and "daily" in plain
    # 30 daily buckets, 2 zero-filled; string request_count parsed to ints
    assert plain.count("$   0.00") == 28
    assert output.count("█" * 40) == 1  # max day gets the full-width bar
    assert "$12.75 total" in plain
    assert f"${12.75 / 30:.2f}/day avg" in plain
    assert "105 requests" in plain


def test_chart_day_uses_hourly_buckets():
    now = datetime.now(UTC)
    row = {
        "date__hour": now.strftime("%Y-%m-%d %H:00:00"),
        "total_usage": 0.5,
        "request_count": "3",
    }
    output, captured = _run_chart([row], "--span", "day")
    plain = _strip_ansi(output)
    assert captured["span"] == "day"
    assert "last 24 hours" in plain and "hourly" in plain
    assert now.strftime("%H:00") in plain


def test_chart_all_includes_alltime_total():
    rows = [{"date__month": "2026-10-01", "total_usage": 1.0, "request_count": "2"}]
    credits = {"data": {"total_credits": 500.0, "total_usage": 123.456}}
    with _stub_attr(usage_cli, "_fetch_analytics", lambda span: rows), _stub_attr(
        usage_cli, "_fetch_openrouter_credits", lambda: credits
    ):
        result = CliRunner().invoke(usage_cli.cli, ["chart", "--span", "all"])
    assert result is not None
    assert result.exit_code == 0, result.output
    plain = _strip_ansi(result.output)
    assert "last 365 days" in plain
    assert "all-time used: $123.46" in plain
    assert "cumulative" in plain


def test_chart_invalid_span_rejected():
    result = CliRunner().invoke(usage_cli.cli, ["chart", "--span", "fortnight"])
    assert result is not None
    assert result.exit_code == 2


def test_chart_missing_mgmt_key_errors_with_hint():
    env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_MANAGEMENT_KEY"}
    proc = subprocess.run(
        [sys.executable, "-m", "conduit.apps.scripts.usage_cli", "chart"],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 1
    assert "OPENROUTER_MANAGEMENT_KEY is not set" in proc.stderr
    assert "management-keys" in proc.stderr


REAL_MODEL_ROWS = [
    {
        "model": "google/gemini-3.8-flash-20260902",
        "total_usage": 18.12,
        "request_count": "1252",
    },
    {
        "model": "xiaomi/mimo-v2.5-20260422",
        "total_usage": 3.61,
        "request_count": "3418",
    },
    {
        "model": "xiaomi/mimo-v2.5-pro-20260422",
        "total_usage": 0.87,
        "request_count": "112",
    },
]


def _run_breakdown(rows, *args: str):
    """Invoke `breakdown` with the analytics fetch stubbed; return (stdout, captured)."""
    captured = {}

    def fake_fetch(span, *, dimensions=None):
        captured["span"] = span
        captured["dimensions"] = dimensions
        return rows

    with _stub_attr(usage_cli, "_fetch_analytics", fake_fetch):
        result = CliRunner().invoke(usage_cli.cli, ["breakdown", *args])
    assert result is not None
    assert result.exit_code == 0, result.output
    return result.output, captured


def test_breakdown_ranked_table():
    output, captured = _run_breakdown(REAL_MODEL_ROWS)
    plain = _strip_ansi(output)
    assert captured == {"span": "month", "dimensions": ["model"]}
    assert "spend by model — last 30 days" in plain
    assert plain.index("google/gemini") < plain.index("xiaomi/mimo-v2.5-2026")
    assert "$  18.12" in plain and " 80%" in plain and "1,252" in plain
    assert "$0.0145" in plain
    assert "$22.60 total · 3 models · 4,782 requests" in plain


def test_breakdown_folds_tail():
    rows = [
        {"model": f"m{i}", "total_usage": float(10 - i), "request_count": str(i + 1)}
        for i in range(5)
    ]
    output, _ = _run_breakdown(rows, "--top", "2")
    plain = _strip_ansi(output)
    assert "other (3 models)" in plain
    assert "$  21.00" in plain  # folded 8+7+6
    assert "5 models" in plain


def test_breakdown_empty_window():
    output, _ = _run_breakdown([])
    plain = _strip_ansi(output)
    assert "no spend in this window" in plain
