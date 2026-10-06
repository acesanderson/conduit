#!/usr/bin/env python3
"""
usage_cli — OpenRouter usage CLI (pure-Python replacement for the `credits`
bash function in ~/.functions).

Commands:
    (none)     Show OpenRouter credit balance (default)
    credits    Show OpenRouter credit balance
    chart      Spend bar chart (--span day|week|month|3m|6m|year|all, default month)
    breakdown  Ranked per-model spend breakdown (--span, --top)

Adding a command: decorate a function with @cli.command() and register it on
the group below. Reuse _require_env / _http_json / _print_credits helpers.
"""
from __future__ import annotations

from datetime import datetime, timedelta, UTC
import json
import os
import sys
import urllib.error
import urllib.request

import click

OPENROUTER_CREDITS_URL = "https://openrouter.ai/api/v1/credits"
ANALYTICS_QUERY_URL = "https://openrouter.ai/api/v1/analytics/query"
API_KEY_ENV = "OPENROUTER_API_KEY"
MANAGEMENT_KEY_ENV = "OPENROUTER_MANAGEMENT_KEY"
MGMT_KEY_HINT = "create one at https://openrouter.ai/settings/management-keys"

# span -> (window days, analytics granularity)
SPANS: dict[str, tuple[int, str]] = {
    "day": (1, "hour"),
    "week": (7, "day"),
    "month": (30, "day"),
    "3m": (90, "day"),
    "6m": (180, "week"),
    "year": (365, "week"),
    "all": (365, "month"),
}
SPAN_LABELS = {
    "day": "last 24 hours",
    "week": "last 7 days",
    "month": "last 30 days",
    "3m": "last 90 days",
    "6m": "last 180 days",
    "year": "last 365 days",
    "all": "last 365 days",
}
GRAN_LABELS = {"hour": "hourly", "day": "daily", "week": "weekly", "month": "monthly"}
LABEL_FMTS = {"hour": "%m-%d %H:00", "day": "%m-%d", "week": "%m-%d", "month": "%Y-%m"}

# ANSI styles — match the original bash function's output byte-for-byte.
BOLD_CYAN = "\033[1;36m"
YELLOW = "\033[33m"
GREEN = "\033[32m"
RESET = "\033[0m"


def _require_env(name: str, hint: str = "source ~/.secrets?") -> str:
    """Return the value of an environment variable, or exit with a hint."""
    value = os.environ.get(name)
    if not value:
        sys.exit(f"usage_cli: {name} is not set ({hint})")
    return value


def _http_json(url: str, headers: dict, payload: dict | None = None) -> dict:
    """GET or POST a JSON document. Shared by all commands that hit an API."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    if data is not None:
        headers = {**headers, "Content-Type": "application/json"}
    request = urllib.request.Request(url, data=data, headers=headers)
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
    return _http_json(OPENROUTER_CREDITS_URL, {"Authorization": f"Bearer {key}"})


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


def _num(value) -> float:
    """Coerce API values that may arrive as strings; junk -> 0.0."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _fetch_analytics(span: str, *, dimensions: list[str] | None = None) -> list[dict]:
    """Fetch analytics rows for a span (management key).

    Without dimensions: time-series rows keyed by date__<granularity>.
    With dimensions: flat totals per dimension value (granularity omitted).
    """
    days, granularity = SPANS[span]
    key = _require_env(MANAGEMENT_KEY_ENV, MGMT_KEY_HINT)
    now = datetime.now(UTC)
    body: dict = {
        "metrics": ["total_usage", "request_count"],
        "time_range": {
            "start": (now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    }
    if dimensions:
        body["dimensions"] = dimensions
        body["order_by"] = {"field": "total_usage", "direction": "desc"}
        body["limit"] = 50
    else:
        body["granularity"] = granularity
    resp = _http_json(
        ANALYTICS_QUERY_URL, {"Authorization": f"Bearer {key}"}, payload=body
    )
    if "error" in resp:
        sys.exit(f"usage_cli: analytics query failed: {json.dumps(resp['error'])[:200]}")
    inner = resp.get("data")
    rows = inner.get("data") if isinstance(inner, dict) else None
    if not isinstance(rows, list):
        sys.exit(f"usage_cli: unexpected analytics payload: {json.dumps(resp)[:200]}")
    meta = inner.get("metadata") if isinstance(inner, dict) else None
    if isinstance(meta, dict) and meta.get("truncated"):
        print("usage_cli: warning: results truncated by API row limit", file=sys.stderr)
    return rows


def _build_buckets(
    rows: list[dict], days: int, granularity: str
) -> list[tuple[datetime, float, int]]:
    """Zero-fill the time axis: merge API rows onto expected bucket starts."""
    now = datetime.now(UTC)
    api: dict[datetime, tuple[float, int]] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        raw = row.get(f"date__{granularity}")
        if not isinstance(raw, str) or len(raw) < 10:
            continue
        try:
            key = datetime.strptime(raw[:10], "%Y-%m-%d").replace(tzinfo=UTC)
        except ValueError:
            continue
        if granularity == "hour" and len(raw) >= 13 and raw[10] == " ":
            key = key.replace(hour=int(raw[11:13]))
        api[key] = (_num(row.get("total_usage")), int(_num(row.get("request_count"))))

    expected: list[datetime] = []
    if granularity == "hour":
        cur = now.replace(minute=0, second=0, microsecond=0) - timedelta(
            hours=days * 24 - 1
        )
        while cur <= now:
            expected.append(cur)
            cur += timedelta(hours=1)
    elif granularity == "day":
        cur = (now - timedelta(days=days - 1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        while cur <= now:
            expected.append(cur)
            cur += timedelta(days=1)
    elif granularity == "week":
        cur = (now - timedelta(days=(now.weekday() + 1) % 7)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        expected = [cur - timedelta(weeks=i) for i in range(days // 7, -1, -1)]
    else:  # month
        start = now - timedelta(days=days)
        y, m = start.year, start.month
        while (y, m) <= (now.year, now.month):
            expected.append(datetime(y, m, 1, tzinfo=UTC))
            m, y = (1, y + 1) if m == 12 else (m + 1, y)
    keys = sorted(set(expected) | set(api))
    return [(key, *api.get(key, (0.0, 0))) for key in keys]


def _print_chart(
    span: str, granularity: str, buckets: list[tuple[datetime, float, int]]
) -> None:
    """Render the spend bar chart (ANSI, same family as the credits layout)."""
    width = 40
    days = SPANS[span][0]
    max_spend = max((spend for _, spend, _ in buckets), default=0.0)
    print(
        f"{BOLD_CYAN}OpenRouter spend — {SPAN_LABELS[span]} · "
        f"{GRAN_LABELS[granularity]}{RESET}"
    )
    for when, spend, _ in buckets:
        bar = ""
        if spend > 0 and max_spend > 0:
            n = max(1, round(width * spend / max_spend))
            bar = f"{YELLOW}{'█' * n}{RESET}"
        label = when.strftime(LABEL_FMTS[granularity])
        print(f"  {label}  {YELLOW}${spend:>7.2f}{RESET}  {bar}")
    total = sum(spend for _, spend, _ in buckets)
    requests = sum(req for _, _, req in buckets)
    print(f"  {'─' * 58}")
    print(
        f"  {YELLOW}${total:.2f}{RESET} total · ${total / days:.2f}/day avg "
        f"· {requests:,} requests"
    )


@cli.command()
@click.option(
    "--span",
    type=click.Choice(SPANS),
    default="month",
    show_default=True,
    help="Time window: day, week, month, 3m, 6m, year, all.",
)
def chart(span: str) -> None:
    """Bar chart of OpenRouter spend over a time span (UTC buckets)."""
    days, granularity = SPANS[span]
    buckets = _build_buckets(_fetch_analytics(span), days, granularity)
    _print_chart(span, granularity, buckets)
    if span == "all":
        data = _fetch_openrouter_credits().get("data")
        used = _num(data.get("total_usage")) if isinstance(data, dict) else 0.0
        print(f"  all-time used: {YELLOW}${used:.2f}{RESET} (cumulative)")


def _parse_model_rows(rows: list[dict]) -> list[tuple[str, float, int]]:
    """Extract (model, spend, requests) rows, sorted by spend desc."""
    parsed = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = row.get("model")
        if not isinstance(name, str) or not name:
            continue
        parsed.append(
            (name, _num(row.get("total_usage")), int(_num(row.get("request_count"))))
        )
    parsed.sort(key=lambda item: item[1], reverse=True)
    return parsed


def _print_breakdown(
    span: str, models: list[tuple[str, float, int]], top: int
) -> None:
    """Render the ranked per-model table (ANSI, same family as chart)."""
    print(f"{BOLD_CYAN}OpenRouter spend by model — {SPAN_LABELS[span]}{RESET}")
    if not models:
        print("  no spend in this window")
        return
    total = sum(spend for _, spend, _ in models)
    requests = sum(req for _, _, req in models)
    width = 20
    shown = models[:top]
    if len(models) > top:
        rest = models[top:]
        shown = [
            *shown,
            (
                f"… other ({len(rest)} models)",
                sum(s for _, s, _ in rest),
                sum(r for _, _, r in rest),
            ),
        ]
    for name, spend, req in shown:
        share = spend / total if total > 0 else 0.0
        n = max(1, round(width * share)) if spend > 0 else 0
        bar = f"{YELLOW}{'█' * n}{RESET}{' ' * (width - n)}"
        per = f"${spend / req:.4f}" if req else "     —"
        print(
            f"  {name:42s} {YELLOW}${spend:>7.2f}{RESET}  {bar} "
            f"{share * 100:3.0f}%  {req:>7,}  {per}"
        )
    print(f"  {'─' * 60}")
    print(
        f"  {YELLOW}${total:.2f}{RESET} total · {len(models)} models "
        f"· {requests:,} requests"
    )


@cli.command()
@click.option(
    "--span",
    type=click.Choice(SPANS),
    default="month",
    show_default=True,
    help="Time window: day, week, month, 3m, 6m, year, all.",
)
@click.option(
    "--top",
    type=click.IntRange(1, 50),
    default=10,
    show_default=True,
    help="Max models to list before folding the tail into an 'other' row.",
)
def breakdown(span: str, top: int) -> None:
    """Ranked per-model spend breakdown for a time span."""
    rows = _fetch_analytics(span, dimensions=["model"])
    _print_breakdown(span, _parse_model_rows(rows), top)


def main():
    """Entry point for the CLI."""
    cli()


if __name__ == "__main__":
    main()
