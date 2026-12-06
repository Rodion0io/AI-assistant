"""Gateway administration CLI.

    uv run python -m assistant.harness.gateway health
    uv run python -m assistant.harness.gateway models
    uv run python -m assistant.harness.gateway user create --user alice --budget 5 --period 30d
    uv run python -m assistant.harness.gateway key create --alias alice-telegram --user alice \
        --budget 2 --period 30d --models assistant-default,assistant-embedding --rpm 30
    uv run python -m assistant.harness.gateway key info            # key from ASSISTANT_LLM_API_KEY
    uv run python -m assistant.harness.gateway spend --days 7

Requires LITELLM_ADMIN_BASE_URL and LITELLM_MASTER_KEY. Keys are never accepted
as command-line arguments (they would leak into shell history and process lists).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime, timedelta

from .admin import BudgetStatus, GatewayAdminClient, GatewayAdminError, KeySpec
from .config import GatewayAdminConfig
from .usage import (
    SpendLogQuery,
    SpendLogsClient,
    SpendLogsError,
    SpendTotals,
    fetch_all_logs,
    summarize_spend,
)


def _budget_line(status: BudgetStatus) -> str:
    limit = "∞" if status.max_budget_usd is None else f"${status.max_budget_usd:.4f}"
    remaining = "∞" if status.remaining_usd is None else f"${status.remaining_usd:.4f}"
    return (
        f"spend=${status.spend_usd:.6f} budget={limit} remaining={remaining} "
        f"period={status.budget_duration or '-'} reset_at={status.budget_reset_at or '-'} "
        f"models={','.join(status.models) or 'all'} blocked={status.blocked}"
    )


def _table(title: str, rows: dict[str, SpendTotals]) -> str:
    lines = [
        f"\n{title}",
        f"{'name':<32}{'req':>7}{'fail':>6}{'in_tok':>10}{'out_tok':>10}{'usd':>12}",
    ]
    for name, item in rows.items():
        lines.append(
            f"{name[:31]:<32}{item.requests:>7}{item.failed_requests:>6}"
            f"{item.input_tokens:>10}{item.output_tokens:>10}{item.spend_usd:>12.6f}"
        )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m assistant.harness.gateway")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="Gateway liveliness")
    sub.add_parser("models", help="Model aliases configured in the router")

    user = sub.add_parser("user", help="Gateway users and their budgets").add_subparsers(
        dest="action", required=True
    )
    create_user = user.add_parser("create")
    create_user.add_argument("--user", required=True)
    create_user.add_argument("--budget", type=float)
    create_user.add_argument("--period", help="Budget reset period, e.g. 30d")
    create_user.add_argument("--models", default="")
    info_user = user.add_parser("info")
    info_user.add_argument("--user", required=True)

    key = sub.add_parser("key", help="Virtual keys").add_subparsers(dest="action", required=True)
    create_key = key.add_parser("create")
    create_key.add_argument("--alias", required=True)
    create_key.add_argument("--user")
    create_key.add_argument("--budget", type=float)
    create_key.add_argument("--period")
    create_key.add_argument("--models", default="")
    create_key.add_argument("--rpm", type=int)
    create_key.add_argument("--tpm", type=int)
    create_key.add_argument("--parallel", type=int)
    create_key.add_argument("--expires", help="Key lifetime, e.g. 90d")
    for name in ("info", "block", "unblock"):
        action = key.add_parser(name)
        action.add_argument(
            "--key-env",
            default="ASSISTANT_LLM_API_KEY",
            help="Environment variable that holds the virtual key",
        )

    spend = sub.add_parser("spend", help="Spend and token report from gateway logs")
    spend.add_argument("--days", type=float, default=7)
    spend.add_argument("--json", action="store_true")
    spend.add_argument("--request-id", help="Find a spend row by LiteLLM request or call ID")
    return parser


def _models(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _key_from_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise ValueError(f"Environment variable {name} with a virtual key is not set.")
    return value


async def _run(args: argparse.Namespace, config: GatewayAdminConfig) -> int:
    if args.command == "spend":
        end = datetime.now(UTC)
        start = end - timedelta(days=args.days)
        async with SpendLogsClient(config) as logs:
            if args.request_id:
                page = await logs.list_logs(SpendLogQuery(start, end, request_id=args.request_id))
                if not page.records:
                    print("Spend row not found yet. Check the ID and time range.", file=sys.stderr)
                    return 1
                print(
                    json.dumps([asdict(row) for row in page.records], ensure_ascii=False, indent=2)
                )
                return 0
            records = await fetch_all_logs(logs, start, end)
        report = summarize_spend(records)
        if args.json:
            print(json.dumps(asdict(report), ensure_ascii=False, indent=2))
        else:
            total = report.total
            print(
                f"Period: last {args.days:g} days. Requests: {total.requests}, "
                f"failed: {total.failed_requests}, tokens: {total.total_tokens}, "
                f"spend: ${total.spend_usd:.6f}"
            )
            print(_table("By model", report.by_model))
            print(_table("By user", report.by_user))
            print(_table("By key alias", report.by_key_alias))
        return 0

    async with GatewayAdminClient(config) as admin:
        if args.command == "health":
            healthy = await admin.health()
            print("gateway: alive" if healthy else "gateway: unavailable")
            return 0 if healthy else 1
        if args.command == "models":
            print("\n".join(await admin.list_models()))
            return 0
        if args.command == "user":
            if args.action == "create":
                status = await admin.create_user(
                    args.user,
                    max_budget_usd=args.budget,
                    budget_duration=args.period,
                    models=_models(args.models),
                )
            else:
                status = await admin.user_budget(args.user)
            print(f"user={args.user} {_budget_line(status)}")
            return 0
        if args.action == "create":
            created = await admin.generate_key(
                KeySpec(
                    alias=args.alias,
                    user_id=args.user,
                    models=_models(args.models),
                    max_budget_usd=args.budget,
                    budget_duration=args.period,
                    rpm_limit=args.rpm,
                    tpm_limit=args.tpm,
                    max_parallel_requests=args.parallel,
                    duration=args.expires,
                )
            )
            print(f"alias={created.alias} user={created.user_id} expires={created.expires}")
            print("Store this key in a secret store now; it is shown only once:")
            print(created.key)
            return 0
        key = _key_from_env(args.key_env)
        if args.action == "info":
            print(_budget_line(await admin.key_budget(key)))
        elif args.action == "block":
            await admin.block_key(key)
            print("blocked")
        else:
            await admin.unblock_key(key)
            print("unblocked")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        config = GatewayAdminConfig.from_env()
        return asyncio.run(_run(args, config))
    except (ValueError, GatewayAdminError, SpendLogsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
