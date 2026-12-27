#!/usr/bin/env python3
"""Run live A/B experiments against the IEEE AI Chatbot.

Examples:
    python scripts/ab_test.py --config evaluation/ab_config.json --dry-run
    python scripts/ab_test.py --config evaluation/ab_config.json --repeats 2 --yes

This makes real Gemini/Pinecone calls. Use --dry-run to validate the config
without spending API quota.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ieee_ai_chatbot.ab_testing import (  # noqa: E402
    ConfigError,
    load_cases,
    load_config,
    render_markdown_report,
    run_variants,
)
from ieee_ai_chatbot.config import Settings  # noqa: E402


def _resolve(value: str | None, default: Path) -> Path:
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else (ROOT / path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run live A/B tests for the chatbot.")
    parser.add_argument("--config", default="evaluation/ab_config.json")
    parser.add_argument("--cases", help="Override the cases file from the config")
    parser.add_argument("--repeats", type=int, help="Override the config repeat count")
    parser.add_argument("--max-cases", type=int, help="Only run the first N cases")
    parser.add_argument("--out", help="Report path (default: evaluation/results/ab-<timestamp>.json)")
    parser.add_argument("--dry-run", action="store_true", help="Validate config and print the plan")
    parser.add_argument("--yes", action="store_true", help="Skip the live-call confirmation")
    args = parser.parse_args(argv)

    config_path = _resolve(args.config, ROOT / "evaluation" / "ab_config.json")
    try:
        variants, config_cases, config_repeats = load_config(config_path)
        cases_path = _resolve(args.cases, config_cases) if args.cases else config_cases
        if cases_path is None:
            raise ConfigError("No cases file configured. Set 'cases' in the config or pass --cases.")
        cases = load_cases(cases_path)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    repeats = args.repeats if args.repeats is not None else config_repeats
    if repeats < 1:
        print("error: --repeats must be >= 1", file=sys.stderr)
        return 2
    if args.max_cases is not None:
        if args.max_cases < 1:
            print("error: --max-cases must be >= 1", file=sys.stderr)
            return 2
        cases = cases[: args.max_cases]

    print(f"Config: {config_path}")
    print(f"Cases:  {cases_path} ({len(cases)} selected)")
    print(f"Repeats: {repeats} · LLM calls: {len(variants) * len(cases) * repeats}")
    for variant in variants:
        overrides = ", ".join(f"{key}={value!r}" for key, value in variant.overrides.items()) or "none"
        prompt = "custom" if variant.system_prompt else "default"
        print(f"  - {variant.name}: overrides={overrides}; prompt={prompt}")

    if args.dry_run:
        print("\nDry run: config is valid; no API calls made.")
        return 0

    settings = Settings.from_env()
    ok, missing = settings.validate_required()
    if not ok:
        print(f"error: missing required settings: {', '.join(missing)}", file=sys.stderr)
        return 2

    if not args.yes:
        answer = input(f"\nRun {len(variants) * len(cases) * repeats} live LLM calls? [y/N] ").strip().lower()
        if answer not in {"y", "yes"}:
            print("Aborted.")
            return 1

    report = run_variants(
        variants,
        cases,
        repeats=repeats,
        settings=settings,
        progress=lambda message: print(f"  {message}", flush=True),
    )

    out_path = _resolve(
        args.out,
        ROOT / "evaluation" / "results" / f"ab-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json",
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")

    print()
    print(render_markdown_report(report))
    print(f"JSON report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
