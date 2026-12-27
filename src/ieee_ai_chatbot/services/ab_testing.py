"""Live A/B testing harness for comparing chat agent variants."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, Callable, Iterable

CONFIG_ERROR = "Invalid A/B configuration"


class ConfigError(ValueError):
    """Raised when an A/B config or case file is invalid."""


@dataclass(frozen=True)
class Variant:
    name: str
    overrides: dict[str, Any] = field(default_factory=dict)
    system_prompt: str | None = None
    prompt_file: str | None = None


@dataclass(frozen=True)
class Case:
    id: str
    question: str
    expect_any: tuple[str, ...] = ()
    forbid: tuple[str, ...] = ()


def _settings_field_types() -> dict[str, str]:
    from ..core.config import Settings

    return {item.name: str(item.type) for item in fields(Settings)}


def _validate_overrides(name: str, overrides: dict[str, Any]) -> None:
    if not isinstance(overrides, dict):
        raise ConfigError(f"{CONFIG_ERROR}: variant '{name}' overrides must be an object")

    field_types = _settings_field_types()
    for key, value in overrides.items():
        if key not in field_types:
            raise ConfigError(f"{CONFIG_ERROR}: variant '{name}' has unknown override '{key}'")
        expected = field_types[key]
        if expected == "int" and (not isinstance(value, int) or isinstance(value, bool)):
            raise ConfigError(f"{CONFIG_ERROR}: '{key}' must be an integer")
        if expected == "float" and (not isinstance(value, (int, float)) or isinstance(value, bool)):
            raise ConfigError(f"{CONFIG_ERROR}: '{key}' must be a number")
        if expected == "bool" and not isinstance(value, bool):
            raise ConfigError(f"{CONFIG_ERROR}: '{key}' must be a boolean")
        if expected == "str" and not isinstance(value, str):
            raise ConfigError(f"{CONFIG_ERROR}: '{key}' must be a string")


def load_config(path: str | Path) -> tuple[list[Variant], Path | None, int]:
    """Return (variants, cases path, default repeats) from an A/B JSON config."""
    config_path = Path(path)
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{CONFIG_ERROR}: cannot read {config_path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"{CONFIG_ERROR}: top-level value must be an object")

    raw_variants = data.get("variants")
    if not isinstance(raw_variants, list) or not raw_variants:
        raise ConfigError(f"{CONFIG_ERROR}: 'variants' must be a non-empty list")

    variants: list[Variant] = []
    seen: set[str] = set()
    base_dir = config_path.resolve().parent
    for raw in raw_variants:
        if not isinstance(raw, dict):
            raise ConfigError(f"{CONFIG_ERROR}: each variant must be an object")
        name = raw.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"{CONFIG_ERROR}: each variant needs a non-empty 'name'")
        name = name.strip()
        if name in seen:
            raise ConfigError(f"{CONFIG_ERROR}: duplicate variant '{name}'")
        seen.add(name)

        overrides = raw.get("overrides", {})
        _validate_overrides(name, overrides)

        prompt_file = raw.get("prompt_file")
        system_prompt = raw.get("system_prompt")
        if prompt_file is not None and system_prompt is not None:
            raise ConfigError(f"{CONFIG_ERROR}: variant '{name}' cannot set both prompt_file and system_prompt")
        if prompt_file is not None:
            if not isinstance(prompt_file, str):
                raise ConfigError(f"{CONFIG_ERROR}: variant '{name}' prompt_file must be a string")
            prompt_path = (base_dir / prompt_file).resolve()
            try:
                system_prompt = prompt_path.read_text(encoding="utf-8").strip()
            except OSError as exc:
                raise ConfigError(f"{CONFIG_ERROR}: cannot read prompt file {prompt_path}: {exc}") from exc
            if not system_prompt:
                raise ConfigError(f"{CONFIG_ERROR}: prompt file {prompt_path} is empty")
        elif system_prompt is not None and not isinstance(system_prompt, str):
            raise ConfigError(f"{CONFIG_ERROR}: variant '{name}' system_prompt must be a string")

        variants.append(Variant(name=name, overrides=dict(overrides), system_prompt=system_prompt, prompt_file=prompt_file))

    cases_path = data.get("cases")
    resolved_cases: Path | None = None
    if cases_path is not None:
        if not isinstance(cases_path, str):
            raise ConfigError(f"{CONFIG_ERROR}: 'cases' must be a string path")
        resolved_cases = (base_dir / cases_path).resolve()

    repeats = data.get("repeats", 1)
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ConfigError(f"{CONFIG_ERROR}: 'repeats' must be an integer >= 1")

    return variants, resolved_cases, repeats


def load_cases(path: str | Path) -> list[Case]:
    case_path = Path(path)
    try:
        data = json.loads(case_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ConfigError(f"{CONFIG_ERROR}: cannot read cases {case_path}: {exc}") from exc

    if isinstance(data, dict):
        data = data.get("cases")
    if not isinstance(data, list) or not data:
        raise ConfigError(f"{CONFIG_ERROR}: cases must be a non-empty list")

    cases: list[Case] = []
    seen: set[str] = set()
    for index, item in enumerate(data, 1):
        if not isinstance(item, dict):
            raise ConfigError(f"{CONFIG_ERROR}: case #{index} must be an object")
        case_id = item.get("id") or f"case-{index}"
        question = item.get("question")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ConfigError(f"{CONFIG_ERROR}: case #{index} has an invalid id")
        if case_id in seen:
            raise ConfigError(f"{CONFIG_ERROR}: duplicate case id '{case_id}'")
        seen.add(case_id)
        if not isinstance(question, str) or not question.strip():
            raise ConfigError(f"{CONFIG_ERROR}: case '{case_id}' needs a non-empty question")
        expect_any = item.get("expect_any", [])
        forbid = item.get("forbid", [])
        if not isinstance(expect_any, list) or not all(isinstance(v, str) for v in expect_any):
            raise ConfigError(f"{CONFIG_ERROR}: case '{case_id}' expect_any must be a list of strings")
        if not isinstance(forbid, list) or not all(isinstance(v, str) for v in forbid):
            raise ConfigError(f"{CONFIG_ERROR}: case '{case_id}' forbid must be a list of strings")
        cases.append(Case(id=case_id, question=question, expect_any=tuple(expect_any), forbid=tuple(forbid)))
    return cases


def evaluate_answer(case: Case, answer: str, latency_ms: float, error: str | None = None) -> dict[str, Any]:
    text = (answer or "").lower()
    hits = [keyword for keyword in case.expect_any if keyword.lower() in text]
    forbidden_hits = [keyword for keyword in case.forbid if keyword.lower() in text]
    keyword_hit_rate = (len(hits) / len(case.expect_any)) if case.expect_any else 1.0
    passed = error is None and (not case.expect_any or bool(hits))
    return {
        "case_id": case.id,
        "question": case.question,
        "answer": (answer or "")[:500],
        "hits": hits,
        "forbidden_hits": forbidden_hits,
        "keyword_hit_rate": round(keyword_hit_rate, 4),
        "passed": passed,
        "error": error,
        "latency_ms": round(latency_ms, 2),
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return round(ordered[position], 2)


def summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(runs)
    if total == 0:
        return {
            "runs": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "keyword_hit_rate": 0.0,
            "violation_rate": 0.0,
            "error_rate": 0.0,
            "latency_ms_mean": 0.0,
            "latency_ms_p50": 0.0,
            "latency_ms_p95": 0.0,
            "score": 0.0,
        }

    passed = sum(1 for run in runs if run["passed"])
    hits = sum(run["keyword_hit_rate"] for run in runs) / total
    violations = sum(1 for run in runs if run["forbidden_hits"]) / total
    errors = sum(1 for run in runs if run["error"]) / total
    latencies = [run["latency_ms"] for run in runs]
    pass_rate = passed / total
    score = round(pass_rate * 100 - violations * 50 - errors * 50, 2)
    return {
        "runs": total,
        "passed": passed,
        "pass_rate": round(pass_rate, 4),
        "keyword_hit_rate": round(hits, 4),
        "violation_rate": round(violations, 4),
        "error_rate": round(errors, 4),
        "latency_ms_mean": round(sum(latencies) / total, 2),
        "latency_ms_p50": round(median(latencies), 2),
        "latency_ms_p95": _percentile(latencies, 0.95),
        "score": score,
    }


def rank_variants(report: dict[str, Any]) -> list[str]:
    ordered = sorted(
        report.get("variants", []),
        key=lambda item: (
            -item["summary"]["pass_rate"],
            item["summary"]["violation_rate"],
            item["summary"]["error_rate"],
            item["summary"]["latency_ms_mean"],
        ),
    )
    return [item["name"] for item in ordered]


def _default_agent_factory(base_settings: Any, variant: Variant):
    from ..agents.factory import AgentFactory

    settings = replace(base_settings, **variant.overrides) if variant.overrides else base_settings
    agent = AgentFactory.create(settings)
    if variant.system_prompt:
        agent.set_system_prompt(variant.system_prompt)
    return agent


def run_variants(
    variants: Iterable[Variant],
    cases: list[Case],
    *,
    repeats: int = 1,
    settings: Any = None,
    agent_factory: Callable[[Any, Variant], Any] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    if repeats < 1:
        raise ConfigError(f"{CONFIG_ERROR}: repeats must be >= 1")

    variant_list = list(variants)
    if not variant_list:
        raise ConfigError(f"{CONFIG_ERROR}: at least one variant is required")
    if not cases:
        raise ConfigError(f"{CONFIG_ERROR}: at least one case is required")

    factory = agent_factory or _default_agent_factory
    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "repeats": repeats,
        "num_cases": len(cases),
        "variants": [],
    }

    for variant in variant_list:
        agent = factory(settings, variant)
        runs: list[dict[str, Any]] = []
        for repeat_index in range(repeats):
            for case in cases:
                if progress:
                    progress(f"[{variant.name}] {case.id} ({repeat_index + 1}/{repeats})")
                started = time.perf_counter()
                error: str | None = None
                answer = ""
                try:
                    result = agent.answer(case.question, history_text="", generate_suggestions=False)
                    answer = result[0] if isinstance(result, tuple) else str(result)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                latency_ms = (time.perf_counter() - started) * 1000
                runs.append(evaluate_answer(case, answer, latency_ms, error=error))

        report["variants"].append(
            {
                "name": variant.name,
                "overrides": variant.overrides,
                "system_prompt_overridden": bool(variant.system_prompt),
                "runs": runs,
                "summary": summarize_runs(runs),
            }
        )

    report["ranking"] = rank_variants(report)
    report["winner"] = report["ranking"][0] if report["ranking"] else None
    return report


def render_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# A/B test report",
        "",
        f"- Generated: {report.get('generated_at', '?')}",
        f"- Cases: {report.get('num_cases', 0)} · Repeats: {report.get('repeats', 1)}",
        f"- Winner: **{report.get('winner') or 'n/a'}**",
        "",
        "| Variant | Pass rate | Keyword hit | Violations | Errors | Mean latency | Score |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report.get("variants", []):
        summary = item["summary"]
        lines.append(
            f"| {item['name']} | {summary['pass_rate']:.0%} | {summary['keyword_hit_rate']:.0%} "
            f"| {summary['violation_rate']:.0%} | {summary['error_rate']:.0%} "
            f"| {summary['latency_ms_mean']:.0f} ms | {summary['score']:.1f} |"
        )
    lines.append("")
    lines.append("Ranking: " + " → ".join(report.get("ranking", [])))
    return "\n".join(lines) + "\n"
