"""Offline tests for the live A/B harness."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from ieee_ai_chatbot.ab_testing import (
    Case,
    ConfigError,
    Variant,
    evaluate_answer,
    load_cases,
    load_config,
    rank_variants,
    render_markdown_report,
    run_variants,
    summarize_runs,
)


def _write_config(tmp_path, payload):
    path = tmp_path / "ab_config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_load_config_reads_variants_cases_repeats_and_prompt(tmp_path):
    (tmp_path / "prompts").mkdir()
    (tmp_path / "prompts" / "v2.txt").write_text("Be exact.", encoding="utf-8")
    (tmp_path / "cases.json").write_text(json.dumps([{"id": "q", "question": "Hi"}]), encoding="utf-8")
    path = _write_config(tmp_path, {
        "cases": "cases.json",
        "repeats": 2,
        "variants": [
            {"name": "baseline", "overrides": {}},
            {"name": "v2", "overrides": {"temperature": 0.0}, "prompt_file": "prompts/v2.txt"},
        ],
    })

    variants, cases_path, repeats = load_config(path)

    assert [variant.name for variant in variants] == ["baseline", "v2"]
    assert variants[1].system_prompt == "Be exact."
    assert cases_path == (tmp_path / "cases.json").resolve()
    assert repeats == 2


def test_load_config_rejects_unknown_or_bad_fields(tmp_path):
    path = _write_config(tmp_path, {
        "variants": [{"name": "bad", "overrides": {"not_a_setting": 1}}],
    })
    with pytest.raises(ConfigError):
        load_config(path)

    path = _write_config(tmp_path, {
        "variants": [{"name": "bad", "overrides": {"retriever_k": "eight"}}],
    })
    with pytest.raises(ConfigError):
        load_config(path)

    path = _write_config(tmp_path, {
        "variants": [{"name": "bad", "overrides": {"internet_fallback_enabled": "yes"}}],
    })
    with pytest.raises(ConfigError):
        load_config(path)


def test_load_config_rejects_duplicates_and_missing_prompt(tmp_path):
    path = _write_config(tmp_path, {
        "variants": [{"name": "a"}, {"name": "a"}],
    })
    with pytest.raises(ConfigError):
        load_config(path)

    path = _write_config(tmp_path, {
        "variants": [{"name": "a", "prompt_file": "missing.txt"}],
    })
    with pytest.raises(ConfigError):
        load_config(path)

    path = _write_config(tmp_path, {
        "variants": [{"name": "a"}],
        "repeats": 0,
    })
    with pytest.raises(ConfigError):
        load_config(path)


def test_load_cases_validates_shape(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([{"id": "chair", "question": "Who?", "expect_any": ["Name"]}]), encoding="utf-8")
    cases = load_cases(path)
    assert cases == [Case(id="chair", question="Who?", expect_any=("Name",), forbid=())]

    path.write_text(json.dumps([{"id": "chair", "question": ""}]), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_cases(path)

    path.write_text(json.dumps([{"id": "x", "question": "Q", "forbid": "Google"}]), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_cases(path)


def test_evaluate_answer_uses_any_of_and_forbidden_terms():
    case = Case(id="authors", question="Who made it?", expect_any=("Yousef", "Nada"), forbid=("Google",))

    passed = evaluate_answer(case, "Yousef Koriem made it.", 12.5)
    assert passed["passed"] is True
    assert passed["hits"] == ["Yousef"]
    assert passed["keyword_hit_rate"] == 0.5
    assert passed["latency_ms"] == 12.5

    failed = evaluate_answer(case, "It was made by Google Gemini.", 20.0)
    assert failed["passed"] is False
    assert failed["forbidden_hits"] == ["Google"]

    errored = evaluate_answer(case, "Yousef", 1.0, error="RuntimeError: boom")
    assert errored["passed"] is False
    assert errored["error"] == "RuntimeError: boom"


def test_summarize_and_rank_variants():
    good = evaluate_answer(Case("a", "q", ("x",)), "x", 10.0)
    bad = evaluate_answer(Case("a", "q", ("x",)), "y", 5.0)
    summary_good = summarize_runs([good])
    summary_bad = summarize_runs([bad])
    report = {
        "variants": [
            {"name": "bad", "summary": summary_bad},
            {"name": "good", "summary": summary_good},
        ]
    }

    assert summary_good["pass_rate"] == 1.0
    assert summary_good["score"] == 100.0
    assert rank_variants(report) == ["good", "bad"]


def test_run_variants_with_fake_agent_and_errors():
    cases = [
        Case(id="chair", question="Who is the chair?", expect_any=("Mohamed Sharaf",)),
        Case(id="authors", question="Who made this chatbot?", expect_any=("Yousef Koriem",), forbid=("Google",)),
    ]

    class FakeAgent:
        def __init__(self, variant):
            self.variant = variant

        def answer(self, question, history_text="", generate_suggestions=False):
            if self.variant.name == "broken":
                raise RuntimeError("boom")
            if "chatbot" in question:
                return "Yousef Koriem, Nada Haimn, and Ahmed Moataz made it.", [], "", "High", [], []
            return "Mohamed Sharaf is the chair.", ["doc"], "run-1", "High", [], []

    variants = [Variant("baseline"), Variant("broken")]
    seen_prompts = []

    def factory(_settings, variant):
        seen_prompts.append(variant.system_prompt)
        return FakeAgent(variant)

    report = run_variants(variants, cases, repeats=1, agent_factory=factory)

    assert report["winner"] == "baseline"
    assert report["variants"][0]["summary"]["pass_rate"] == 1.0
    assert report["variants"][1]["summary"]["error_rate"] == 1.0
    assert len(report["variants"][1]["runs"]) == 2
    assert seen_prompts == [None, None]

    rendered = render_markdown_report(report)
    assert "A/B test report" in rendered
    assert "baseline" in rendered
    assert "Winner" in rendered


def test_run_variants_rejects_empty_inputs():
    with pytest.raises(ConfigError):
        run_variants([], [Case("a", "q")], agent_factory=lambda *_: object())
    with pytest.raises(ConfigError):
        run_variants([Variant("a")], [], agent_factory=lambda *_: object())
