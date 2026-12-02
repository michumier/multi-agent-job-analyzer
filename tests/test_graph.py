"""Offline tests: the real graph, a fake model, and every failure mode."""

from __future__ import annotations

import pytest
from fakes import VERDICT, FakeLLM

from job_analyzer.__main__ import scrub_pii
from job_analyzer.graph import build_graph
from job_analyzer.state import Settings

FAST = Settings(max_attempts=3, timeout_s=2, backoff_s=0, max_rounds=2)


def run(llm=None, failure=None, settings=FAST):
    graph = build_graph(llm or FakeLLM(), settings)
    return graph.invoke({"offer": "AI Engineer, Python, LangGraph", "cv": "Python dev",
                         "failure": failure, "events": []})


def test_happy_path():
    state = run()
    assert {r.status for r in state["results"].values()} == {"ok"}
    assert state["verdict"].score == 72 and state["verdict"].confidence == "high"
    assert "Degraded run" not in state["report"]


def test_workers_run_in_parallel_then_judge_once():
    llm = FakeLLM()
    run(llm)
    assert llm.calls == {"planner": 1, "requirements": 1, "company": 1, "cv_fit": 1, "judge": 1}


def test_crashing_worker_degrades_instead_of_killing_the_run():
    state = run(failure={"worker": "company", "mode": "crash"})
    company = state["results"]["company"]
    assert company.status == "failed" and company.attempts == 3
    assert state["verdict"].confidence == "medium"  # capped: a worker is missing
    assert "Degraded run" in state["report"] and "injected crash" in state["report"]


def test_cv_fit_failure_caps_confidence_to_low():
    state = run(failure={"worker": "cv_fit", "mode": "crash"})
    assert state["verdict"].confidence == "low"
    assert state["verdict"].recommendation == "needs_review"


def test_flaky_worker_recovers_on_retry():
    state = run(failure={"worker": "requirements", "mode": "flaky"})
    req = state["results"]["requirements"]
    assert req.status == "ok" and req.attempts == 2
    assert state["verdict"].confidence == "high"


def test_garbage_output_is_rejected_by_schema():
    state = run(failure={"worker": "company", "mode": "garbage"})
    assert state["results"]["company"].status == "failed"
    assert "no JSON object" in state["results"]["company"].error


def test_hung_worker_times_out():
    state = run(failure={"worker": "company", "mode": "timeout"},
                settings=Settings(max_attempts=1, timeout_s=0.2, backoff_s=0))
    assert state["results"]["company"].status == "failed"
    assert "timeout" in state["results"]["company"].error


def test_planner_garbage_falls_back_to_static_plan():
    state = run(FakeLLM(planner="no idea"))
    assert [t.worker for t in state["plan"].tasks] == ["requirements", "company", "cv_fit"]
    assert any("static fallback" in e for e in state["events"])


def test_planner_cannot_drop_cv_fit():
    plan = {"rationale": "x", "tasks": [{"worker": "company", "focus": "y"}]}
    state = run(FakeLLM(planner=plan))
    assert [t.worker for t in state["plan"].tasks] == ["company", "cv_fit"]
    assert "requirements" not in state["results"]


def test_judge_redo_loop_is_bounded():
    always_redo = {**VERDICT, "redo": {"requirements": "list the salary"}}
    llm = FakeLLM(judge=always_redo)
    state = run(llm)
    assert llm.calls["requirements"] == 2      # original + one redo
    assert llm.calls["judge"] == 2             # then max_rounds stops the loop
    assert state["results"]["requirements"].round == 2
    assert state["verdict"].redo == {}


def test_judge_cannot_choose_needs_review_itself():
    state = run(FakeLLM(judge={**VERDICT, "score": 55, "recommendation": "needs_review"}))
    assert state["verdict"].recommendation == "apply_with_tweaks"


def test_judge_failure_uses_heuristic_verdict():
    state = run(FakeLLM(judge="?"))
    v = state["verdict"]
    assert v.confidence == "low" and v.score == 75   # strong + partial over 2 matches
    assert "heuristic" in v.summary


@pytest.mark.parametrize("raw,expected", [
    ("mail me at ana.perez@gmail.com", "[email]"),
    ("tel +34 612 345 678", "[phone]"),
    ("see https://github.com/ana", "[link]"),
])
def test_pii_is_scrubbed(raw, expected):
    assert expected in scrub_pii(raw)


def test_scrub_keeps_date_ranges():
    assert scrub_pii("2019 - 2023") == "2019 - 2023"
