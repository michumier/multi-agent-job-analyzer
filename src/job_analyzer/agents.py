"""The agents: one planner, three parallel workers, one judge.

Each node is built by a factory that closes over the LLM, so tests can pass a
fake model and run the real graph offline.
"""

from __future__ import annotations

import json
import os
import time

from .llm import call_llm, json_instructions, parse_json
from .resilience import InjectedFailure, run_resilient
from .state import (
    WORKER_SCHEMAS, WORKERS, CvFitOutput, Plan, Settings, State, Task, Verdict,
)

LANGUAGE = os.getenv("REPORT_LANGUAGE", "Spanish")
MAX_OFFER_CHARS = 12_000

PLANNER_PROMPT = f"""ROLE: planner
You coordinate a team that analyses a job offer for one candidate.
Available workers:
- requirements: extracts must-haves, nice-to-haves, seniority, stack, location.
- company: reads what the offer reveals about the company, product, stage, culture and red flags.
- cv_fit: compares the candidate CV with the offer, requirement by requirement, with evidence.
Pick the workers worth running for THIS offer (cv_fit is always needed) and give each a
specific focus based on what is unusual or important in the offer.
Write free-text fields in {LANGUAGE}."""

WORKER_PROMPTS = {
    "requirements": f"""ROLE: requirements
You are a technical recruiter. Extract what the offer actually asks for.
Separate hard requirements from nice-to-haves; do not invent requirements that are not in the text.
Write free-text fields in {LANGUAGE}.""",
    "company": f"""ROLE: company
You are a careers analyst. Using ONLY the offer text, describe the company and the team:
product, stage signals (startup, scale-up, consultancy, corporate), culture signals and red flags
(vague scope, unpaid tests, unrealistic stack lists, salary hidden...). Say "not stated" when unknown.
Write free-text fields in {LANGUAGE}.""",
    "cv_fit": f"""ROLE: cv_fit
You are a hiring manager. Take the 10 most important requirements of the offer (at most 10) and
rate the candidate's CV against each as strong, partial or missing, quoting concrete evidence from
the CV in under 25 words. Be honest: "missing" is useful.
Then list up to 5 transferable experiences and up to 5 talking points for an interview.
Write free-text fields in {LANGUAGE}.""",
}

JUDGE_PROMPT = f"""ROLE: judge
You receive the reports of several worker agents about one job offer and one candidate.
Decide how good a fit this is (score 0-100) and whether to apply.
Some workers may have FAILED: say what that means for your confidence instead of guessing their part.
Only put a worker in "redo" if its report is present but too weak or contradictory to judge on,
and write concrete feedback for it. Leave "redo" empty otherwise.
Write free-text fields in {LANGUAGE}."""


def _offer_block(offer: str) -> str:
    return f"<offer>\n{offer[:MAX_OFFER_CHARS]}\n</offer>"


# ---------------------------------------------------------------- planner

def default_plan() -> Plan:
    return Plan(
        rationale="Static fallback plan: run every worker with a generic focus.",
        tasks=[Task(worker=w, focus="general analysis") for w in WORKERS],
    )


def make_planner(llm):
    def planner(state: State) -> dict:
        try:
            plan = parse_json(
                call_llm(llm, PLANNER_PROMPT + json_instructions(Plan), _offer_block(state["offer"])),
                Plan,
            )
            seen, tasks = set(), []
            for task in plan.tasks:  # drop duplicates the model might emit
                if task.worker not in seen:
                    seen.add(task.worker)
                    tasks.append(task)
            if "cv_fit" not in seen:
                tasks.append(Task(worker="cv_fit", focus="general fit"))
            plan.tasks = tasks
            note = f"plan: {', '.join(t.worker for t in tasks)}"
        except Exception as exc:  # noqa: BLE001
            plan = default_plan()
            note = f"planner failed ({type(exc).__name__}) -> static fallback plan with all workers"
        return {"plan": plan, "round": 1, "events": [f"planner: {note}"]}

    return planner


# ---------------------------------------------------------------- workers

def make_worker(name: str, llm, settings: Settings):
    schema = WORKER_SCHEMAS[name]
    system = WORKER_PROMPTS[name] + json_instructions(schema)

    def worker(payload: dict) -> dict:
        failure = payload.get("failure") or {}
        mode = failure.get("mode") if failure.get("worker") == name else None

        user = f"Focus: {payload['focus']}\n\n{_offer_block(payload['offer'])}"
        if name == "cv_fit":
            user += f"\n\n<cv>\n{payload['cv']}\n</cv>"
        if payload.get("feedback"):
            user += f"\n\nThe judge rejected your previous report. Fix this: {payload['feedback']}"

        def attempt(n: int) -> dict:
            if mode == "crash":
                raise InjectedFailure("injected crash")
            if mode == "flaky" and n == 1:
                raise InjectedFailure("injected transient error (e.g. HTTP 503)")
            if mode == "timeout":
                time.sleep(settings.timeout_s + 0.5)
            text = "Sorry, I can't help with that." if mode == "garbage" else call_llm(llm, system, user)
            return parse_json(text, schema).model_dump()

        result = run_resilient(
            name, attempt,
            max_attempts=settings.max_attempts, timeout_s=settings.timeout_s,
            backoff_s=settings.backoff_s, round_=payload["round"],
        )
        events = [f"retry -> {e}" for e in result.attempt_errors]
        if result.status == "ok":
            events.append(f"ok in {result.seconds}s ({result.attempts} attempt(s))")
        else:
            events.append(f"FAILED after {result.attempts} attempts -> continuing without it")
        return {"results": {name: result}, "events": [f"{name}: {e}" for e in events]}

    return worker


# ---------------------------------------------------------------- judge

_CONFIDENCE = ["low", "medium", "high"]


def heuristic_verdict(state: State, reason: str) -> Verdict:
    """Used when the judge itself fails: score from cv_fit matches, if any."""
    cv_fit = state.get("results", {}).get("cv_fit")
    if cv_fit and cv_fit.status == "ok":
        matches = CvFitOutput.model_validate(cv_fit.output).matches
        points = sum({"strong": 1, "partial": 0.5}.get(m.level, 0) for m in matches)
        score = round(100 * points / max(len(matches), 1))
    else:
        score = 0
    return Verdict(
        score=score,
        recommendation="apply" if score >= 70 else "apply_with_tweaks" if score >= 45 else "skip",
        confidence="low",
        summary=f"Judge unavailable ({reason}); heuristic score computed from cv_fit matches. Review manually.",
        strengths=[], gaps=[],
    )


def make_judge(llm, settings: Settings):
    def judge(state: State) -> dict:
        results = state.get("results", {})
        planned = [t.worker for t in state["plan"].tasks]
        sections = []
        for worker in planned:
            r = results.get(worker)
            body = json.dumps(r.output, ensure_ascii=False) if r and r.status == "ok" else f"FAILED: {r.error if r else 'no result'}"
            sections.append(f"## {worker}\n{body}")
        user = _offer_block(state["offer"]) + "\n\n# Worker reports\n" + "\n\n".join(sections)

        events = []
        try:
            verdict = parse_json(call_llm(llm, JUDGE_PROMPT + json_instructions(Verdict), user), Verdict)
        except Exception as exc:  # noqa: BLE001
            verdict = heuristic_verdict(state, type(exc).__name__)
            events.append(f"judge failed ({type(exc).__name__}) -> heuristic verdict")

        # Guardrails enforced in code, not left to the model.
        failed = [w for w in planned if not results.get(w) or results[w].status == "failed"]
        cap = "low" if "cv_fit" in failed else "medium" if failed else "high"
        if _CONFIDENCE.index(verdict.confidence) > _CONFIDENCE.index(cap):
            events.append(f"confidence capped {verdict.confidence} -> {cap} (failed: {', '.join(failed)})")
            verdict.confidence = cap
        if "cv_fit" in failed and verdict.recommendation != "needs_review":
            events.append(f"recommendation {verdict.recommendation} -> needs_review (no CV analysis)")
            verdict.recommendation = "needs_review"
        elif "cv_fit" not in failed and verdict.recommendation == "needs_review":
            # Reserved for the system: with a CV analysis the judge must commit to an answer.
            verdict.recommendation = "apply_with_tweaks" if verdict.score >= 45 else "skip"
            events.append(f"needs_review is system-only -> {verdict.recommendation}")

        redo = {w: fb for w, fb in verdict.redo.items() if w in planned and w not in failed}
        if redo and state["round"] >= settings.max_rounds:
            events.append(f"judge asked to redo {list(redo)} but max rounds reached -> finishing")
            redo = {}
        verdict.redo = redo

        update: dict = {"verdict": verdict}
        if redo:
            update["round"] = state["round"] + 1
            events.append(f"redo requested for {list(redo)} -> round {update['round']}")
        else:
            events.append(f"score {verdict.score}/100, {verdict.recommendation}, confidence {verdict.confidence}")
        update["events"] = [f"judge: {e}" for e in events]
        return update

    return judge
