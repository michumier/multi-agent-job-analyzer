"""A scripted stand-in for the LLM so the real graph runs offline in tests."""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace

PLAN = {"rationale": "standard offer", "tasks": [
    {"worker": "requirements", "focus": "LLM stack"},
    {"worker": "company", "focus": "startup stage"},
    {"worker": "cv_fit", "focus": "agents experience"},
]}
REQUIREMENTS = {"role_title": "AI Engineer", "seniority": "mid", "must_have": ["Python", "LangGraph"],
                "nice_to_have": ["RAG"], "tech_stack": ["Python"], "location_and_mode": "Madrid, hybrid"}
COMPANY = {"company": "Acme", "product": "agents", "stage_signals": "seed",
           "team_and_culture": ["small team"], "red_flags": []}
CV_FIT = {"matches": [
    {"requirement": "Python", "level": "strong", "evidence": "3 projects"},
    {"requirement": "LangGraph", "level": "partial", "evidence": "one demo"},
], "transferable": ["APIs"], "talking_points": ["multi-agent demo"]}
VERDICT = {"score": 72, "recommendation": "apply", "confidence": "high", "summary": "good fit",
           "strengths": ["Python"], "gaps": ["prod LLM"], "redo": {}}

CANNED = {"planner": PLAN, "requirements": REQUIREMENTS, "company": COMPANY,
          "cv_fit": CV_FIT, "judge": VERDICT}


class FakeLLM:
    """Answers by the ROLE line of the system prompt. `overrides[role]` may be a
    dict (JSON reply), a str (raw reply) or a callable(call_number) -> either."""

    def __init__(self, **overrides):
        self.overrides = overrides
        self.calls: dict[str, int] = {}
        self._lock = threading.Lock()

    def invoke(self, messages):
        role = messages[0].content.split("\n", 1)[0].removeprefix("ROLE: ").strip()
        with self._lock:
            self.calls[role] = self.calls.get(role, 0) + 1
            n = self.calls[role]
        reply = self.overrides.get(role, CANNED[role])
        if callable(reply):
            reply = reply(n)
        return SimpleNamespace(content=reply if isinstance(reply, str) else json.dumps(reply))
