"""Shared graph state and the structured outputs every agent must produce."""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field

WORKERS: tuple[str, ...] = ("requirements", "company", "cv_fit")
WorkerName = Literal["requirements", "company", "cv_fit"]
FAILURE_MODES: tuple[str, ...] = ("crash", "flaky", "timeout", "garbage")


@dataclass(frozen=True)
class Settings:
    max_attempts: int = 3      # attempts per worker before giving up
    timeout_s: float = 120.0   # wall-clock limit for a single attempt
    backoff_s: float = 2.0     # linear backoff between attempts
    max_rounds: int = 2        # planner round + at most one judge-requested redo


# ---------- planner ----------

class Task(BaseModel):
    worker: WorkerName
    focus: str = Field(description="What this worker should pay special attention to for this offer")


class Plan(BaseModel):
    rationale: str
    tasks: list[Task]


# ---------- workers ----------

class RequirementsOutput(BaseModel):
    role_title: str
    seniority: Literal["junior", "mid", "senior", "lead", "unclear"]
    must_have: list[str]
    nice_to_have: list[str]
    tech_stack: list[str]
    location_and_mode: str


class CompanyOutput(BaseModel):
    company: str
    product: str
    stage_signals: str
    team_and_culture: list[str]
    red_flags: list[str]


class Match(BaseModel):
    requirement: str
    level: Literal["strong", "partial", "missing"]
    evidence: str


class CvFitOutput(BaseModel):
    matches: list[Match]
    transferable: list[str]
    talking_points: list[str]


WORKER_SCHEMAS: dict[str, type[BaseModel]] = {
    "requirements": RequirementsOutput,
    "company": CompanyOutput,
    "cv_fit": CvFitOutput,
}


class WorkerResult(BaseModel):
    worker: str
    status: Literal["ok", "failed"]
    output: dict | None = None
    error: str | None = None
    attempts: int
    seconds: float
    round: int
    attempt_errors: list[str] = Field(default_factory=list)


# ---------- judge ----------

class Verdict(BaseModel):
    score: int = Field(ge=0, le=100)
    recommendation: Literal["apply", "apply_with_tweaks", "skip", "needs_review"] = Field(
        description="apply, apply_with_tweaks or skip. needs_review is set by the system only; never choose it.",
    )
    confidence: Literal["high", "medium", "low"]
    summary: str
    strengths: list[str]
    gaps: list[str]
    redo: dict[str, str] = Field(
        default_factory=dict,
        description="worker name -> concrete feedback; only for outputs too weak to judge on",
    )


# ---------- graph state ----------

class FailureSpec(TypedDict):
    worker: str
    mode: str


def merge_results(old: dict | None, new: dict | None) -> dict:
    """Parallel workers write to different keys; a redo overwrites its own key."""
    return {**(old or {}), **(new or {})}


class State(TypedDict, total=False):
    offer: str
    cv: str
    failure: FailureSpec | None
    plan: Plan
    round: int
    results: Annotated[dict[str, WorkerResult], merge_results]
    events: Annotated[list[str], operator.add]
    verdict: Verdict
    report: str
