"""Graph wiring: planner -> parallel workers (Send) -> judge -> (redo | report)."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .agents import make_judge, make_planner, make_worker
from .report import make_report
from .state import WORKERS, Settings, State


def _send(state: State, worker: str, *, round_: int, feedback: str | None = None) -> Send:
    focus = next((t.focus for t in state["plan"].tasks if t.worker == worker), "general analysis")
    return Send(worker, {
        "offer": state["offer"], "cv": state["cv"], "failure": state.get("failure"),
        "focus": focus, "feedback": feedback, "round": round_,
    })


def fan_out(state: State) -> list[Send]:
    """Planner -> every planned worker at once (they run in parallel)."""
    return [_send(state, t.worker, round_=1) for t in state["plan"].tasks]


def after_judge(state: State) -> list[Send] | str:
    redo = state["verdict"].redo
    if not redo:
        return "report"
    return [_send(state, w, round_=state["round"], feedback=fb) for w, fb in redo.items()]


def build_graph(llm, settings: Settings | None = None):
    settings = settings or Settings()
    g = StateGraph(State)
    g.add_node("planner", make_planner(llm))
    for worker in WORKERS:
        g.add_node(worker, make_worker(worker, llm, settings))
    g.add_node("judge", make_judge(llm, settings))
    g.add_node("report", make_report())

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, list(WORKERS))
    for worker in WORKERS:
        g.add_edge(worker, "judge")  # judge waits for every worker of the superstep
    g.add_conditional_edges("judge", after_judge, [*WORKERS, "report"])
    g.add_edge("report", END)
    return g.compile()
