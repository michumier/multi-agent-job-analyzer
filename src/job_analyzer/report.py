"""Turns the final state into a Markdown report, failures included."""

from __future__ import annotations

from .state import CompanyOutput, CvFitOutput, RequirementsOutput, State

_ICON = {"strong": "✅", "partial": "🟡", "missing": "❌"}


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {i}" for i in items) or "- (none)"


def render(state: State) -> str:
    v = state["verdict"]
    results = state.get("results", {})
    planned = [t.worker for t in state["plan"].tasks]
    out = [
        "# Job offer analysis",
        f"**Score:** {v.score}/100 · **Recommendation:** {v.recommendation} · **Confidence:** {v.confidence}",
        f"\n{v.summary}",
        "\n## Strengths\n" + _bullets(v.strengths),
        "\n## Gaps\n" + _bullets(v.gaps),
    ]

    failed = [w for w in planned if not results.get(w) or results[w].status == "failed"]
    if failed:
        out.append("\n## ⚠️ Degraded run")
        out.append("These agents failed after all retries; the verdict was produced without them "
                   "and its confidence was capped:")
        out += [f"- **{w}**: {results[w].error if w in results else 'no result'}" for w in failed]

    req = results.get("requirements")
    if req and req.status == "ok":
        r = RequirementsOutput.model_validate(req.output)
        out.append(f"\n## Role\n**{r.role_title}** · {r.seniority} · {r.location_and_mode}")
        out.append("\n**Must have**\n" + _bullets(r.must_have))
        out.append("\n**Nice to have**\n" + _bullets(r.nice_to_have))

    fit = results.get("cv_fit")
    if fit and fit.status == "ok":
        f = CvFitOutput.model_validate(fit.output)
        out.append("\n## CV fit\n| | Requirement | Evidence |\n|---|---|---|")
        out += [f"| {_ICON[m.level]} | {m.requirement} | {m.evidence} |" for m in f.matches]
        out.append("\n**Interview talking points**\n" + _bullets(f.talking_points))

    comp = results.get("company")
    if comp and comp.status == "ok":
        c = CompanyOutput.model_validate(comp.output)
        out.append(f"\n## Company: {c.company}\n{c.product}\n\n*Stage:* {c.stage_signals}")
        out.append("\n**Red flags**\n" + _bullets(c.red_flags))

    out.append("\n## Agents\n| Agent | Status | Attempts | Time (s) | Round |\n|---|---|---|---|---|")
    for w in planned:
        r = results.get(w)
        if r:
            out.append(f"| {w} | {r.status} | {r.attempts} | {r.seconds} | {r.round} |")

    out.append("\n## Trace\n```\n" + "\n".join(state.get("events", [])) + "\n```")
    return "\n".join(out) + "\n"


def make_report():
    def report(state: State) -> dict:
        return {"report": render(state)}

    return report
