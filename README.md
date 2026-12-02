# Multi-agent job offer analyzer

A LangGraph pipeline where **one agent plans, three agents work in parallel and one agent
judges** the result, built to keep producing a useful (and honest) answer **when an agent fails**.

Give it a job offer and a CV; it returns a fit score, a recommendation, a requirement-by-requirement
match table and interview talking points.

```mermaid
graph TD
    START([start]) --> planner
    planner -. Send .-> requirements
    planner -. Send .-> company
    planner -. Send .-> cv_fit
    requirements --> judge
    company --> judge
    cv_fit --> judge
    judge -. redo with feedback .-> requirements
    judge -. redo with feedback .-> company
    judge -. redo with feedback .-> cv_fit
    judge --> report --> END([end])
```

| Agent | Job |
|---|---|
| **planner** | Reads the offer, picks which workers to run and gives each a specific focus. |
| **requirements** | Must-haves vs nice-to-haves, seniority, stack, location. |
| **company** | What the offer reveals about product, stage, culture and red flags. |
| **cv_fit** | Each key requirement rated strong / partial / missing, with evidence from the CV. |
| **judge** | Scores the fit, recommends, and can send a weak report back once with feedback. |

The workers are dispatched with LangGraph's `Send` API, so they run **concurrently** in the same
superstep and the judge runs once, after all of them.

## What happens when an agent fails

This is the part most demos skip. Every failure path is implemented and covered by tests:

| Failure | Handling |
|---|---|
| Worker raises (HTTP 5xx, bug…) | Retried up to 3 times with backoff, each attempt logged. |
| Worker hangs | Each attempt has a wall-clock timeout; the hung attempt is abandoned. |
| Worker returns invalid / truncated JSON | Rejected by the Pydantic schema and retried, never passed on. |
| Worker fails every attempt | It returns `status="failed"` instead of raising; the graph **continues without it**. |
| A worker is missing | The judge is told explicitly, and **code (not the LLM) caps the confidence**: `medium` if any worker failed, `low` + `needs_review` if `cv_fit` failed. |
| Planner returns garbage | Falls back to a static plan with every worker. Planner can't drop `cv_fit`. |
| Judge returns garbage | Falls back to a heuristic score computed from the `cv_fit` matches, confidence `low`. |
| Judge keeps asking for redos | Bounded by `max_rounds`; the redo is targeted (only the weak worker re-runs). |

The final report has a **Degraded run** section listing which agents failed and why, plus a
per-agent table (status, attempts, time, round) and the full trace.

### Demo: break it on purpose

```bash
python -m job_analyzer --offer examples/offer_ai_engineer.md --fail company:crash
```

```
  company: retry -> attempt 1: InjectedFailure: injected crash
  company: retry -> attempt 2: InjectedFailure: injected crash
  company: retry -> attempt 3: InjectedFailure: injected crash
  company: FAILED after 3 attempts -> continuing without it
  requirements: ok in 10.4s (1 attempt(s))
  cv_fit: ok in 31.7s (1 attempt(s))
  judge: score 82/100, apply, confidence medium
```

Modes: `crash` (always fails), `flaky` (fails once, then recovers), `timeout` (hangs),
`garbage` (returns non-JSON). Workers: `requirements`, `company`, `cv_fit`.

### A real failure it caught

On a long real offer, `cv_fit` produced so many matches that the model hit its token limit and
returned JSON cut in half. The pipeline did exactly what it was designed to do: the schema rejected
it, it retried three times, gave up on that worker, finished the run with `confidence: low` and
flagged it in the report instead of inventing a score. The fix was to bound the output (top 10
requirements, short evidence) and raise the token budget.

## Run it

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; use bin/activate on Linux/macOS
pip install -e ".[dev]"
cp .env.example .env                                  # add your NVIDIA_API_KEY (free at build.nvidia.com)
python -m job_analyzer --offer examples/offer_ai_engineer.md --cv examples/sample_cv.md
pytest                                                # offline: a fake LLM drives the real graph
```

Reports are written to `runs/`. `python -m job_analyzer --diagram` prints the compiled graph as Mermaid.

**Providers.** NVIDIA NIM (OpenAI-compatible) by default; set `LLM_PROVIDER=anthropic` or `ollama`
to switch without touching the graph. Free-text output language is set with `REPORT_LANGUAGE`.

**Privacy.** E-mails, phone numbers and links are scrubbed from the CV before it reaches any model.

## Layout

```
src/job_analyzer/
  state.py       graph state + Pydantic schemas for every agent's output
  agents.py      prompts and node factories (planner, workers, judge) + guardrails
  resilience.py  retries, timeouts, fault injection
  graph.py       wiring: Send fan-out, judge loop
  report.py      Markdown report
  llm.py         provider factory, strict JSON parsing
tests/           offline tests covering every failure path (fake LLM, real graph)
```

## Next

This is phase 1 of a three-part portfolio: next comes a **RAG** system (embeddings, retrieval
evaluation, re-ranking) that plugs into this graph as another worker, then a **browser agent**.
