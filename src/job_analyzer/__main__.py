"""CLI: python -m job_analyzer --offer examples/offer_ai_engineer.md [--fail company:crash]"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")  # before importing the agents, which read REPORT_LANGUAGE

from .graph import build_graph  # noqa: E402
from .resilience import parse_failure  # noqa: E402
from .state import FAILURE_MODES, WORKERS, Settings  # noqa: E402


def scrub_pii(text: str) -> str:
    """Never send contact details to a third-party model."""
    text = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "[email]", text)
    text = re.sub(r"(\+\d{1,3}[\s.-]?)?\b\d{3}[\s.-]?\d{3}[\s.-]?\d{3}\b", "[phone]", text)
    return re.sub(r"https?://\S+|(?:www\.|linkedin\.com/|github\.com/)\S+", "[link]", text)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="job_analyzer", description=__doc__)
    parser.add_argument("--offer", type=Path, help="job offer text/markdown file")
    parser.add_argument("--cv", type=Path, default=ROOT / "examples" / "sample_cv.md")
    parser.add_argument("--fail", metavar="WORKER:MODE",
                        help=f"inject a failure. workers: {', '.join(WORKERS)}; modes: {', '.join(FAILURE_MODES)}")
    parser.add_argument("--timeout", type=float, default=120.0, help="seconds per worker attempt")
    parser.add_argument("--diagram", action="store_true", help="print the graph as Mermaid and exit")
    args = parser.parse_args()

    if args.diagram:
        print(build_graph(llm=None).get_graph().draw_mermaid())
        return 0
    if not args.offer:
        parser.error("--offer is required")

    from .llm import get_llm

    settings = Settings(timeout_s=args.timeout)
    graph = build_graph(get_llm(), settings)
    initial = {
        "offer": args.offer.read_text("utf-8"),
        "cv": scrub_pii(args.cv.read_text("utf-8")),
        "failure": parse_failure(args.fail),
        "events": [],
    }

    final = None
    for mode, chunk in graph.stream(initial, stream_mode=["updates", "values"]):
        if mode == "updates":
            for update in chunk.values():
                for event in (update or {}).get("events", []):
                    print(f"  {event}", flush=True)
        else:
            final = chunk

    runs = ROOT / "runs"
    runs.mkdir(exist_ok=True)
    path = runs / f"{datetime.now():%Y%m%d-%H%M%S}-{args.offer.stem}.md"
    path.write_text(final["report"], "utf-8")
    v = final["verdict"]
    print(f"\n{v.score}/100 · {v.recommendation} · confidence {v.confidence}\n{v.summary}\n\nReport: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
