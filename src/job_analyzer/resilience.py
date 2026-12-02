"""Retries, timeouts and fault injection.

A worker never raises into the graph: whatever happens, it returns a
WorkerResult with status "ok" or "failed", so one broken agent degrades the
answer instead of killing the whole run.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Callable

from .state import WorkerResult


class InjectedFailure(RuntimeError):
    """Raised on purpose by --fail to demonstrate failure handling."""


def run_resilient(
    worker: str,
    attempt_fn: Callable[[int], dict],
    *,
    max_attempts: int,
    timeout_s: float,
    backoff_s: float,
    round_: int,
) -> WorkerResult:
    start = time.monotonic()
    errors: list[str] = []
    for attempt in range(1, max_attempts + 1):
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"{worker}-try{attempt}")
        future = pool.submit(attempt_fn, attempt)
        try:
            output = future.result(timeout=timeout_s)
            return WorkerResult(
                worker=worker, status="ok", output=output, attempts=attempt,
                seconds=round(time.monotonic() - start, 1), round=round_,
                attempt_errors=errors,
            )
        except FutureTimeout:
            errors.append(f"attempt {attempt}: timeout after {timeout_s:g}s")
        except Exception as exc:  # noqa: BLE001 - every failure is recorded, none escapes
            detail = " ".join(str(exc).split())[:160]  # one line, short
            errors.append(f"attempt {attempt}: {type(exc).__name__}: {detail}")
        finally:
            # Don't wait for a hung attempt; it is abandoned, not awaited.
            pool.shutdown(wait=False, cancel_futures=True)
        if attempt < max_attempts:
            time.sleep(backoff_s * attempt)

    return WorkerResult(
        worker=worker, status="failed", error=errors[-1], attempts=max_attempts,
        seconds=round(time.monotonic() - start, 1), round=round_, attempt_errors=errors,
    )


def parse_failure(spec: str | None) -> dict | None:
    """'company:crash' -> {'worker': 'company', 'mode': 'crash'}."""
    from .state import FAILURE_MODES, WORKERS

    if not spec:
        return None
    worker, _, mode = spec.partition(":")
    if worker not in WORKERS or mode not in FAILURE_MODES:
        raise ValueError(
            f"--fail must be <worker>:<mode> with worker in {WORKERS} and mode in {FAILURE_MODES}"
        )
    return {"worker": worker, "mode": mode}
