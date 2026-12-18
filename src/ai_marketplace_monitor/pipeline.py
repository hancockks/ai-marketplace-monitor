"""Persistent, bounded work batches for the listing pipeline.

Facebook remains owned by the monitor thread. This module stores the handoff to
the AI worker independently of email and human review, so it survives restarts.
"""
from __future__ import annotations

import time
import uuid
import threading
from dataclasses import asdict
from typing import Any, Callable
from concurrent.futures import ThreadPoolExecutor

from diskcache import Cache

from .listing import Listing
from .logging_redaction import redact_log_text

WORK_TAG = "pipeline-work"
RUN_TAG = "pipeline-run"
READY = "ready_ai"
PROCESSING = "processing_ai"
COMPLETE = "complete"
FAILED = "failed"
MAX_ATTEMPTS = 3
RETRY_DELAY = 60
NOTIFICATION_REQUEST = ("pipeline-notification", "requested")
WAIT_LOG_TIME = ("pipeline-notification", "last-wait-log")


def work_key(marketplace: str, listing_id: str, item: str) -> tuple[str, str, str, str]:
    return (WORK_TAG, marketplace, listing_id, item)


def begin_run(c: Cache, marketplace: str, item: str) -> str:
    run_id = uuid.uuid4().hex
    c.set((RUN_TAG, run_id), {"marketplace": marketplace, "item": item, "discovery_complete": False, "email_signaled": False, "created": time.time()}, tag=RUN_TAG)
    return run_id


def finish_discovery(c: Cache, run_id: str) -> None:
    with c.transact():
        key = (RUN_TAG, run_id)
        run = c.get(key)
        if run is None:
            raise KeyError("Search run not found")
        run["discovery_complete"] = True
        c.set(key, run, tag=RUN_TAG)
        request_notification(c)


def request_notification(c: Cache) -> None:
    """A generation protects new requests made while email is being sent."""
    with c.transact():
        c.set(NOTIFICATION_REQUEST, int(c.get(NOTIFICATION_REQUEST, 0)) + 1)


def clear_notification(c: Cache, generation: int) -> None:
    with c.transact():
        if c.get(NOTIFICATION_REQUEST, 0) == generation:
            c.delete(NOTIFICATION_REQUEST)


def notification_waiting(c: Cache, logger: Any, now: float | None = None) -> bool:
    """Log at most once per five minutes, including across restarts."""
    if not any(w.get("state") in (READY, PROCESSING) for _, w in list_work(c)):
        return False
    now = time.time() if now is None else now
    with c.transact():
        last = c.get(WAIT_LOG_TIME)
        if logger and (last is None or now - last >= 300):
            logger.info("Waiting for all items to process before notifying")
            c.set(WAIT_LOG_TIME, now)
    return True


def enqueue(c: Cache, listing: Listing, item: str, run_id: str | None, *, force: bool = False, screened: bool = False, marketplace_name: str | None = None) -> bool:
    """Add work idempotently. Do not reset work currently being processed."""
    key = work_key(listing.marketplace, listing.id, item)
    with c.transact():
        current = c.get(key)
        if isinstance(current, dict) and current.get("state") == PROCESSING:
            return False
        if isinstance(current, dict) and current.get("state") == FAILED and not force:
            return False
        if isinstance(current, dict) and current.get("state") == READY and not force:
            return False
        if isinstance(current, dict) and current.get("state") == COMPLETE and current.get("email_pending") and not force:
            try:
                if Listing(**current["listing"]).hash == listing.hash:
                    return False
            except (TypeError, KeyError):
                pass
        c.set(key, {"marketplace": listing.marketplace, "id": listing.id, "item": item,
                    "listing": asdict(listing), "state": READY, "run_id": run_id,
                    "marketplace_config": marketplace_name or listing.marketplace,
                    "email_pending": False, "attempts": 0, "force_ai": force, "screened": screened, "error": "", "updated": time.time()}, tag=WORK_TAG)
        return True


def recover_interrupted(c: Cache) -> int:
    """An application restart returns unfinished claims to the ready queue."""
    changed = 0
    with c.transact():
        for key in list(c.iterkeys()):
            if not isinstance(key, tuple) or len(key) != 4 or key[0] != WORK_TAG:
                continue
            work = c.get(key)
            if isinstance(work, dict) and work.get("state") == PROCESSING:
                work.update(state=READY, updated=time.time())
                c.set(key, work, tag=WORK_TAG)
                changed += 1
    return changed


def claim_batch(c: Cache, size: int) -> list[tuple[tuple, dict[str, Any]]]:
    if size < 1:
        raise ValueError("Batch size must be positive")
    claimed = []
    with c.transact():
        for key in list(c.iterkeys()):
            if not isinstance(key, tuple) or len(key) != 4 or key[0] != WORK_TAG:
                continue
            work = c.get(key)
            if not isinstance(work, dict) or work.get("state") != READY or work.get("retry_after", 0) > time.time():
                continue
            work.update(state=PROCESSING, updated=time.time())
            work["attempts"] = int(work.get("attempts", 0)) + 1
            c.set(key, work, tag=WORK_TAG)
            claimed.append((key, work))
            if len(claimed) == size:
                break
    return claimed


def finish_work(c: Cache, key: tuple, *, matched: bool, rating: int, comment: str) -> None:
    with c.transact():
        work = c.get(key)
        if not isinstance(work, dict) or work.get("state") != PROCESSING:
            raise ValueError("Work is no longer claimed")
        work.update(state=COMPLETE, decision="matched" if matched else "rejected", rating=rating,
                    comment=comment, email_pending=matched, error="", updated=time.time())
        c.set(key, work, tag=WORK_TAG)


def finish_excluded(c: Cache, key: tuple, reason: str) -> None:
    with c.transact():
        work = c.get(key)
        if not isinstance(work, dict) or work.get("state") != PROCESSING:
            raise ValueError("Work is no longer claimed")
        work.update(state=COMPLETE, decision="excluded", email_pending=False, error="", reason=reason, updated=time.time())
        c.set(key, work, tag=WORK_TAG)


def cancel_work(c: Cache, key: tuple) -> None:
    """Stop queued work without changing the user's review decision."""
    with c.transact():
        work = c.get(key)
        if isinstance(work, dict):
            work.update(state="cancelled", email_pending=False, updated=time.time())
            c.set(key, work, tag=WORK_TAG)


def fail_work(c: Cache, key: tuple, message: str) -> None:
    with c.transact():
        work = c.get(key)
        if isinstance(work, dict) and work.get("state") == PROCESSING:
            terminal = int(work.get("attempts", 0)) >= MAX_ATTEMPTS
            work.update(state=FAILED if terminal else READY, error=message[:500], updated=time.time(),
                        retry_after=0 if terminal else time.time() + RETRY_DELAY)
            c.set(key, work, tag=WORK_TAG)


def run_batch(c: Cache, size: int, worker: Callable[[tuple, dict[str, Any]], None]) -> int:
    """Claim one batch, run its children in parallel, then wait for every child."""
    batch = claim_batch(c, size)
    if not batch:
        return 0
    def run_one(entry: tuple[tuple, dict[str, Any]]) -> None:
        key, work = entry
        try:
            worker(key, work)
        except Exception as exc:
            fail_work(c, key, redact_log_text(str(exc)))
    with ThreadPoolExecutor(max_workers=size, thread_name_prefix="aimm-pipeline") as pool:
        list(pool.map(run_one, batch))
    return len(batch)


def list_work(c: Cache, *, marketplace: str | None = None, item: str | None = None) -> list[tuple[tuple, dict[str, Any]]]:
    result = []
    for key in list(c.iterkeys()):
        if not isinstance(key, tuple) or len(key) != 4 or key[0] != WORK_TAG:
            continue
        value = c.get(key)
        if not isinstance(value, dict):
            continue
        if marketplace is not None and value.get("marketplace_config", value.get("marketplace")) != marketplace:
            continue
        if item is not None and value.get("item") != item:
            continue
        result.append((key, value))
    return result


def retry_failures(c: Cache) -> int:
    count = 0
    with c.transact():
        for key, work in list_work(c):
            if work.get("state") == FAILED and int(work.get("attempts", 0)) < MAX_ATTEMPTS:
                work.update(state=READY, error="", updated=time.time())
                c.set(key, work, tag=WORK_TAG)
                count += 1
    return count


def mark_emailed(c: Cache, key: tuple) -> None:
    with c.transact():
        work = c.get(key)
        if isinstance(work, dict):
            work["email_pending"] = False
            work["email_sent"] = True
            work["updated"] = time.time()
            c.set(key, work, tag=WORK_TAG)


class BatchCoordinator:
    """One coordinator thread runs at most one bounded child batch at a time."""

    def __init__(self, c: Cache, worker: Callable[[tuple, dict[str, Any]], None], *, size: int = 3) -> None:
        if size < 1:
            raise ValueError("Batch size must be positive")
        self.cache = c
        self.worker = worker
        self.size = size
        self._wake = threading.Event()
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        recover_interrupted(self.cache)
        retry_failures(self.cache)
        self._stopping.clear()
        self._thread = threading.Thread(target=self._loop, name="aimm-ai-coordinator", daemon=True)
        self._thread.start()

    def wake(self) -> None:
        self._wake.set()

    def _loop(self) -> None:
        while not self._stopping.is_set():
            count = run_batch(self.cache, self.size, self.worker)
            if not count:
                self._wake.wait(1)
                self._wake.clear()

    def wait_for_item(self, marketplace: str, item: str, *, paused: Callable[[], bool] | None = None) -> bool:
        """Wait for ready/claimed work; failures remain saved and do not block forever."""
        while not self._stopping.is_set():
            if paused and paused():
                return False
            if not any(w.get("state") in (READY, PROCESSING) for _, w in list_work(self.cache, marketplace=marketplace, item=item)):
                return True
            self._wake.wait(0.2)
            self._wake.clear()
        return False

    def stop(self) -> None:
        self._stopping.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join()


def completed_runs(c: Cache) -> list[tuple[str, dict[str, Any]]]:
    result = []
    for key in list(c.iterkeys()):
        if not isinstance(key, tuple) or len(key) != 2 or key[0] != RUN_TAG:
            continue
        run = c.get(key)
        if isinstance(run, dict) and run.get("discovery_complete") and not run.get("email_signaled"):
            result.append((key[1], run))
    return result


def mark_run_signaled(c: Cache, run_id: str) -> None:
    with c.transact():
        key = (RUN_TAG, run_id)
        run = c.get(key)
        if isinstance(run, dict):
            run["email_signaled"] = True
            c.set(key, run, tag=RUN_TAG)
