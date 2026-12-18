from threading import Barrier, Lock

import pytest
from diskcache import Cache

from ai_marketplace_monitor.listing import Listing
from ai_marketplace_monitor import pipeline


@pytest.fixture
def store(tmp_path):
    c = Cache(str(tmp_path / "cache"))
    yield c
    c.close()


def listing(i):
    return Listing(marketplace="facebook", name="regulator", id=str(i), title=f"test {i}", image="", price="$50", post_url=f"https://www.facebook.com/marketplace/item/{i}/", location="", seller="", condition="", description="")


def test_restart_restores_claims_and_email_state_is_independent(store):
    run = pipeline.begin_run(store, "facebook", "regulator")
    assert pipeline.enqueue(store, listing(1), "regulator", run)
    assert not pipeline.enqueue(store, listing(1), "regulator", run)
    [(key, work)] = pipeline.claim_batch(store, 2)
    assert work["state"] == pipeline.PROCESSING
    assert not pipeline.enqueue(store, listing(1), "regulator", run, force=True)
    assert pipeline.recover_interrupted(store) == 1
    [(key, work)] = pipeline.claim_batch(store, 2)
    pipeline.finish_work(store, key, matched=True, rating=4, comment="good")
    result = store.get(key)
    assert result["state"] == pipeline.COMPLETE and result["decision"] == "matched"
    assert result["email_pending"] is True
    pipeline.finish_discovery(store, run)
    assert store.get((pipeline.RUN_TAG, run))["discovery_complete"] is True


def test_batch_is_bounded_and_waits_for_all_children(store):
    for i in range(4):
        pipeline.enqueue(store, listing(i), "regulator", None)
    gate = Barrier(2)
    lock = Lock()
    completed = []
    def work(key, value):
        gate.wait(timeout=3)
        with lock: completed.append(key)
        pipeline.finish_work(store, key, matched=False, rating=2, comment="no")
    assert pipeline.run_batch(store, 2, work) == 2
    assert len(completed) == 2
    assert len(pipeline.claim_batch(store, 4)) == 2


def test_worker_error_is_saved_for_retry_or_inspection(store):
    pipeline.enqueue(store, listing(1), "regulator", None)
    def fail(key, work): raise ValueError("test failure")
    assert pipeline.run_batch(store, 1, fail) == 1
    data = store.get(pipeline.work_key("facebook", "1", "regulator"))
    assert data["state"] == pipeline.READY and data["error"] == "test failure"
    assert data["email_pending"] is False
    for _ in range(2):
        data["retry_after"] = 0
        store.set(pipeline.work_key("facebook", "1", "regulator"), data, tag=pipeline.WORK_TAG)
        pipeline.run_batch(store, 1, fail)
        data = store.get(pipeline.work_key("facebook", "1", "regulator"))
    assert data["state"] == pipeline.FAILED and data["attempts"] == 3
    assert not pipeline.enqueue(store, listing(1), "regulator", None)
    assert pipeline.enqueue(store, listing(1), "regulator", None, force=True)
    assert store.get(pipeline.work_key("facebook", "1", "regulator"))["attempts"] == 0


def test_waiting_log_is_rate_limited_across_checks(store):
    from unittest.mock import MagicMock
    logger = MagicMock()
    pipeline.enqueue(store, listing(1), "regulator", None)
    assert pipeline.notification_waiting(store, logger, now=1000)
    assert pipeline.notification_waiting(store, logger, now=1299)
    assert logger.info.call_count == 1
    assert pipeline.notification_waiting(store, logger, now=1300)
    assert logger.info.call_count == 2


def test_coordinator_runs_batches_and_stops_cleanly(store):
    for i in range(5):
        pipeline.enqueue(store, listing(i), "regulator", None)
    def worker(key, work):
        pipeline.finish_work(store, key, matched=False, rating=2, comment="no")
    coordinator = pipeline.BatchCoordinator(store, worker, size=2)
    coordinator.start()
    try:
        assert coordinator.wait_for_item("facebook", "regulator")
        assert all(w["state"] == pipeline.COMPLETE for _, w in pipeline.list_work(store))
    finally:
        coordinator.stop()


def test_search_handoff_parallel_ai_and_email_after_discovery(store, monkeypatch):
    from types import SimpleNamespace
    from threading import get_ident
    from unittest.mock import MagicMock
    from ai_marketplace_monitor import monitor as monitor_module
    from ai_marketplace_monitor.ai import AIResponse
    from ai_marketplace_monitor.evaluations import MATCHED, REJECTED, find_evaluation
    from ai_marketplace_monitor.marketplaces.facebook import FacebookItemConfig, FacebookMarketplaceConfig
    from ai_marketplace_monitor.notification import NotificationStatus

    monkeypatch.setattr(monitor_module, "cache", store)
    from ai_marketplace_monitor import evaluations
    monkeypatch.setattr(evaluations, "cache", store)
    monkeypatch.setattr(monitor_module, "counter", MagicMock())
    monkeypatch.setattr(monitor_module.time, "sleep", lambda _: None)
    monkeypatch.setattr(monitor_module.control, "is_paused", lambda: False)
    market_config = FacebookMarketplaceConfig(name="facebook", search_city=["houston"])
    item = FacebookItemConfig(name="regulator", marketplace="facebook", search_phrases=["scuba"], rating=[4])
    monitor = monitor_module.MarketplaceMonitor.__new__(monitor_module.MarketplaceMonitor)
    monitor.logger = None
    monitor.config = SimpleNamespace(user={"me": object()}, marketplace={"facebook": market_config}, item_targets={"regulator": {"facebook": item}})
    worker_threads = []
    discovery_complete = []
    search_threads = []
    sent = []
    notified = set()
    def search(_):
        search_threads.append(get_ident())
        yield listing(1)
        search_threads.append(get_ident())
        yield listing(2)
        discovery_complete.append(True)
    marketplace = SimpleNamespace(search=search, keyboard_monitor=None)
    def evaluate(record, item_config, marketplace_config):
        worker_threads.append(get_ident())
        return AIResponse(5 if record.id == "1" else 2, "test")
    monitor.evaluate_by_ai = evaluate
    class FakeUser:
        def __init__(self, config, logger=None): pass
        def notification_status(self, record):
            return NotificationStatus.NOTIFIED if record.id in notified else NotificationStatus.NOT_NOTIFIED
        def notify(self, listings, ratings, config):
            assert discovery_complete
            sent.extend(r.id for r in listings)
            notified.update(r.id for r in listings)
    monkeypatch.setattr(monitor_module, "User", FakeUser)
    monitor.search_item(market_config, marketplace, item)
    assert len(set(search_threads)) == 1
    assert worker_threads and all(t != search_threads[0] for t in worker_threads)
    assert sent == ["1"]
    assert find_evaluation("facebook", "1", "regulator", local_cache=store).stage == MATCHED
    assert find_evaluation("facebook", "2", "regulator", local_cache=store).stage == REJECTED
    work = store.get(pipeline.work_key("facebook", "1", "regulator"))
    assert work["email_sent"] and not work["email_pending"]


def test_completed_search_retries_pending_email_after_restart(store, monkeypatch):
    from types import SimpleNamespace
    from ai_marketplace_monitor import monitor as mon
    from ai_marketplace_monitor.marketplaces.facebook import FacebookItemConfig, FacebookMarketplaceConfig
    from ai_marketplace_monitor.notification import NotificationStatus
    monkeypatch.setattr(mon, "cache", store)
    monkeypatch.setattr(mon.control, "is_paused", lambda: False)
    market = FacebookMarketplaceConfig(name="facebook", search_city=["houston"])
    item = FacebookItemConfig(name="regulator", marketplace="facebook", search_phrases=["scuba"])
    config = SimpleNamespace(user={"me": object()}, marketplace={"facebook": market}, item_targets={"regulator": {"facebook": item}})
    run = pipeline.begin_run(store, "facebook", "regulator")
    pipeline.enqueue(store, listing(8), "regulator", run)
    [(key, _)] = pipeline.claim_batch(store, 1)
    pipeline.finish_work(store, key, matched=True, rating=5, comment="match")
    pipeline.finish_discovery(store, run)
    sent = set()
    deliver = {"ok": False}
    class FakeUser:
        def __init__(self, config, logger=None): pass
        def notification_status(self, record):
            return NotificationStatus.NOTIFIED if record.id in sent else NotificationStatus.NOT_NOTIFIED
        def notify(self, listings, ratings, item_config):
            if deliver["ok"]: sent.update(r.id for r in listings)
    monkeypatch.setattr(mon, "User", FakeUser)
    monitor = mon.MarketplaceMonitor.__new__(mon.MarketplaceMonitor)
    monitor.logger = None
    monitor.config = config
    # Unrelated recovered work also blocks the queue-wide notification.
    pipeline.enqueue(store, listing(9), "regulator", None)
    monitor._resume_completed_pipeline_runs()
    assert not sent and store.get(key)["email_pending"]
    pipeline.cancel_work(store, pipeline.work_key("facebook", "9", "regulator"))
    monitor._resume_completed_pipeline_runs()
    assert store.get(key)["email_pending"]
    assert pipeline.completed_runs(store)
    deliver["ok"] = True
    monitor._resume_completed_pipeline_runs()
    assert not store.get(key)["email_pending"] and sent == {"8"}
    assert pipeline.completed_runs(store) == []


def test_notifier_restart_waits_for_recovered_queue_then_sends(store, monkeypatch):
    from threading import Event
    from types import SimpleNamespace
    from ai_marketplace_monitor import monitor as mon
    from ai_marketplace_monitor.marketplaces.facebook import FacebookItemConfig, FacebookMarketplaceConfig
    from ai_marketplace_monitor.notification import NotificationStatus

    monkeypatch.setattr(mon, "cache", store)
    monkeypatch.setattr(mon, "NOTIFIER_POLL_SECONDS", 0.01)
    market = FacebookMarketplaceConfig(name="facebook", search_city=["houston"])
    item = FacebookItemConfig(name="regulator", marketplace="facebook", search_phrases=["scuba"])
    run = pipeline.begin_run(store, "facebook", "regulator")
    pipeline.enqueue(store, listing(10), "regulator", run)
    pipeline.finish_discovery(store, run)
    [(key, _)] = pipeline.claim_batch(store, 1)  # interrupted during processing
    waiting, sent = Event(), Event()
    class Logger:
        def info(self, message): waiting.set()
        def warning(self, *args, **kwargs): pass
    class FakeUser:
        def __init__(self, config, logger=None): pass
        def notification_status(self, record):
            return NotificationStatus.NOTIFIED if sent.is_set() else NotificationStatus.NOT_NOTIFIED
        def notify(self, listings, ratings, item_config): sent.set()
    monkeypatch.setattr(mon, "User", FakeUser)
    monitor = mon.MarketplaceMonitor.__new__(mon.MarketplaceMonitor)
    monitor.logger = Logger()
    monitor.config = SimpleNamespace(user={"me": object()}, marketplace={"facebook": market},
                                     item_targets={"regulator": {"facebook": item}})
    monitor._start_notifier()
    try:
        assert waiting.wait(2)
        assert not sent.is_set()
        assert pipeline.recover_interrupted(store) == 1
        [(claimed, _)] = pipeline.claim_batch(store, 1)
        assert claimed == key
        pipeline.finish_work(store, key, matched=True, rating=5, comment="match")
        assert sent.wait(2)
        monitor._notifier_stop.set()
        monitor._notifier_thread.join()
        assert not store.get(key)["email_pending"]
        assert not store.get(pipeline.NOTIFICATION_REQUEST, 0)
    finally:
        monitor._notifier_stop.set()
        monitor._notifier_thread.join()
