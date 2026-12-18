from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from diskcache import Cache

from ai_marketplace_monitor import monitor as monitor_module
from ai_marketplace_monitor.marketplaces.facebook import FacebookItemConfig, FacebookMarketplaceConfig
from ai_marketplace_monitor.monitor import MarketplaceMonitor, search_completion_key, search_next_run


@pytest.fixture
def schedule_cache(tmp_path, monkeypatch):
    c = Cache(str(tmp_path / "schedule-cache"))
    monkeypatch.setattr(monitor_module, "cache", c)
    yield c
    c.close()


def test_next_run_uses_last_completion_and_new_search_is_due(schedule_cache):
    now = datetime.now()
    first = search_next_run("facebook", "regulator", 14400, 14400)
    assert abs((first - now).total_seconds()) < 2
    last = now - timedelta(hours=1)
    schedule_cache.set(search_completion_key("facebook", "regulator"), last.timestamp())
    due = search_next_run("facebook", "regulator", 14400, 14400)
    assert abs((due - (last + timedelta(hours=4))).total_seconds()) < 0.01
    assert due > now
    schedule_cache.set(search_completion_key("facebook", "regulator"), (now - timedelta(hours=5)).timestamp())
    assert search_next_run("facebook", "regulator", 14400, 14400) < now
    assert search_next_run("facebook", "different", 14400, 14400) < datetime.now() + timedelta(seconds=2)


def test_completion_is_only_saved_after_full_search(schedule_cache):
    monitor = MarketplaceMonitor.__new__(MarketplaceMonitor)
    monitor.logger = None
    monitor.config = MagicMock()
    monitor.config.user = {"me": MagicMock()}
    market_config = FacebookMarketplaceConfig(name="facebook", search_city=["houston"])
    item = FacebookItemConfig(name="regulator", search_phrases=["scuba"], marketplace="facebook")
    marketplace = MagicMock()
    marketplace.keyboard_monitor = None
    key = search_completion_key("facebook", "regulator")
    with patch("ai_marketplace_monitor.monitor.counter"), patch("ai_marketplace_monitor.monitor.time.sleep"), patch("ai_marketplace_monitor.monitor.control") as control:
        control.is_paused.return_value = False
        marketplace.search.return_value = iter([])
        monitor.search_item(market_config, marketplace, item)
        assert isinstance(schedule_cache.get(key), float)
        schedule_cache.delete(key)
        def interrupted():
            if False: yield None
            raise KeyboardInterrupt
        marketplace.search.return_value = interrupted()
        with pytest.raises(KeyboardInterrupt):
            monitor.search_item(market_config, marketplace, item)
        assert schedule_cache.get(key) is None
        control.is_paused.return_value = True
        marketplace.search.return_value = iter([])
        monitor.search_item(market_config, marketplace, item)
        assert schedule_cache.get(key) is None
