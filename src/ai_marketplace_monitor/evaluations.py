"""A record of every listing aimm evaluated, and what it decided.

Each decision (excluded before the AI, rejected by the AI rating, or notified) is written to the
cache under ``(evaluations, marketplace, listing_id, item_name)``. A later decision about the same
listing and item overwrites the earlier one, so the history holds one row per listing and item.
Records expire after ``[monitor] evaluation_history_days`` (30 days by default).
Each record also keeps the listing's status (last seen in search results, price changes, sold or
pending), which later searches and the digest's status check update without changing the decision.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import MISSING, asdict, dataclass, fields
from typing import Any, Dict, Iterable, Iterator, List

from diskcache import Cache  # type: ignore

from .listing import Listing
from .utils import CacheType, cache, is_cache_broken

logger = logging.getLogger(__name__)

EXCLUDED = "excluded"  # dropped before the AI: keywords, area or seller
REJECTED = "rejected"  # AI rating below the item's threshold
MATCHED = "matched"  # AI accepted; notification not yet confirmed
NOTIFIED = "notified"  # a notification was sent
USER_REJECTED = "user_rejected"
USER_DEFERRED = "user_deferred"
PRICE_CHANGE = "price_change"
PRICE_DROPPED = "price_dropped"  # legacy filter alias
NO_DECISION = "no_decision"
DISCOVERED = "discovered"
READY_AI = "ready_ai"
AI_ERROR = "ai_error"
GOOD_MATCHES = "good_matches"  # filter alias: notified and matched
STAGES = (EXCLUDED, REJECTED, MATCHED, NOTIFIED, USER_REJECTED, USER_DEFERRED, PRICE_CHANGE, PRICE_DROPPED, NO_DECISION, DISCOVERED, READY_AI, AI_ERROR, GOOD_MATCHES)
REVIEW_REASONS = {"wrong_model", "poor_condition", "overpriced", "other"}
REVIEW_LABELS = {"wrong_model": "Wrong model / false match", "poor_condition": "Poor condition", "overpriced": "Overpriced", "other": "Other"}
review_lock = threading.RLock()

# what a listing's page said when aimm last checked it (see refresh in monitor.py)
AVAILABLE = "available"
PENDING = "pending"
SOLD = "sold"
UNKNOWN = "unknown"

DEFAULT_HISTORY_DAYS = 30
_history_days: float = DEFAULT_HISTORY_DAYS


def set_history_days(days: float | None) -> None:
    """Keep new records this many days (``None`` restores the default)."""
    global _history_days
    _history_days = DEFAULT_HISTORY_DAYS if days is None else days


@dataclass
class EvaluationRecord:
    time: float  # epoch seconds of the decision
    item: str  # item name
    marketplace: str
    id: str  # listing id
    url: str
    title: str
    price: str
    location: str
    seller: str
    condition: str
    stage: str  # "excluded" | "rejected" | "matched" | "notified"
    rating: int | None  # AI score 1-5, None if not rated
    ai_comment: str  # "" if not rated
    reason: str  # short human-readable reason ("" for notified)
    review_reason: str = ""
    review_note: str = ""
    user_note: str = ""
    user_rank: int | None = None
    user_flagged: bool = False
    review_price: str = ""
    ai_stage: str = ""
    notification_sent: bool = False
    # the listing's status, updated without changing the decision above
    last_seen: float = 0.0  # last time the listing was in search results
    previous_price: str = ""  # the price before the latest change, "" if none
    price_changed: float = 0.0  # when the price last changed
    state: str = UNKNOWN  # AVAILABLE, PENDING, SOLD or UNKNOWN
    state_changed: float = 0.0  # when the state last changed
    checked: float = 0.0  # last time the listing page was opened for its status

    @classmethod
    def from_listing(
        cls: type["EvaluationRecord"],
        listing: Listing,
        *,
        item: str,
        stage: str,
        rating: int | None = None,
        ai_comment: str = "",
        reason: str = "",
    ) -> "EvaluationRecord":
        return cls(
            time=time.time(),
            item=item,
            marketplace=listing.marketplace,
            id=listing.id,
            url=listing.post_url.split("?")[0],
            title=listing.title,
            price=listing.price,
            location=listing.location,
            seller=listing.seller,
            condition=listing.condition,
            stage=stage,
            rating=rating,
            ai_comment=ai_comment,
            reason=reason,
        )

    @classmethod
    def from_dict(cls: type["EvaluationRecord"], value: Dict[str, Any]) -> "EvaluationRecord":
        """Build a record from a cached dict, tolerating missing or extra keys."""
        names = {f.name: f for f in fields(cls)}
        values: Dict[str, Any] = dict.fromkeys(names, "")
        for name, f in names.items():
            if f.default is not MISSING:
                values[name] = f.default
        values.update({k: v for k, v in value.items() if k in names})
        values["time"] = float(values["time"] or 0)
        for name in ("last_seen", "price_changed", "state_changed", "checked"):
            values[name] = float(values[name] or 0)
        rating = values["rating"]
        values["rating"] = int(rating) if isinstance(rating, (int, float)) else None
        # Legacy rows encoded notification as a decision. Present them as a
        # match with an independent notification flag, without rewriting data.
        if values["stage"] == NOTIFIED:
            values["stage"] = MATCHED
            values["notification_sent"] = True
        # Older rule exclusions stored the whole keyword list in the reason.
        reason = values.get("reason", "")
        if isinstance(reason, str) and reason.startswith("missing required title keywords:"):
            values["reason"] = "No required keyword found in the title"
        elif isinstance(reason, str) and reason.startswith("missing required keywords:"):
            values["reason"] = "No required keyword found in the listing"
        return cls(**values)

    def to_dict(self: "EvaluationRecord") -> Dict[str, Any]:
        return asdict(self)


def _first_price(price: str) -> str:
    """``"$80 | $100"`` (a reduced price, as search results show it) as ``"$80"``."""
    return price.split("|", 1)[0].strip()


def apply_price(record: EvaluationRecord, price: str, now: float) -> None:
    """Record a listing's current price, remembering the previous one when it changed."""
    if not price:
        return
    current = _first_price(price)
    before = _first_price(record.price)
    if before and current != before:
        record.previous_price = before
        record.price_changed = now
    elif "|" in price and not record.previous_price:
        # the card shows the old price too: a drop aimm did not see happen, so no change time
        record.previous_price = price.split("|", 1)[1].strip()
    record.price = price


def _key(marketplace: str, listing_id: str, item: str) -> tuple:
    return (CacheType.EVALUATIONS.value, marketplace, listing_id, item)


def _save(c: Cache, record: EvaluationRecord) -> None:
    c.set(
        _key(record.marketplace, record.id, record.item),
        record.to_dict(),
        expire=_history_days * 24 * 60 * 60,
        tag=CacheType.EVALUATIONS.value,
    )


def _load(c: Cache, marketplace: str, listing_id: str, item: str) -> EvaluationRecord | None:
    value = c.get(_key(marketplace, listing_id, item))
    return EvaluationRecord.from_dict(value) if isinstance(value, dict) else None


def _review_key(marketplace: str, listing_id: str, item: str) -> tuple:
    return ("user-review", marketplace, listing_id, item)


def get_user_review(marketplace: str, listing_id: str, item: str, *, local_cache: Cache | None = None) -> Dict[str, Any] | None:
    c = cache if local_cache is None else local_cache
    value = c.get(_review_key(marketplace, listing_id, item))
    return value if isinstance(value, dict) else None


def set_user_review(record: EvaluationRecord, reason: str, note: str = "", *, decision: str = "rejected", local_cache: Cache | None = None) -> None:
    if decision not in {"rejected", "deferred"}:
        raise ValueError("Invalid user decision")
    if reason not in REVIEW_REASONS:
        raise ValueError("Invalid review reason")
    c = cache if local_cache is None else local_cache
    with review_lock:
        c.set(_review_key(record.marketplace, record.id, record.item), {
            "reason": reason, "note": note[:500], "price": record.price,
            "decision": decision, "price_changed": False,
        }, tag="user-review")


def clear_user_review(marketplace: str, listing_id: str, item: str, *, local_cache: Cache | None = None) -> None:
    c = cache if local_cache is None else local_cache
    with review_lock:
        c.delete(_review_key(marketplace, listing_id, item))


def _usd_amount(price: str) -> float | None:
    first = price.split("|", 1)[0].strip()
    match = re.fullmatch(r"\$?\s*(\d[\d,]*(?:\.\d{1,2})?)\s*(?:USD)?", first, re.IGNORECASE)
    return float(match.group(1).replace(",", "")) if match else None


def observe_review_price(marketplace: str, listing_id: str, item: str, price: str, *, local_cache: Cache | None = None) -> None:
    c = cache if local_cache is None else local_cache
    with review_lock:
        review = get_user_review(marketplace, listing_id, item, local_cache=c)
        if not review or review.get("decision", "rejected") != "deferred" or review.get("price_changed"):
            return
        old, current = _usd_amount(str(review.get("price", ""))), _usd_amount(price)
        if old is not None and current is not None and current != old:
            review["price_changed"] = True
            c.set(_review_key(marketplace, listing_id, item), review, tag="user-review")


def set_user_note(marketplace: str, listing_id: str, item: str, note: str, *, local_cache: Cache | None = None) -> None:
    c = cache if local_cache is None else local_cache
    key = ("user-note", marketplace, listing_id, item)
    with review_lock:
        if note:
            c.set(key, note, tag="user-note")
        else:
            c.delete(key)


def set_user_flag(marketplace: str, listing_id: str, item: str, flagged: bool, *, local_cache: Cache | None = None) -> None:
    c = cache if local_cache is None else local_cache
    key = ("user-flag", marketplace, listing_id, item)
    with review_lock:
        if flagged:
            c.set(key, True, tag="user-flag")
        else:
            c.delete(key)


def display_user_review(record: EvaluationRecord, *, local_cache: Cache | None = None) -> EvaluationRecord:
    c = cache if local_cache is None else local_cache
    note = c.get(("user-note", record.marketplace, record.id, record.item))
    record.user_note = note if isinstance(note, str) else ""
    record.user_flagged = bool(c.get(("user-flag", record.marketplace, record.id, record.item), default=False))
    review = get_user_review(record.marketplace, record.id, record.item, local_cache=c)
    if review:
        record.ai_stage = record.stage
        if review.get("decision", "rejected") == "deferred":
            record.stage = PRICE_CHANGE if review.get("price_changed") else USER_DEFERRED
        else:
            record.stage = USER_REJECTED
        record.review_reason = str(review.get("reason", ""))
        record.review_note = str(review.get("note", ""))
        record.review_price = str(review.get("price", ""))
    return record


def update_evaluation(
    marketplace: str,
    listing_id: str,
    item: str,
    *,
    now: float | None = None,
    local_cache: Cache | None = None,
    **changes: Any,
) -> EvaluationRecord | None:
    """Change the status fields of a saved record, keeping its decision; None if there is none.

    ``price`` goes through :func:`apply_price`, and a new ``state`` sets ``state_changed``.
    Best effort, like :func:`record_evaluation`.
    """
    c = cache if local_cache is None else local_cache
    now = time.time() if now is None else now
    if is_cache_broken(c):
        return None
    try:
        record = _load(c, marketplace, listing_id, item)
        if record is None:
            return None
        if "price" in changes:
            apply_price(record, changes.pop("price"), now)
        state = changes.pop("state", None)
        if state is not None and state != record.state:
            record.state = state
            record.state_changed = now
        for name, value in changes.items():
            setattr(record, name, value)
        _save(c, record)
        return record
    except KeyboardInterrupt:
        raise
    except Exception:
        logger.debug("Failed to update the evaluation of %s", listing_id, exc_info=True)
        return None


def record_seen(
    marketplace: str,
    listing_id: str,
    item: str,
    price: str,
    *,
    now: float | None = None,
    local_cache: Cache | None = None,
) -> None:
    """A listing aimm decided on before is in the search results again, at this price."""
    now = time.time() if now is None else now
    update_evaluation(
        marketplace, listing_id, item, price=price, last_seen=now, now=now, local_cache=local_cache
    )
    observe_review_price(marketplace, listing_id, item, price, local_cache=local_cache)


def find_evaluation(
    marketplace: str, listing_id: str, item: str, *, local_cache: Cache | None = None
) -> EvaluationRecord | None:
    """Aimm's decision about a listing for an item, or None if it has none (or it expired)."""
    c = cache if local_cache is None else local_cache
    if is_cache_broken(c):
        return None
    try:
        return _load(c, marketplace, listing_id, item)
    except Exception:
        return None


def record_evaluation(record: EvaluationRecord, *, local_cache: Cache | None = None) -> None:
    """Save a decision, replacing any earlier one for the same listing and item.

    Recording is best effort: a cache that cannot be written never stops a search.
    """
    c = cache if local_cache is None else local_cache
    if is_cache_broken(c):
        return
    try:
        old = _load(c, record.marketplace, record.id, record.item)
        if old is not None:
            record.notification_sent = record.notification_sent or old.notification_sent
            for name in ("previous_price", "price_changed", "state", "state_changed", "checked"):
                setattr(record, name, getattr(old, name))
            new_price, record.price = record.price, old.price
            apply_price(record, new_price, record.time)
        else:
            # a first sighting: learn the previous price of a reduced listing, no change seen
            new_price, record.price = record.price, ""
            apply_price(record, new_price, record.time)
        record.last_seen = max(record.last_seen, record.time)
        _save(c, record)
    except KeyboardInterrupt:
        raise
    except Exception:
        logger.debug("Failed to record the evaluation of %s", record.id, exc_info=True)


def history_cutoff() -> float:
    """Epoch seconds before which records are out of the history.

    Records carry the expiry that was in effect when they were saved, so a lower
    ``evaluation_history_days`` only takes effect through this cutoff.
    """
    return time.time() - _history_days * 24 * 60 * 60


def iter_evaluations(
    *,
    since: float | None = None,
    item: str | None = None,
    stage: str | None = None,
    prune: bool = True,
    strict: bool = False,
    local_cache: Cache | None = None,
) -> Iterator[EvaluationRecord]:
    """Yield the saved records, in no particular order, optionally filtered.

    ``since`` is in epoch seconds. Records older than the history (see
    :func:`history_cutoff`) are removed instead, unless ``prune`` is False: a reader
    that does not know ``evaluation_history_days`` (``aimm configure``) then yields
    every record that has not expired and deletes nothing. Yields nothing when the
    cache cannot be read, or raises the error if ``strict`` is True.
    """
    c = cache if local_cache is None else local_cache
    if is_cache_broken(c):
        return
    try:
        keys = list(c.iterkeys())
    except KeyboardInterrupt:
        raise
    except Exception:
        if strict:
            raise
        logger.debug("Failed to read the evaluation history", exc_info=True)
        return
    cutoff = history_cutoff()
    for key in keys:
        if not isinstance(key, tuple) or len(key) < 4:
            continue
        if key[0] != CacheType.EVALUATIONS.value:
            continue
        try:
            value = c.get(key)  # None once the record has expired
            if not isinstance(value, dict):
                continue
            record = EvaluationRecord.from_dict(value)
            if prune and record.time < cutoff:
                c.delete(key)
                continue
        except KeyboardInterrupt:
            raise
        except Exception:
            logger.debug("Skipping malformed evaluation record %r", key, exc_info=True)
            continue
        if item is not None and record.item != item:
            continue
        if stage is not None and record.stage != stage and not (stage == NOTIFIED and record.notification_sent):
            continue
        if since is not None and record.time < since:
            continue
        yield record


def cached_undecided(records: Iterable[EvaluationRecord], item: str, *, local_cache: Cache | None = None) -> List[EvaluationRecord]:
    """Expose cached listing details that have no saved evaluation for any item.

    The cache does not record the original item reliably. The caller supplies the
    current review item, and these synthetic rows are not persisted on read.
    """
    c = cache if local_cache is None else local_cache
    if is_cache_broken(c):
        return []
    decided = {(r.marketplace, r.id) for r in records}
    found: Dict[tuple[str, str], EvaluationRecord] = {}
    for key in c.iterkeys():
        if not isinstance(key, tuple) or len(key) != 2 or key[0] != CacheType.LISTING_DETAILS.value:
            continue
        try:
            value = c.get(key)
            if not isinstance(value, dict):
                continue
            listing = Listing(**value)
            identity = (listing.marketplace, listing.id)
            if not listing.id or identity in decided or identity in found:
                continue
            record = EvaluationRecord.from_listing(
                listing, item=item, stage=NO_DECISION,
                reason="Cached listing; no saved evaluation. Original search unknown.",
            )
            record.time = 0.0  # The listing cache does not store its discovery time.
            found[identity] = record
        except (TypeError, ValueError, KeyError):
            continue
    return list(found.values())


def migrate_cached_discoveries(item: str, *, local_cache: Cache | None = None) -> int:
    """Persist legacy cached listings once, without replacing existing decisions."""
    c = cache if local_cache is None else local_cache
    marker = ("migration", "cached-discoveries-v1", item)
    with review_lock, c.transact():
        if c.get(marker):
            return 0
        records = list(iter_evaluations(prune=False, local_cache=c))
        count = 0
        for record in records:
            if record.stage == NO_DECISION and record.item == item:
                record.stage = DISCOVERED
                record.reason = "Migrated cached listing; original discovery time unknown."
                if not record.time:
                    record.time = time.time()
                _save(c, record)
                count += 1
        for record in cached_undecided(records, item, local_cache=c):
            record.stage = DISCOVERED
            record.time = time.time()  # migration time, not the original discovery time
            record.reason = "Migrated cached listing; original discovery time unknown."
            _save(c, record)
            count += 1
        c.set(marker, True, tag="migration")
        return count


USER_ORDER_KEY = ("user-ranking",)


def listing_identity(record: EvaluationRecord) -> tuple[str, str, str]:
    return (record.marketplace, record.id, record.item)


def user_ordered_records(records: Iterable[EvaluationRecord], *, local_cache: Cache | None = None) -> List[EvaluationRecord]:
    """Restore the user's order, appending new listings newest-first."""
    c = cache if local_cache is None else local_cache
    if is_cache_broken(c):
        return list(records)
    saved = c.get(USER_ORDER_KEY, default=[])
    if not isinstance(saved, list):
        saved = []
    order = {tuple(key): i for i, key in enumerate(saved) if isinstance(key, (tuple, list)) and len(key) == 3}
    result = sorted(records, key=lambda r: (order.get(listing_identity(r), len(order)), -r.time))
    for i, record in enumerate(result, 1):
        record.user_rank = i
    return result


def move_user_rank(source: tuple[str, str, str], target: tuple[str, str, str], position: str, *, local_cache: Cache | None = None, additional_records: Iterable[EvaluationRecord] = ()) -> None:
    if position not in {"before", "after"}:
        raise ValueError("position must be before or after")
    c = cache if local_cache is None else local_cache
    with review_lock:
        combined = {listing_identity(r): r for r in iter_evaluations(local_cache=c)}
        for record in additional_records:
            combined.setdefault(listing_identity(record), record)
        records = user_ordered_records(combined.values(), local_cache=c)
        keys = [listing_identity(r) for r in records]
        if source not in keys or target not in keys:
            raise KeyError("Listing not found")
        if source == target:
            return
        keys.remove(source)
        index = keys.index(target) + (1 if position == "after" else 0)
        keys.insert(index, source)
        c.set(USER_ORDER_KEY, keys, tag="user-ranking")


def move_user_rank_by(source: tuple[str, str, str], move: str, *, local_cache: Cache | None = None) -> None:
    """Move by a number of overall rank positions, or to either end."""
    if move not in {"top", "bottom", "-10", "-5", "-1", "+1", "+5", "+10"}:
        raise ValueError("Invalid rank movement")
    c = cache if local_cache is None else local_cache
    with review_lock, c.transact():
        keys = [listing_identity(r) for r in user_ordered_records(iter_evaluations(local_cache=c), local_cache=c)]
        if source not in keys:
            raise KeyError("Listing not found")
        old = keys.index(source)
        new = 0 if move == "top" else len(keys) - 1 if move == "bottom" else max(0, min(len(keys) - 1, old + int(move)))
        if new != old:
            keys.insert(new, keys.pop(old))
            c.set(USER_ORDER_KEY, keys, tag="user-ranking")


SORT_KEYS = ("time", "rating", "rank", "flagged")


def filter_evaluations(
    records: Iterable[EvaluationRecord],
    *,
    since: float | None = None,
    item: str | None = None,
    stage: str | None = None,
    min_rating: int | None = None,
    text: str | None = None,
    flagged: bool | None = None,
    notified: bool | None = None,
    sort: str = "time",
    descending: bool = True,
) -> List[EvaluationRecord]:
    """The matching records, sorted by time, rating, rank or flagged status.

    ``text`` matches title, seller, location, price, reasons, notes and AI comment, ignoring case.
    Sorting by rating puts unrated listings last either way, and orders equal ratings
    newest first.
    """
    if sort not in SORT_KEYS:
        raise ValueError(f"sort must be one of {', '.join(SORT_KEYS)}")
    needle = (text or "").strip().lower()
    matched = [
        r
        for r in records
        if (since is None or r.time >= since)
        and (item is None or r.item == item)
        and (stage is None or r.stage == stage or (stage == NOTIFIED and r.notification_sent) or (stage == PRICE_DROPPED and r.stage == PRICE_CHANGE) or (stage == GOOD_MATCHES and r.stage in (MATCHED, NOTIFIED)))
        and (min_rating is None or (r.rating is not None and r.rating >= min_rating))
        and (flagged is None or r.user_flagged == flagged)
        and (notified is None or r.notification_sent == notified)
        and (not needle or needle in _searchable(r))
    ]
    matched.sort(key=lambda r: r.time, reverse=sort in ("rating", "flagged") or descending)
    if sort == "flagged":
        matched.sort(key=lambda r: r.user_flagged, reverse=descending)
    if sort == "rank":
        matched.sort(key=lambda r: r.user_rank if r.user_rank is not None else float("inf"), reverse=descending)
    if sort == "rating":
        # stable sorts: rated before unrated, then by rating, keeping newest first among equals
        matched.sort(key=lambda r: r.rating or 0, reverse=descending)
        matched.sort(key=lambda r: r.rating is None)
    return matched


def _searchable(record: EvaluationRecord) -> str:
    return " ".join(
        str(x)
        for x in (
            record.title,
            record.seller,
            record.location,
            record.reason,
            record.ai_comment,
            record.review_note,
            record.user_note,
            record.price,
        )
    ).lower()
