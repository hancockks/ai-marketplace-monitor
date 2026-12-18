"""Evaluate cached undecided listings without contacting sellers or sending email."""

from typing import Any

from ..ai import AIResponse
from ..evaluations import (EXCLUDED, MATCHED, NO_DECISION, REJECTED, EvaluationRecord,
                           _usd_amount, find_evaluation, get_user_review, record_evaluation, review_lock)
from ..listing import Listing
from ..marketplaces import marketplace_class
from ..marketplaces.base import DEFAULT_RATING, resolve_option
from ..monitor import evaluate_with_agents, make_ai_agents


def evaluate_cached(config: Any, c: Any, marketplace_name: str, listing_id: str, item_name: str) -> dict[str, Any]:
    """Apply current local filters and AI, saving one decision without notifying."""
    targets = config.item_targets.get(item_name, {})
    market_config = config.marketplace.get(marketplace_name)
    if market_config is None or marketplace_name not in targets:
        raise ValueError("The item is not configured for this marketplace.")
    item = targets[marketplace_name]
    cls = marketplace_class(market_config)
    url = cls.listing_url(listing_id)
    listing = Listing.from_cache(url, local_cache=c)
    if listing is None or listing.id != listing_id:
        raise ValueError("The listing details are not in the cache.")
    with review_lock:
        prior = find_evaluation(listing.marketplace, listing.id, item_name, local_cache=c)
        if prior is not None and prior.stage != NO_DECISION:
            return {"status": "skipped", "reason": "A decision already exists."}
        if get_user_review(listing.marketplace, listing.id, item_name, local_cache=c):
            return {"status": "skipped", "reason": "Already reviewed by you."}
    market = cls(marketplace_name, None, None, None)
    market.configure(market_config)
    reason = market.exclusion_reason(listing, item)
    max_price = resolve_option("max_price", item, market_config)
    maximum = _usd_amount(str(max_price)) if max_price is not None else None
    price = _usd_amount(listing.price)
    if reason is None and maximum is not None and price is not None and price > maximum:
        reason = f"cached price {listing.price} exceeds maximum {max_price}"
    if reason is not None:
        record = EvaluationRecord.from_listing(listing, item=item_name, stage=EXCLUDED, reason=reason)
    else:
        agents = make_ai_agents(config)
        answer = evaluate_with_agents(agents, listing, item, market_config)
        if answer.comment == AIResponse.NOT_EVALUATED:
            raise RuntimeError("The AI did not return a rating; no decision was saved.")
        values = resolve_option("rating", item, market_config)
        threshold = values[-1] if values else DEFAULT_RATING
        stage = MATCHED if answer.score >= threshold else REJECTED
        record = EvaluationRecord.from_listing(listing, item=item_name, stage=stage, rating=answer.score, ai_comment=answer.comment,
            reason="" if stage == MATCHED else f"rating {answer.score} < {threshold}: {answer.comment}")
    with review_lock:
        prior = find_evaluation(listing.marketplace, listing.id, item_name, local_cache=c)
        if (prior is not None and prior.stage != NO_DECISION) or get_user_review(listing.marketplace, listing.id, item_name, local_cache=c):
            return {"status": "skipped", "reason": "A decision was made while evaluating."}
        record_evaluation(record, local_cache=c)
    return {"status": record.stage, "rating": record.rating}
