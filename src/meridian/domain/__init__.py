"""Public Z3-proved profile-posture, vertical read-only, feed, timeout, and backoff kernels."""

from meridian.domain.bounds import (
    MAX_BACKOFF_DELAY_MS,
    MAX_FEED_ITEM_LIMIT,
    MAX_HTTP_TIMEOUT_SEC,
    MIN_BACKOFF_DELAY_MS,
    MIN_FEED_ITEM_LIMIT,
    MIN_HTTP_TIMEOUT_SEC,
    BoundedBackoffDelayMs,
    BoundedFeedItemLimit,
    BoundedHttpTimeoutSec,
    CapabilityRankInt,
    admits_profile_capability_rank,
    admits_vertical_readonly_rank,
    clamp_backoff_delay_ms,
    clamp_feed_item_limit,
    clamp_http_timeout_sec,
)

__all__ = (
    "MAX_BACKOFF_DELAY_MS",
    "MAX_FEED_ITEM_LIMIT",
    "MAX_HTTP_TIMEOUT_SEC",
    "MIN_BACKOFF_DELAY_MS",
    "MIN_FEED_ITEM_LIMIT",
    "MIN_HTTP_TIMEOUT_SEC",
    "BoundedBackoffDelayMs",
    "BoundedFeedItemLimit",
    "BoundedHttpTimeoutSec",
    "CapabilityRankInt",
    "admits_profile_capability_rank",
    "admits_vertical_readonly_rank",
    "clamp_backoff_delay_ms",
    "clamp_feed_item_limit",
    "clamp_http_timeout_sec",
)
