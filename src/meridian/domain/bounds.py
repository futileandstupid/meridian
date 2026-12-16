"""Z3-proved profile capability posture, vertical read-only, feed limit, and backoff kernels."""

from typing import Annotated, Final

import icontract
from jezz.guards import NonNegativeInt, jezz_callable
from pydantic import Field

type CapabilityRankInt = Annotated[int, Field(ge=0, le=2)]
type BoundedFeedItemLimit = Annotated[int, Field(ge=1, le=200)]
type BoundedHttpTimeoutSec = Annotated[int, Field(ge=1, le=30)]
type BoundedBackoffDelayMs = Annotated[int, Field(ge=100, le=60_000)]

MIN_FEED_ITEM_LIMIT: Final[int] = 1
MAX_FEED_ITEM_LIMIT: Final[int] = 200
MIN_HTTP_TIMEOUT_SEC: Final[int] = 1
MAX_HTTP_TIMEOUT_SEC: Final[int] = 30
MIN_BACKOFF_DELAY_MS: Final[int] = 100
MAX_BACKOFF_DELAY_MS: Final[int] = 60_000


@jezz_callable
@icontract.require(lambda profile_ceiling_rank: 0 <= profile_ceiling_rank <= 2)
@icontract.require(lambda callable_rank: 0 <= callable_rank <= 2)
@icontract.ensure(
    lambda profile_ceiling_rank, callable_rank, explicitly_allowlisted, result: (
        result == (explicitly_allowlisted and (callable_rank <= profile_ceiling_rank))
    )
)
def admits_profile_capability_rank(
    profile_ceiling_rank: CapabilityRankInt,
    callable_rank: CapabilityRankInt,
    explicitly_allowlisted: bool,
) -> bool:
    """Return True iff capability is allowlisted by the profile and within its posture ceiling."""
    if not explicitly_allowlisted:
        return False
    return callable_rank <= profile_ceiling_rank


@jezz_callable
@icontract.require(lambda callable_rank: 0 <= callable_rank <= 2)
@icontract.ensure(lambda callable_rank, result: result == (callable_rank == 0))
def admits_vertical_readonly_rank(callable_rank: CapabilityRankInt) -> bool:
    """Return True iff a vertical feed/media capability is strictly READ_ONLY (rank == 0)."""
    return callable_rank == 0


@jezz_callable
@icontract.require(lambda requested_limit: requested_limit >= 0)
@icontract.ensure(lambda result: 1 <= result <= 200)
def clamp_feed_item_limit(requested_limit: NonNegativeInt) -> BoundedFeedItemLimit:
    """Clamp per-poll RSS/Atom/JSONFeed/PocketCasts item count into ``[1, 200]``."""
    if requested_limit < 1:
        return 1
    if requested_limit > 200:
        return 200
    return requested_limit


@jezz_callable
@icontract.require(lambda timeout_sec: timeout_sec >= 0)
@icontract.ensure(lambda result: 1 <= result <= 30)
def clamp_http_timeout_sec(timeout_sec: NonNegativeInt) -> BoundedHttpTimeoutSec:
    """Clamp outbound vertical feed and PocketCasts HTTP timeout seconds into ``[1, 30]``."""
    if timeout_sec < 1:
        return 1
    if timeout_sec > 30:
        return 30
    return timeout_sec


@jezz_callable
@icontract.require(lambda delay_ms: delay_ms >= 0)
@icontract.ensure(lambda result: 100 <= result <= 60_000)
def clamp_backoff_delay_ms(delay_ms: NonNegativeInt) -> BoundedBackoffDelayMs:
    """Clamp unofficial/vertical API retry backoff milliseconds into ``[100, 60000]``."""
    if delay_ms < 100:
        return 100
    if delay_ms > 60_000:
        return 60_000
    return delay_ms
