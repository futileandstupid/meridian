"""PocketCasts READ_ONLY ConnectorPort with vault URI auth & Alloy quarantine (INV-005, 013)."""

import asyncio
import re
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Annotated, ClassVar, Final

import httpx
from alloy.domain import (
    AlloyFieldMeta,
    CoreRecord,
    DatasetContract,
    MalformedQuarantine,
    QaSentinelQuarantine,
    UtcIsoTimestampStr,
    ValidatedCoreEnvelope,
    compile_dataset_contract,
    encode_jcs_arbitrary,
    frame_raw_wire,
    ingest_wire_with_model,
)
from augur.domain import (
    BoundConnectorCapability,
    BoundedIngestBatchLimit,
    ConnectorCapabilitySpec,
    HttpUrlStr,
    MutationPosture,
)
from bedrock.domain import (
    CasConflictError,
    CredentialVaultUriRef,
    OperationalStatePort,
    compute_sha256_hex,
)
from conduit.domain import sanitize_captured_url
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    BudgetExceededError,
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    NonNegativeInt,
    PositiveInt,
    ShortText,
    jezz_callable,
)
from jezz.secrets import (
    GuardedSecretProvider,
    SecretProviderPort,
    build_default_secret_registry,
)
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from meridian.connectors.feeds import (
    FeedJsonValue,
    GuardedAsyncHttpClient,
    GuardedStateStore,
    validate_public_feed_url,
)
from meridian.domain.bounds import (
    MAX_BACKOFF_DELAY_MS,
    MIN_BACKOFF_DELAY_MS,
    BoundedBackoffDelayMs,
    BoundedFeedItemLimit,
    BoundedHttpTimeoutSec,
    admits_vertical_readonly_rank,
    clamp_backoff_delay_ms,
    clamp_feed_item_limit,
    clamp_http_timeout_sec,
)

type PocketCastsJsonMap = dict[str, FeedJsonValue]
type AsyncSleepMsFn = Callable[[int], Awaitable[None]]
type GuardedSleepFn = Annotated[AsyncSleepMsFn, InstanceGuard(Callable)]
type BoundedPocketCastsBytes = Annotated[int, Field(ge=1_024, le=524_288)]

_JSON_VALUE_ADAPTER: Final[TypeAdapter[FeedJsonValue]] = TypeAdapter(FeedJsonValue)
_POCKETCASTS_WATERMARK_NAMESPACE: Final[str] = "meridian_pocketcasts_episode_watermarks"
_SECRET_AUDIT_REASON: Final[str] = "meridian PocketCasts READ_ONLY bearer credential resolution"
_DEFAULT_INGEST_TIMESTAMP: Final[str] = "2026-12-16T00:00:00.000Z"
_MAX_POCKETCASTS_RESPONSE_BYTES: Final[int] = 524_288
_MAX_QUARANTINED_BATCH_ITEMS: Final[int] = 500
_STREAM_CHUNK_BYTES: Final[int] = 16_384
_MAX_HTTP_ATTEMPTS: Final[int] = 3
_CAS_MAX_ATTEMPTS: Final[int] = 4
_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 503})
_RFC9110_DELTA_SECONDS_RE: Final[re.Pattern[str]] = re.compile(r"^[0-9]+$", flags=re.ASCII)


class PocketCastsEpisodeFilter(StrEnum):
    """Read-only episode listing endpoints supported by ``PocketCastsVerticalConnector``."""

    IN_PROGRESS = "in_progress"
    STARRED = "starred"
    HISTORY = "history"


class PocketCastsListenStatus(StrEnum):
    """Normalized listening state for ``PocketCastsEpisodeRecord``."""

    UNPLAYED = "unplayed"
    IN_PROGRESS = "in_progress"
    STARRED = "starred"
    PLAYED = "played"


_EPISODE_FILTER_ENDPOINTS: Final[Mapping[PocketCastsEpisodeFilter, str]] = MappingProxyType(
    {
        PocketCastsEpisodeFilter.IN_PROGRESS: "/user/episode/in_progress",
        PocketCastsEpisodeFilter.STARRED: "/user/episode/starred",
        PocketCastsEpisodeFilter.HISTORY: "/user/episode/history",
    }
)

_NUMERIC_PLAYING_STATUS: Final[Mapping[int, str]] = MappingProxyType(
    {
        0: PocketCastsListenStatus.UNPLAYED.value,
        1: PocketCastsListenStatus.UNPLAYED.value,
        2: PocketCastsListenStatus.IN_PROGRESS.value,
        3: PocketCastsListenStatus.PLAYED.value,
    }
)


class PocketCastsEpisodeRecord(CoreRecord):
    """Canonical Alloy CoreRecord for normalized PocketCasts episode listening snapshots."""

    __event_source__: ClassVar[str] = "pocketcasts_v1"
    __event_discriminator__: ClassVar[str] = "episode_sync"
    __schema_version__: ClassVar[str] = "1-0-0"

    episode_uuid: Annotated[
        IdentifierStr,
        AlloyFieldMeta(correlation_namespace="pocketcasts_episode", check_qa_sentinel=False),
    ]
    podcast_uuid: Annotated[
        IdentifierStr,
        AlloyFieldMeta(correlation_namespace="pocketcasts_podcast", check_qa_sentinel=False),
    ]
    episode_title: Annotated[ShortText, AlloyFieldMeta(check_qa_sentinel=False)]
    listen_status: PocketCastsListenStatus
    episode_url: Annotated[BoundedText, AlloyFieldMeta(check_qa_sentinel=False)] = ""


POCKETCASTS_EPISODE_CONTRACT: Final[DatasetContract] = compile_dataset_contract(
    PocketCastsEpisodeRecord
)


class PocketCastsConnectorConfig(BaseModel):
    """Configuration for ``PocketCastsVerticalConnector`` enforcing vault URI auth (INV-005)."""

    model_config = STRICT_FROZEN_CONFIG

    connector_id: IdentifierStr = "pocketcasts"
    credential_ref: CredentialVaultUriRef
    base_url: HttpUrlStr = "https://api.pocketcasts.com"
    timeout_sec: BoundedHttpTimeoutSec = 15
    item_limit: BoundedFeedItemLimit = 25
    base_backoff_ms: BoundedBackoffDelayMs = 250
    max_response_bytes: BoundedPocketCastsBytes = _MAX_POCKETCASTS_RESPONSE_BYTES
    default_ingest_timestamp: UtcIsoTimestampStr = _DEFAULT_INGEST_TIMESTAMP

    @classmethod
    @jezz_callable
    def from_unclamped(
        cls,
        *,
        credential_ref: CredentialVaultUriRef,
        base_url: HttpUrlStr = "https://api.pocketcasts.com",
        timeout_sec: NonNegativeInt = 15,
        item_limit: NonNegativeInt = 25,
        base_backoff_ms: NonNegativeInt = 250,
    ) -> PocketCastsConnectorConfig:
        """Clamp timeout, item limit, and retry backoff bounds (INV-002, INV-005)."""
        return cls(
            credential_ref=credential_ref,
            base_url=base_url,
            timeout_sec=clamp_http_timeout_sec(timeout_sec),
            item_limit=clamp_feed_item_limit(item_limit),
            base_backoff_ms=clamp_backoff_delay_ms(base_backoff_ms),
        )


class PocketCastsIngestBatchReport(BaseModel):
    """Batch outcome separating validated CoreEvent envelopes from quarantined drifted items."""

    model_config = STRICT_FROZEN_CONFIG

    validated_envelopes: Annotated[
        tuple[ValidatedCoreEnvelope, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=500),
    ] = ()
    quarantined_items: Annotated[
        tuple[MalformedQuarantine, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=500),
    ] = ()
    quarantined_overflow_count: NonNegativeInt = 0


class _PersistedEpisodeWatermark(BaseModel):
    model_config = STRICT_FROZEN_CONFIG

    listen_status: PocketCastsListenStatus
    played_up_to_sec: NonNegativeInt = 0


@dataclass(frozen=True)
class _StagedEpisodeWatermark:
    state_key: IdentifierStr
    watermark: _PersistedEpisodeWatermark
    payload_bytes: bytes
    expected_version: NonNegativeInt


@dataclass(frozen=True)
class _PocketCastsRuntimeCtx:
    config: PocketCastsConnectorConfig
    state_store: OperationalStatePort
    secret_provider: SecretProviderPort
    http_client: httpx.AsyncClient | None
    sleep_ms_fn: AsyncSleepMsFn


async def _default_sleep_ms(delay_ms: int) -> None:
    clamped_ms = clamp_backoff_delay_ms(max(0, delay_ms))
    async with asyncio.timeout((clamped_ms / 1000.0) + 5.0):
        await asyncio.sleep(clamped_ms / 1000.0)


@jezz_callable
def compute_pocketcasts_retry_delay_ms(
    retry_after_header: BoundedText | None,
    *,
    attempt: PositiveInt = 1,
    base_backoff_ms: NonNegativeInt = 250,
) -> BoundedBackoffDelayMs:
    """Compute bounded retry delay in ``[100, 60000]`` ms from strict RFC 9110 delta-seconds."""
    shift = min(attempt - 1, 10)
    fallback_ms = clamp_backoff_delay_ms(base_backoff_ms * (1 << shift))
    if retry_after_header is None:
        return fallback_ms
    stripped = retry_after_header.strip()
    if _RFC9110_DELTA_SECONDS_RE.fullmatch(stripped) is None:
        return fallback_ms
    unpadded = stripped.lstrip("0")
    if not unpadded:
        return MIN_BACKOFF_DELAY_MS
    if len(unpadded) > 2:
        return MAX_BACKOFF_DELAY_MS
    return clamp_backoff_delay_ms(min(MAX_BACKOFF_DELAY_MS, int(unpadded) * 1_000))


def _strict_str_field(mapping: Mapping[str, FeedJsonValue], key: str) -> str | None:
    val = mapping.get(key)
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    return stripped if stripped else None


def _sanitize_optional_episode_url(raw_url: str | None) -> str:
    if raw_url is None:
        return ""
    try:
        return sanitize_captured_url(raw_url)
    except ValueError:
        return ""


def _extract_nonneg_progress_sec(mapping: Mapping[str, FeedJsonValue]) -> int | None:
    raw = mapping.get("playedUpTo", 0)
    if raw is None:
        return 0
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        return None
    return raw


def _extract_listen_status_wire(
    mapping: Mapping[str, FeedJsonValue],
    default_status: PocketCastsListenStatus,
) -> str | None:
    if _extract_nonneg_progress_sec(mapping) is None:
        return "__INVALID_NEGATIVE_PLAYED_UP_TO__"
    raw = mapping.get("playingStatus")
    if raw is None:
        return default_status.value
    if not isinstance(raw, bool) and isinstance(raw, int):
        return _NUMERIC_PLAYING_STATUS.get(raw, f"__UNMAPPED_STATUS_{raw}__")
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped if stripped else None
    return None


def _normalize_published_iso(raw_ts: str | None, fallback_ts: UtcIsoTimestampStr) -> str:
    if raw_ts is None:
        return fallback_ts
    if raw_ts.endswith("Z") and "T" in raw_ts:
        if "." in raw_ts:
            return raw_ts
        return f"{raw_ts[:-1]}.000Z"
    return fallback_ts


def _validate_relative_endpoint_path(endpoint_path: str) -> str:
    if any(ch in endpoint_path for ch in ("?", "#", "\\")):
        msg = (
            f"PocketCasts endpoint_path '{endpoint_path}' cannot contain "
            "query, fragment, or backslash characters (INV-013)."
        )
        raise ValueError(msg)
    if "%2e" in endpoint_path.lower():
        msg = (
            f"PocketCasts endpoint_path '{endpoint_path}' cannot contain "
            "percent-encoded dot-segments (INV-013)."
        )
        raise ValueError(msg)
    raw_segments = endpoint_path.split("/")
    if any(seg in {".", ".."} for seg in raw_segments):
        msg = f"PocketCasts endpoint_path '{endpoint_path}' cannot contain dot-segments (INV-013)."
        raise ValueError(msg)
    cleaned = "/".join(seg for seg in raw_segments if seg)
    if not cleaned:
        msg = "PocketCasts endpoint_path must contain at least one path segment (INV-013)."
        raise ValueError(msg)
    return cleaned


async def _validate_https_endpoint_url(
    ctx: _PocketCastsRuntimeCtx,
    endpoint_path: str,
) -> httpx.URL:
    base = httpx.URL(ctx.config.base_url)
    if base.scheme != "https" or not base.host:
        msg = (
            f"PocketCasts connector requires 'https://' base_url with host; "
            f"got '{ctx.config.base_url}' (INV-005)."
        )
        raise ValueError(msg)
    cleaned_endpoint = _validate_relative_endpoint_path(endpoint_path)
    await validate_public_feed_url(
        str(base),
        require_resolvable_dns=ctx.http_client is None,
    )
    base_prefix = base.path.rstrip("/")
    joined = httpx.URL(f"{str(base).rstrip('/')}/{cleaned_endpoint}")
    if (joined.scheme, joined.host, joined.port) != (base.scheme, base.host, base.port):
        msg = f"PocketCasts endpoint '{joined}' escaped configured origin '{base}'."
        raise ValueError(msg)
    if base_prefix and not joined.path.startswith(f"{base_prefix}/"):
        msg = (
            f"PocketCasts endpoint path '{joined.path}' escaped configured "
            f"base path prefix '{base_prefix}' (INV-013)."
        )
        raise ValueError(msg)
    return joined


async def _read_streamed_pocketcasts_bytes(resp: httpx.Response, max_bytes: int) -> bytes:
    effective_cap = min(_MAX_POCKETCASTS_RESPONSE_BYTES, max(1_024, max_bytes))
    buf = bytearray()
    budget = LoopBudget(max_steps=(effective_cap // _STREAM_CHUNK_BYTES) + 64)
    async for chunk in resp.aiter_bytes(chunk_size=_STREAM_CHUNK_BYTES):
        budget.tick()
        if len(buf) + len(chunk) > effective_cap:
            msg = (
                f"PocketCasts HTTP response exceeded {effective_cap}-byte streaming cap "
                "(INV-005, JBC-FLT-006)."
            )
            raise BudgetExceededError(msg)
        buf.extend(chunk)
    return bytes(buf)


async def _send_single_pocketcasts_get(
    client: httpx.AsyncClient,
    target_url: httpx.URL,
    headers: Mapping[str, str],
    timeout_sec: int,
    max_bytes: int,
) -> tuple[int, str | None, bytes]:
    req = client.build_request("GET", target_url, headers=headers, timeout=float(timeout_sec))
    async with asyncio.timeout(float(timeout_sec)):
        resp = await client.send(req, stream=True, follow_redirects=False)
        try:
            if resp.status_code in _RETRYABLE_STATUS_CODES:
                return resp.status_code, resp.headers.get("retry-after"), b""
            resp.raise_for_status()
            body = await _read_streamed_pocketcasts_bytes(resp, max_bytes)
            return resp.status_code, None, body
        finally:
            await resp.aclose()


async def _get_json_with_retries(
    client: httpx.AsyncClient,
    ctx: _PocketCastsRuntimeCtx,
    target_url: httpx.URL,
    headers: Mapping[str, str],
) -> PocketCastsJsonMap:
    timeout_sec = clamp_http_timeout_sec(ctx.config.timeout_sec)
    budget = LoopBudget(max_steps=_MAX_HTTP_ATTEMPTS)
    attempt = 0
    while attempt < _MAX_HTTP_ATTEMPTS:
        budget.tick()
        attempt += 1
        status, retry_hdr, body = await _send_single_pocketcasts_get(
            client,
            target_url,
            headers,
            timeout_sec,
            ctx.config.max_response_bytes,
        )
        if status not in _RETRYABLE_STATUS_CODES:
            if not body:
                return {}
            try:
                decoded = _JSON_VALUE_ADAPTER.validate_json(body)
            except ValidationError as exc:
                msg = f"Malformed PocketCasts JSON response from '{target_url}'."
                raise ValueError(msg) from exc
            if not isinstance(decoded, dict):
                msg = f"Expected JSON object from PocketCasts endpoint '{target_url}'."
                raise ValueError(msg)
            return decoded
        if attempt >= _MAX_HTTP_ATTEMPTS:
            msg = f"PocketCasts GET '{target_url}' exhausted retries with HTTP {status}."
            raise RuntimeError(msg)
        delay_ms = compute_pocketcasts_retry_delay_ms(
            retry_hdr,
            attempt=attempt,
            base_backoff_ms=ctx.config.base_backoff_ms,
        )
        await ctx.sleep_ms_fn(delay_ms)
    msg = f"PocketCasts GET '{target_url}' exhausted retry budget."
    raise RuntimeError(msg)


async def _dispatch_pocketcasts_get(
    ctx: _PocketCastsRuntimeCtx,
    endpoint_path: str,
) -> PocketCastsJsonMap:
    target_url = await _validate_https_endpoint_url(ctx, endpoint_path)
    resolved_secret = ctx.secret_provider.resolve_uri(
        ctx.config.credential_ref.uri,
        reason=_SECRET_AUDIT_REASON,
    )
    headers = {
        "Authorization": f"Bearer {resolved_secret.get_secret_value()}",
        "Accept": "application/json",
    }
    if ctx.http_client is not None:
        return await _get_json_with_retries(ctx.http_client, ctx, target_url, headers)
    clamped_timeout = clamp_http_timeout_sec(ctx.config.timeout_sec)
    async with httpx.AsyncClient(
        timeout=float(clamped_timeout),
        follow_redirects=False,
    ) as owned_client:
        return await _get_json_with_retries(owned_client, ctx, target_url, headers)


def _ingest_raw_episode_item(
    raw_item: FeedJsonValue,
    default_status: PocketCastsListenStatus,
    ingested_at: UtcIsoTimestampStr,
) -> tuple[ValidatedCoreEnvelope | MalformedQuarantine, int]:
    mapping: Mapping[str, FeedJsonValue] = raw_item if isinstance(raw_item, dict) else {}
    ep_uuid = _strict_str_field(mapping, "uuid")
    pod_uuid = _strict_str_field(mapping, "podcastUuid") or "unknown_podcast"
    ep_title = _strict_str_field(mapping, "title")
    status_wire = _extract_listen_status_wire(mapping, default_status)
    ep_url = _sanitize_optional_episode_url(_strict_str_field(mapping, "url"))
    pub_iso = _normalize_published_iso(_strict_str_field(mapping, "published"), ingested_at)
    progress_sec = _extract_nonneg_progress_sec(mapping) or 0

    wire_bytes = encode_jcs_arbitrary(
        {
            "episode_uuid": ep_uuid,
            "podcast_uuid": pod_uuid,
            "episode_title": ep_title,
            "listen_status": status_wire,
            "episode_url": ep_url,
            "source_event_at": pub_iso,
        }
    )
    frame = frame_raw_wire(
        event_source=PocketCastsEpisodeRecord.__event_source__,
        event_discriminator=PocketCastsEpisodeRecord.__event_discriminator__,
        raw_payload=wire_bytes,
        ingested_at=ingested_at,
    )
    disp = ingest_wire_with_model(
        frame,
        PocketCastsEpisodeRecord,
        ingested_at,
        contract=POCKETCASTS_EPISODE_CONTRACT,
    )
    if isinstance(disp, ValidatedCoreEnvelope):
        return disp, progress_sec
    if isinstance(disp, QaSentinelQuarantine):
        mq = MalformedQuarantine(
            frame=disp.frame,
            schema_version=disp.schema_version,
            quarantined_at=disp.quarantined_at,
            failure_code=disp.diagnostics[0].failure_code,
            error_fingerprint=disp.error_fingerprint,
            diagnostics=disp.diagnostics,
            trace=disp.trace,
        )
        return mq, progress_sec
    return disp, progress_sec


def _record_quarantined_item(
    quarantined: list[MalformedQuarantine],
    item: MalformedQuarantine,
    overflow_count: int,
) -> int:
    if len(quarantined) < _MAX_QUARANTINED_BATCH_ITEMS:
        quarantined.append(item)
        return overflow_count
    return overflow_count + 1


def _episode_state_key(episode_uuid: str) -> IdentifierStr:
    return f"pc_ep_{compute_sha256_hex(episode_uuid.encode('utf-8'))[:24]}"


def _try_parse_episode_watermark(payload_bytes: bytes) -> _PersistedEpisodeWatermark | None:
    try:
        return _PersistedEpisodeWatermark.model_validate_json(payload_bytes.decode("utf-8"))
    except UnicodeDecodeError, ValidationError, ValueError:
        return None


def _stage_episode_watermark_if_changed(
    state_store: OperationalStatePort,
    staged_by_key: dict[IdentifierStr, _StagedEpisodeWatermark],
    episode_uuid: str,
    listen_status: PocketCastsListenStatus,
    played_up_to_sec: int,
) -> bool:
    state_key = _episode_state_key(episode_uuid)
    target_wm = _PersistedEpisodeWatermark(
        listen_status=listen_status,
        played_up_to_sec=max(0, played_up_to_sec),
    )
    prior_staged = staged_by_key.get(state_key)
    if prior_staged is not None:
        if prior_staged.watermark == target_wm:
            return False
        expected_ver = prior_staged.expected_version
    else:
        existing = state_store.get_state(_POCKETCASTS_WATERMARK_NAMESPACE, state_key)
        expected_ver = existing.version if existing is not None else 0
        if (
            existing is not None
            and _try_parse_episode_watermark(existing.payload_bytes) == target_wm
        ):
            return False
    staged_by_key[state_key] = _StagedEpisodeWatermark(
        state_key=state_key,
        watermark=target_wm,
        payload_bytes=target_wm.model_dump_json().encode("utf-8"),
        expected_version=expected_ver,
    )
    return True


def _commit_staged_episode_watermark(
    state_store: OperationalStatePort,
    staged: _StagedEpisodeWatermark,
    now_ms: int,
) -> None:
    expected_ver = staged.expected_version
    budget = LoopBudget(max_steps=_CAS_MAX_ATTEMPTS)
    attempt = 0
    while attempt < _CAS_MAX_ATTEMPTS:
        budget.tick()
        attempt += 1
        try:
            state_store.put_state_cas(
                _POCKETCASTS_WATERMARK_NAMESPACE,
                staged.state_key,
                staged.payload_bytes,
                expected_version=expected_ver,
                updated_at_epoch_ms=now_ms,
            )
            return
        except CasConflictError:
            if attempt >= _CAS_MAX_ATTEMPTS:
                raise
            latest = state_store.get_state(_POCKETCASTS_WATERMARK_NAMESPACE, staged.state_key)
            if latest is not None and _try_parse_episode_watermark(latest.payload_bytes) == (
                staged.watermark
            ):
                return
            expected_ver = latest.version if latest is not None else 0


def _commit_all_staged_watermarks(
    state_store: OperationalStatePort,
    staged_by_key: Mapping[IdentifierStr, _StagedEpisodeWatermark],
) -> None:
    if not staged_by_key:
        return
    now_ms = max(0, int(time.time() * 1000))
    for staged in staged_by_key.values():
        _commit_staged_episode_watermark(state_store, staged, now_ms)


def _filter_default_listen_status(mode: PocketCastsEpisodeFilter) -> PocketCastsListenStatus:
    if mode == PocketCastsEpisodeFilter.STARRED:
        return PocketCastsListenStatus.STARRED
    if mode == PocketCastsEpisodeFilter.HISTORY:
        return PocketCastsListenStatus.PLAYED
    return PocketCastsListenStatus.IN_PROGRESS


def _build_pocketcasts_specs(connector_id: str) -> tuple[ConnectorCapabilitySpec, ...]:
    specs = (
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="pocketcasts_list_subscriptions",
            description="List subscribed PocketCasts podcasts (strictly READ_ONLY).",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="pocketcasts_list_episodes",
            description="List PocketCasts episodes by in_progress/starred/history filter.",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
    )
    for spec in specs:
        if not admits_vertical_readonly_rank(spec.posture_rank):
            msg = f"PocketCasts capability '{spec.name}' violated READ_ONLY rank == 0 (INV-005)."
            raise ValueError(msg)
    return specs


async def _list_subscriptions_json(
    ctx: _PocketCastsRuntimeCtx,
    limit: int,
) -> PocketCastsJsonMap:
    clamped = clamp_feed_item_limit(limit)
    payload = await _dispatch_pocketcasts_get(ctx, "/user/podcast/list")
    raw_list = payload.get("podcasts")
    entries = raw_list if isinstance(raw_list, list) else []
    podcasts: list[FeedJsonValue] = []
    for item in entries:
        if len(podcasts) >= clamped:
            break
        if not isinstance(item, dict):
            continue
        pod_uuid = _strict_str_field(item, "uuid")
        title = _strict_str_field(item, "title")
        if pod_uuid is None or title is None:
            continue
        podcasts.append(
            {
                "podcast_uuid": pod_uuid,
                "title": title,
                "url": _sanitize_optional_episode_url(_strict_str_field(item, "url")),
            }
        )
    return {"count": len(podcasts), "podcasts": podcasts}


async def _list_episodes_json(
    ctx: _PocketCastsRuntimeCtx,
    filter_mode: PocketCastsEpisodeFilter,
    limit: int,
) -> PocketCastsJsonMap:
    clamped = clamp_feed_item_limit(limit)
    endpoint = _EPISODE_FILTER_ENDPOINTS[filter_mode]
    payload = await _dispatch_pocketcasts_get(ctx, endpoint)
    raw_list = payload.get("episodes")
    entries = raw_list if isinstance(raw_list, list) else []
    default_status = _filter_default_listen_status(filter_mode)
    episodes: list[FeedJsonValue] = []
    quarantined_count = 0
    for item in entries:
        if len(episodes) >= clamped:
            break
        disp, progress_sec = _ingest_raw_episode_item(
            item,
            default_status,
            ctx.config.default_ingest_timestamp,
        )
        if not isinstance(disp, ValidatedCoreEnvelope):
            quarantined_count += 1
            continue
        rec = PocketCastsEpisodeRecord.from_core_event(disp.core_event)
        episodes.append(
            {
                "episode_uuid": rec.episode_uuid,
                "podcast_uuid": rec.podcast_uuid,
                "episode_title": rec.episode_title,
                "listen_status": rec.listen_status.value,
                "episode_url": rec.episode_url,
                "played_up_to_sec": progress_sec,
            }
        )
    return {
        "count": len(episodes),
        "quarantined_count": quarantined_count,
        "episodes": episodes,
    }


class PocketCastsVerticalConnector:
    """Zero-kernel-churn READ_ONLY ConnectorPort for PocketCasts listening state (INV-005)."""

    @jezz_callable
    def __init__(
        self,
        config: PocketCastsConnectorConfig,
        *,
        state_store: GuardedStateStore,
        secret_provider: GuardedSecretProvider | None = None,
        http_client: GuardedAsyncHttpClient | None = None,
        sleep_ms_fn: GuardedSleepFn | None = None,
    ) -> None:
        resolved_provider = (
            secret_provider if secret_provider is not None else build_default_secret_registry()
        )
        resolved_sleep = sleep_ms_fn if sleep_ms_fn is not None else _default_sleep_ms
        self._ctx: _PocketCastsRuntimeCtx = _PocketCastsRuntimeCtx(
            config=config,
            state_store=state_store,
            secret_provider=resolved_provider,
            http_client=http_client,
            sleep_ms_fn=resolved_sleep,
        )

    @property
    def connector_id(self) -> IdentifierStr:
        """Stable connector namespace identifier."""
        return self._ctx.config.connector_id

    @jezz_callable
    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        """Return strictly READ_ONLY (rank == 0) Plane B capability descriptors (INV-005)."""
        return _build_pocketcasts_specs(self._ctx.config.connector_id)

    @jezz_callable
    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        """Bind strictly READ_ONLY Plane B subscription and episode lookup callables."""
        ctx = self._ctx
        specs = {s.name: s for s in self.capability_specs()}

        async def pocketcasts_list_subscriptions(
            limit: BoundedFeedItemLimit = 25,
        ) -> PocketCastsJsonMap:
            return await _list_subscriptions_json(ctx, limit)

        async def pocketcasts_list_episodes(
            filter_mode: PocketCastsEpisodeFilter = PocketCastsEpisodeFilter.IN_PROGRESS,
            limit: BoundedFeedItemLimit = 25,
        ) -> PocketCastsJsonMap:
            return await _list_episodes_json(ctx, filter_mode, limit)

        return (
            BoundConnectorCapability(
                spec=specs["pocketcasts_list_subscriptions"],
                handler=pocketcasts_list_subscriptions,
            ),
            BoundConnectorCapability(
                spec=specs["pocketcasts_list_episodes"],
                handler=pocketcasts_list_episodes,
            ),
        )

    @jezz_callable
    async def ingest_with_quarantine(
        self,
        *,
        limit: BoundedIngestBatchLimit = 50,
        filter_mode: PocketCastsEpisodeFilter = PocketCastsEpisodeFilter.IN_PROGRESS,
    ) -> PocketCastsIngestBatchReport:
        """Ingest episodes through Alloy Tier-1 airlock, isolating malformed drift cleanly."""
        effective_cap = min(limit, clamp_feed_item_limit(self._ctx.config.item_limit))
        payload = await _dispatch_pocketcasts_get(
            self._ctx,
            _EPISODE_FILTER_ENDPOINTS[filter_mode],
        )
        raw_list = payload.get("episodes")
        entries = raw_list if isinstance(raw_list, list) else []
        default_status = _filter_default_listen_status(filter_mode)
        validated: list[ValidatedCoreEnvelope] = []
        quarantined: list[MalformedQuarantine] = []
        quarantined_overflow_count = 0
        staged_by_key: dict[IdentifierStr, _StagedEpisodeWatermark] = {}
        for item in entries:
            if len(validated) >= effective_cap:
                break
            disp, progress_sec = _ingest_raw_episode_item(
                item,
                default_status,
                self._ctx.config.default_ingest_timestamp,
            )
            if isinstance(disp, ValidatedCoreEnvelope):
                rec = PocketCastsEpisodeRecord.from_core_event(disp.core_event)
                if _stage_episode_watermark_if_changed(
                    self._ctx.state_store,
                    staged_by_key,
                    rec.episode_uuid,
                    rec.listen_status,
                    progress_sec,
                ):
                    validated.append(disp)
                continue
            quarantined_overflow_count = _record_quarantined_item(
                quarantined,
                disp,
                quarantined_overflow_count,
            )
        report = PocketCastsIngestBatchReport(
            validated_envelopes=tuple(validated),
            quarantined_items=tuple(quarantined),
            quarantined_overflow_count=quarantined_overflow_count,
        )
        _commit_all_staged_watermarks(self._ctx.state_store, staged_by_key)
        return report

    @jezz_callable
    async def ingest_batch(
        self,
        *,
        limit: BoundedIngestBatchLimit = 50,
    ) -> tuple[ValidatedCoreEnvelope, ...]:
        """Plane A ConnectorPort ingest returning validated Alloy CoreEvent envelopes."""
        report = await self.ingest_with_quarantine(limit=limit)
        return report.validated_envelopes
