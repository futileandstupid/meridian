"""SSRF-guarded, XXE-blocking RSS 2.0, Atom 1.0, and JSONFeed 1.1 connector (INV-004, INV-019)."""

import asyncio
import codecs
import email.utils
import ipaddress
import re
import socket
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, ClassVar, Final
from xml.etree.ElementTree import Element

import httpx
from alloy.domain import (
    AlloyFieldMeta,
    CoreRecord,
    DatasetContract,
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
    MutationPosture,
)
from bedrock.domain import CasConflictError, OperationalStatePort, compute_sha256_hex
from conduit.domain import SanitizedUrlStr, sanitize_captured_url
from jezz.guards import (
    STRICT_FROZEN_CONFIG,
    WIRE_TUPLE_VALIDATOR,
    BoundedText,
    BudgetExceededError,
    IdentifierStr,
    InstanceGuard,
    LoopBudget,
    NonNegativeInt,
    ShortText,
    SourceCodeText,
    jezz_callable,
)
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from meridian.domain.bounds import (
    BoundedFeedItemLimit,
    BoundedHttpTimeoutSec,
    admits_vertical_readonly_rank,
    clamp_feed_item_limit,
    clamp_http_timeout_sec,
)

type _JsonScalar = str | int | float | bool | None
type FeedJsonValue = _JsonScalar | list[FeedJsonValue] | dict[str, FeedJsonValue]
type GuardedStateStore = Annotated[OperationalStatePort, InstanceGuard(OperationalStatePort)]
type GuardedAsyncHttpClient = Annotated[httpx.AsyncClient, InstanceGuard(httpx.AsyncClient)]
type BoundedFeedResponseBytes = Annotated[int, Field(ge=1_024, le=524_288)]
type BoundedFeedPayloadBytes = Annotated[bytes, Field(max_length=524_288)]
type _QuarantinableFeedError = httpx.HTTPError | TimeoutError | BudgetExceededError | ValueError

_JSON_VALUE_ADAPTER: Final[TypeAdapter[FeedJsonValue]] = TypeAdapter(FeedJsonValue)
_FEED_WATERMARK_NAMESPACE: Final[str] = "meridian_vertical_feed_watermarks"
_DEFAULT_INGEST_TIMESTAMP: Final[str] = "2026-12-16T00:00:00.000Z"
_MAX_FEED_RESPONSE_BYTES: Final[int] = 524_288
_STREAM_CHUNK_BYTES: Final[int] = 16_384
_MAX_REDIRECT_HOPS: Final[int] = 5
_CAS_MAX_ATTEMPTS: Final[int] = 4
_MAX_STORED_GUIDS: Final[int] = 200
_REDIRECT_STATUS_CODES: Final[frozenset[int]] = frozenset({301, 302, 303, 307, 308})
_FORBIDDEN_HOST_SUFFIXES: Final[tuple[str, ...]] = (".localhost", ".local", ".internal")
_OBFUSCATED_IP_LABEL_RE: Final[re.Pattern[str]] = re.compile(r"^(?:0x[0-9a-f]+|[0-9]+)$")
_XML_DTD_OR_ENTITY_RE: Final[re.Pattern[str]] = re.compile(
    r"<!\s*(?:doctype|entity)\b",
    flags=re.IGNORECASE,
)


class _FeedSecurityAirlockError(ValueError):
    """Fail-closed security airlock rejection for SSRF or XML DOCTYPE/ENTITY XXE (INV-004)."""


class FeedFormatKind(StrEnum):
    """Supported syndication wire formats normalized by ``FeedVerticalConnector``."""

    RSS_20 = "rss_20"
    ATOM_10 = "atom_10"
    JSON_FEED_11 = "json_feed_11"


class FeedEntryCoreRecord(CoreRecord):
    """Canonical Alloy CoreRecord for normalized RSS 2.0, Atom 1.0, and JSONFeed 1.1 items."""

    __event_source__: ClassVar[str] = "vertical_feeds"
    __event_discriminator__: ClassVar[str] = "feed_entry"
    __schema_version__: ClassVar[str] = "1-0-0"

    entry_guid: Annotated[
        IdentifierStr,
        AlloyFieldMeta(correlation_namespace="feed_entry_guid", check_qa_sentinel=False),
    ]
    feed_format: FeedFormatKind
    title: Annotated[ShortText, AlloyFieldMeta(check_qa_sentinel=False)]
    item_url: Annotated[
        SanitizedUrlStr,
        AlloyFieldMeta(correlation_namespace="feed_item_url", check_qa_sentinel=False),
    ]
    summary: Annotated[BoundedText, AlloyFieldMeta(check_qa_sentinel=False)] = ""


FEED_ENTRY_CONTRACT: Final[DatasetContract] = compile_dataset_contract(FeedEntryCoreRecord)


class NormalizedFeedItem(BaseModel):
    """Sanitized syndication item projected prior to Alloy CoreRecord framing."""

    model_config = STRICT_FROZEN_CONFIG

    feed_url: SanitizedUrlStr
    entry_guid: IdentifierStr
    feed_format: FeedFormatKind
    title: ShortText
    item_url: SanitizedUrlStr
    summary: BoundedText = ""
    published_at: UtcIsoTimestampStr


class FeedPollFailure(BaseModel):
    """Per-feed upstream transport, HTTP status, byte-cap, or parse fault (INV-019)."""

    model_config = STRICT_FROZEN_CONFIG

    feed_url: SanitizedUrlStr
    error_kind: IdentifierStr
    detail: ShortText


class FeedIngestBatchReport(BaseModel):
    """Plane A multi-feed ingestion report pairing Alloy envelopes with quarantined feed faults."""

    model_config = STRICT_FROZEN_CONFIG

    envelopes: Annotated[
        tuple[ValidatedCoreEnvelope, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=500),
    ] = ()
    failed_feeds: Annotated[
        tuple[FeedPollFailure, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=64),
    ] = ()


class FeedLookupResult(BaseModel):
    """JSON-clean Plane B response model for ``feeds_fetch_items`` and ``feeds_search_items``."""

    model_config = STRICT_FROZEN_CONFIG

    count: NonNegativeInt
    items: Annotated[
        tuple[NormalizedFeedItem, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=200),
    ] = ()
    failed_feeds: Annotated[
        tuple[FeedPollFailure, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=64),
    ] = ()


class FeedConnectorConfig(BaseModel):
    """Configuration for ``FeedVerticalConnector`` with zero hardcoded personal feeds."""

    model_config = STRICT_FROZEN_CONFIG

    connector_id: IdentifierStr = "feeds"
    feed_urls: Annotated[
        tuple[SanitizedUrlStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(min_length=1, max_length=64),
    ]
    timeout_sec: BoundedHttpTimeoutSec = 15
    item_limit_per_feed: BoundedFeedItemLimit = 25
    max_response_bytes: BoundedFeedResponseBytes = _MAX_FEED_RESPONSE_BYTES
    user_agent: IdentifierStr = "meridian-vertical-feeds-0.1"
    default_ingest_timestamp: UtcIsoTimestampStr = _DEFAULT_INGEST_TIMESTAMP

    @classmethod
    @jezz_callable
    def from_unclamped(
        cls,
        *,
        feed_urls: Annotated[Sequence[BoundedText], Field(min_length=1, max_length=64)],
        timeout_sec: NonNegativeInt = 15,
        item_limit_per_feed: NonNegativeInt = 25,
        max_response_bytes: BoundedFeedResponseBytes = _MAX_FEED_RESPONSE_BYTES,
        connector_id: IdentifierStr = "feeds",
        user_agent: IdentifierStr = "meridian-vertical-feeds-0.1",
    ) -> FeedConnectorConfig:
        """Sanitize feed URLs and clamp timeout and item-count limits (INV-002, INV-004)."""
        cleaned_urls = tuple(dict.fromkeys(sanitize_captured_url(u) for u in feed_urls))
        return cls(
            connector_id=connector_id,
            feed_urls=cleaned_urls,
            timeout_sec=clamp_http_timeout_sec(timeout_sec),
            item_limit_per_feed=clamp_feed_item_limit(item_limit_per_feed),
            max_response_bytes=max_response_bytes,
            user_agent=user_agent,
        )


class _PersistedFeedWatermark(BaseModel):
    model_config = STRICT_FROZEN_CONFIG

    etag: BoundedText = ""
    seen_guids: Annotated[
        tuple[IdentifierStr, ...],
        WIRE_TUPLE_VALIDATOR,
        Field(max_length=256),
    ] = ()


@dataclass(frozen=True)
class _FeedRuntimeCtx:
    config: FeedConnectorConfig
    state_store: OperationalStatePort
    http_client: httpx.AsyncClient | None


def _is_public_single_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        addr.is_global
        and not addr.is_loopback
        and not addr.is_private
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_unspecified
        and not addr.is_reserved
    )


def _is_public_global_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None and not _is_public_single_ip(addr.ipv4_mapped):
            return False
        if addr.sixtofour is not None and not _is_public_single_ip(addr.sixtofour):
            return False
        if addr.teredo is not None:
            srv_ip, cli_ip = addr.teredo
            if not (_is_public_single_ip(srv_ip) and _is_public_single_ip(cli_ip)):
                return False
    return _is_public_single_ip(addr)


def _validate_host_or_ip_literal(raw_host: str, raw_url: str) -> tuple[str, bool]:
    if "%" in raw_host:
        msg = f"Refusing zone-scoped host in feed URL '{raw_url}' (INV-004)."
        raise _FeedSecurityAirlockError(msg)
    norm_host = raw_host.rstrip(".").lower()
    if not norm_host or any(ord(ch) <= 32 or ord(ch) == 127 for ch in norm_host):
        msg = f"Refusing empty or control-character host in feed URL '{raw_url}'."
        raise _FeedSecurityAirlockError(msg)
    if norm_host == "localhost" or norm_host.endswith(_FORBIDDEN_HOST_SUFFIXES):
        msg = f"Refusing non-public hostname '{norm_host}' in feed URL '{raw_url}' (INV-004)."
        raise _FeedSecurityAirlockError(msg)
    try:
        addr = ipaddress.ip_address(norm_host)
    except ValueError:
        labels = norm_host.split(".")
        bad_label = (
            any(not lbl for lbl in labels)
            or all(_OBFUSCATED_IP_LABEL_RE.fullmatch(lbl) is not None for lbl in labels)
            or _OBFUSCATED_IP_LABEL_RE.fullmatch(labels[-1]) is not None
        )
        if bad_label:
            msg = f"Refusing obfuscated numeric/hex host '{norm_host}' in '{raw_url}'."
            raise _FeedSecurityAirlockError(msg) from None
        return norm_host, False
    if not _is_public_global_ip(addr):
        msg = f"Refusing non-global IP literal '{addr}' in feed URL '{raw_url}' (INV-004)."
        raise _FeedSecurityAirlockError(msg)
    return norm_host, True


async def _verify_dns_global_ips(
    norm_host: str,
    port: int,
    raw_url: str,
    *,
    require_resolvable_dns: bool,
) -> None:
    try:
        async with asyncio.timeout(10.0):
            infos = await asyncio.get_running_loop().getaddrinfo(
                norm_host,
                port,
                type=socket.SOCK_STREAM,
            )
    except OSError as exc:
        if require_resolvable_dns:
            msg = f"DNS resolution failed for feed host '{norm_host}': {exc}"
            raise _FeedSecurityAirlockError(msg) from exc
        return
    if not infos:
        msg = f"DNS resolution returned zero addresses for feed host '{norm_host}'."
        raise _FeedSecurityAirlockError(msg)
    for _fam, _stype, _proto, _canon, sockaddr in infos:
        raw_ip = str(sockaddr[0]).split("%", maxsplit=1)[0]
        resolved_addr = ipaddress.ip_address(raw_ip)
        if not _is_public_global_ip(resolved_addr):
            msg = (
                f"Refusing feed URL '{raw_url}': host '{norm_host}' resolved to non-global IP "
                f"'{resolved_addr}' (INV-004)."
            )
            raise _FeedSecurityAirlockError(msg)


@jezz_callable
async def validate_public_feed_url(
    raw_url: ShortText,
    *,
    require_resolvable_dns: bool = True,
) -> SanitizedUrlStr:
    """Sanitize ``raw_url`` and verify global public IP resolution (INV-004)."""
    try:
        sanitized = sanitize_captured_url(raw_url)
    except ValueError as exc:
        raise _FeedSecurityAirlockError(str(exc)) from exc
    parsed = httpx.URL(sanitized)
    if parsed.scheme not in {"http", "https"} or not parsed.host:
        msg = f"Feed URL requires absolute http/https scheme and host, got '{raw_url}'."
        raise _FeedSecurityAirlockError(msg)
    norm_host, is_ip = _validate_host_or_ip_literal(parsed.host, sanitized)
    if not is_ip:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        await _verify_dns_global_ips(
            norm_host,
            port,
            sanitized,
            require_resolvable_dns=require_resolvable_dns,
        )
    return sanitized


@jezz_callable
def assert_xml_free_of_doctype_and_entities(raw_xml: SourceCodeText) -> None:
    """Reject XML containing case-insensitive ``<!DOCTYPE`` or ``<!ENTITY`` declarations."""
    if "\x00" in raw_xml:
        msg = "Feed XML payload contains embedded NUL bytes (INV-004)."
        raise _FeedSecurityAirlockError(msg)
    if _XML_DTD_OR_ENTITY_RE.search(raw_xml) is not None:
        msg = (
            "Feed XML payload rejected: <!DOCTYPE and <!ENTITY declarations are prohibited "
            "to block XXE and billion-laughs expansion (INV-004)."
        )
        raise _FeedSecurityAirlockError(msg)


def _format_utc_iso(dt: datetime) -> UtcIsoTimestampStr:
    utc_dt = dt.astimezone(UTC) if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    ms = utc_dt.microsecond // 1000
    return f"{utc_dt:%Y-%m-%dT%H:%M:%S}.{ms:03d}Z"


def _try_parse_iso_datetime(cleaned: str) -> datetime | None:
    iso_cand = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        return datetime.fromisoformat(iso_cand)
    except ValueError:
        return None


def _normalize_feed_timestamp(raw_ts: str | None, fallback_ts: str) -> UtcIsoTimestampStr:
    if raw_ts is None or not raw_ts.strip():
        return fallback_ts
    cleaned = raw_ts.strip()
    iso_dt = _try_parse_iso_datetime(cleaned)
    if iso_dt is not None:
        return _format_utc_iso(iso_dt)
    try:
        return _format_utc_iso(email.utils.parsedate_to_datetime(cleaned))
    except TypeError, ValueError:
        return fallback_ts


def _sanitize_item_link(raw_link: str | None, base_feed_url: SanitizedUrlStr) -> SanitizedUrlStr:
    if raw_link is None or not raw_link.strip():
        return base_feed_url
    joined = urllib.parse.urljoin(base_feed_url, raw_link.strip())
    try:
        return sanitize_captured_url(joined)
    except ValueError:
        return base_feed_url


def _strict_json_str(mapping: Mapping[str, FeedJsonValue], key: str) -> str | None:
    val = mapping.get(key)
    if not isinstance(val, str):
        return None
    stripped = val.strip()
    return stripped if stripped else None


def _parse_json_feed_items(
    raw_bytes: bytes,
    feed_url: SanitizedUrlStr,
    default_ts: UtcIsoTimestampStr,
    limit: int,
) -> tuple[NormalizedFeedItem, ...]:
    try:
        decoded = _JSON_VALUE_ADAPTER.validate_json(raw_bytes)
    except ValidationError as exc:
        msg = f"Malformed JSONFeed 1.1 payload from '{feed_url}'."
        raise ValueError(msg) from exc
    if not isinstance(decoded, dict):
        msg = f"JSONFeed root from '{feed_url}' must be a JSON object."
        raise ValueError(msg)
    raw_items = decoded.get("items")
    if not isinstance(raw_items, list):
        msg = f"JSONFeed from '{feed_url}' omitted 'items' list."
        raise ValueError(msg)
    normalized: list[NormalizedFeedItem] = []
    for raw_entry in raw_items:
        if len(normalized) >= limit:
            break
        if not isinstance(raw_entry, dict):
            continue
        entry_id = _strict_json_str(raw_entry, "id")
        if entry_id is None:
            continue
        raw_link = _strict_json_str(raw_entry, "url") or _strict_json_str(raw_entry, "external_url")
        item_url = _sanitize_item_link(raw_link, feed_url)
        summary = (
            _strict_json_str(raw_entry, "summary")
            or _strict_json_str(raw_entry, "content_text")
            or ""
        )[:32_000]
        title = (_strict_json_str(raw_entry, "title") or summary[:120] or entry_id)[:512]
        pub_raw = _strict_json_str(raw_entry, "date_published") or _strict_json_str(
            raw_entry,
            "date_modified",
        )
        normalized.append(
            NormalizedFeedItem(
                feed_url=feed_url,
                entry_guid=entry_id[:256],
                feed_format=FeedFormatKind.JSON_FEED_11,
                title=title,
                item_url=item_url,
                summary=summary,
                published_at=_normalize_feed_timestamp(pub_raw, default_ts),
            )
        )
    return tuple(normalized)


def _local_xml_tag(tag: str) -> str:
    return tag.rsplit("}", maxsplit=1)[-1].lower()


def _child_xml_text(parent: Element, candidate_names: frozenset[str]) -> str | None:
    for child in parent:
        if _local_xml_tag(child.tag) in candidate_names and isinstance(child.text, str):
            stripped = child.text.strip()
            if stripped:
                return stripped
    return None


def _extract_atom_link(entry_el: Element) -> str | None:
    fallback_href: str | None = None
    for child in entry_el:
        if _local_xml_tag(child.tag) != "link":
            continue
        href = child.attrib.get("href", "").strip()
        if not href and isinstance(child.text, str):
            href = child.text.strip()
        if not href:
            continue
        rel = child.attrib.get("rel", "alternate").strip().lower()
        if rel in {"", "alternate"}:
            return href
        if fallback_href is None:
            fallback_href = href
    return fallback_href


def _parse_atom_entries(
    root: Element,
    feed_url: SanitizedUrlStr,
    default_ts: UtcIsoTimestampStr,
    limit: int,
) -> tuple[NormalizedFeedItem, ...]:
    items: list[NormalizedFeedItem] = []
    for child in root:
        if len(items) >= limit:
            break
        if _local_xml_tag(child.tag) != "entry":
            continue
        raw_link = _extract_atom_link(child)
        item_url = _sanitize_item_link(raw_link, feed_url)
        guid = _child_xml_text(child, frozenset({"id"})) or item_url
        title = (_child_xml_text(child, frozenset({"title"})) or guid)[:512]
        summary = (_child_xml_text(child, frozenset({"summary", "content"})) or "")[:32_000]
        raw_ts = _child_xml_text(child, frozenset({"updated", "published"}))
        items.append(
            NormalizedFeedItem(
                feed_url=feed_url,
                entry_guid=guid[:256],
                feed_format=FeedFormatKind.ATOM_10,
                title=title,
                item_url=item_url,
                summary=summary,
                published_at=_normalize_feed_timestamp(raw_ts, default_ts),
            )
        )
    return tuple(items)


def _iter_rss_item_elements(root: Element) -> list[Element]:
    found: list[Element] = []
    for child in root:
        tag = _local_xml_tag(child.tag)
        if tag == "item":
            found.append(child)
        elif tag == "channel":
            found.extend(sub for sub in child if _local_xml_tag(sub.tag) == "item")
    return found


def _parse_rss_items(
    root: Element,
    feed_url: SanitizedUrlStr,
    default_ts: UtcIsoTimestampStr,
    limit: int,
) -> tuple[NormalizedFeedItem, ...]:
    items: list[NormalizedFeedItem] = []
    for item_el in _iter_rss_item_elements(root)[:limit]:
        raw_link = _child_xml_text(item_el, frozenset({"link"}))
        item_url = _sanitize_item_link(raw_link, feed_url)
        title_raw = _child_xml_text(item_el, frozenset({"title"}))
        guid = _child_xml_text(item_el, frozenset({"guid"})) or raw_link or title_raw
        if guid is None:
            continue
        clean_guid = item_url if guid == raw_link else guid
        summary = (_child_xml_text(item_el, frozenset({"description", "encoded"})) or "")[:32_000]
        raw_ts = _child_xml_text(item_el, frozenset({"pubdate", "date"}))
        items.append(
            NormalizedFeedItem(
                feed_url=feed_url,
                entry_guid=clean_guid[:256],
                feed_format=FeedFormatKind.RSS_20,
                title=(title_raw or clean_guid)[:512],
                item_url=item_url,
                summary=summary,
                published_at=_normalize_feed_timestamp(raw_ts, default_ts),
            )
        )
    return tuple(items)


def _decode_utf_feed_text(raw_bytes: bytes) -> str:
    for bom, enc in (
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
        (codecs.BOM_UTF8, "utf-8-sig"),
    ):
        if raw_bytes.startswith(bom):
            return raw_bytes.decode(enc, errors="replace")
    return raw_bytes.decode("utf-8", errors="replace")


@jezz_callable
def parse_feed_payload(
    raw_bytes: BoundedFeedPayloadBytes,
    *,
    feed_url: SanitizedUrlStr,
    content_type: BoundedText = "",
    default_timestamp: UtcIsoTimestampStr = _DEFAULT_INGEST_TIMESTAMP,
    item_limit: BoundedFeedItemLimit = 25,
) -> tuple[NormalizedFeedItem, ...]:
    """Parse RSS 2.0, Atom 1.0, or JSONFeed 1.1 bytes after XXE declaration rejection."""
    clamped_limit = clamp_feed_item_limit(item_limit)
    sanitized_feed = sanitize_captured_url(feed_url)
    lower_ct = content_type.lower()
    trimmed_bytes = raw_bytes.lstrip()
    if "json" in lower_ct or trimmed_bytes.startswith(b"{"):
        return _parse_json_feed_items(raw_bytes, sanitized_feed, default_timestamp, clamped_limit)

    xml_text = _decode_utf_feed_text(raw_bytes)
    assert_xml_free_of_doctype_and_entities(xml_text)
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        msg = f"Malformed XML feed payload from '{sanitized_feed}': {exc}"
        raise ValueError(msg) from exc

    root_tag = _local_xml_tag(root.tag)
    if root_tag == "feed":
        return _parse_atom_entries(root, sanitized_feed, default_timestamp, clamped_limit)
    if root_tag in {"rss", "rdf"}:
        return _parse_rss_items(root, sanitized_feed, default_timestamp, clamped_limit)
    msg = f"Unsupported XML feed root element '<{root_tag}>' from '{sanitized_feed}'."
    raise ValueError(msg)


async def _read_streamed_feed_bytes(resp: httpx.Response, max_bytes: int) -> bytes:
    effective_cap = min(_MAX_FEED_RESPONSE_BYTES, max(1_024, max_bytes))
    buf = bytearray()
    budget = LoopBudget(max_steps=(effective_cap // _STREAM_CHUNK_BYTES) + 64)
    async for chunk in resp.aiter_bytes(chunk_size=_STREAM_CHUNK_BYTES):
        budget.tick()
        if len(buf) + len(chunk) > effective_cap:
            msg = (
                f"Feed HTTP response exceeded {effective_cap}-byte streaming cap "
                "(INV-004, JBC-FLT-006)."
            )
            raise BudgetExceededError(msg)
        buf.extend(chunk)
    return bytes(buf)


async def _send_single_feed_hop(
    client: httpx.AsyncClient,
    url: httpx.URL,
    headers: Mapping[str, str],
    timeout_sec: int,
    max_bytes: int,
) -> tuple[int, str | None, bytes, str, str]:
    req = client.build_request("GET", url, headers=headers, timeout=float(timeout_sec))
    async with asyncio.timeout(float(timeout_sec)):
        resp = await client.send(req, stream=True, follow_redirects=False)
        try:
            if resp.status_code == 304:
                return 304, None, b"", "", ""
            if resp.status_code in _REDIRECT_STATUS_CODES:
                return resp.status_code, resp.headers.get("location", "").strip(), b"", "", ""
            resp.raise_for_status()
            body = await _read_streamed_feed_bytes(resp, max_bytes)
            ct = resp.headers.get("content-type", "")
            etag = resp.headers.get("etag", "").strip()
            return resp.status_code, None, body, ct, etag
        finally:
            await resp.aclose()


async def _fetch_feed_with_validated_redirects(
    client: httpx.AsyncClient,
    ctx: _FeedRuntimeCtx,
    feed_url: str,
    *,
    etag: str,
) -> tuple[int, bytes, str, str]:
    require_dns = ctx.http_client is None
    timeout_sec = clamp_http_timeout_sec(ctx.config.timeout_sec)
    validated_initial = await validate_public_feed_url(
        feed_url,
        require_resolvable_dns=require_dns,
    )
    current_url = httpx.URL(validated_initial)
    headers: dict[str, str] = {
        "User-Agent": ctx.config.user_agent,
        "Accept": "application/feed+json, application/atom+xml, application/rss+xml, text/xml",
    }
    if etag:
        headers["If-None-Match"] = etag

    budget = LoopBudget(max_steps=_MAX_REDIRECT_HOPS + 1)
    hops = 0
    while hops <= _MAX_REDIRECT_HOPS:
        budget.tick()
        status, redirect_loc, body, ct, resp_etag = await _send_single_feed_hop(
            client,
            current_url,
            headers,
            timeout_sec,
            ctx.config.max_response_bytes,
        )
        if redirect_loc is None:
            return status, body, ct, resp_etag
        if not redirect_loc:
            msg = f"Feed redirect from '{current_url}' omitted Location header."
            raise ValueError(msg)
        if hops >= _MAX_REDIRECT_HOPS:
            msg = f"Exceeded maximum redirect hops ({_MAX_REDIRECT_HOPS}) for '{feed_url}'."
            raise ValueError(msg)
        hops += 1
        next_raw = str(current_url.join(redirect_loc))
        validated_next = await validate_public_feed_url(
            next_raw,
            require_resolvable_dns=require_dns,
        )
        current_url = httpx.URL(validated_next)
        headers.pop("If-None-Match", None)
    msg = f"Exceeded maximum redirect hops ({_MAX_REDIRECT_HOPS}) for '{feed_url}'."
    raise ValueError(msg)


async def _dispatch_feed_fetch(
    ctx: _FeedRuntimeCtx,
    feed_url: str,
    *,
    etag: str,
) -> tuple[int, bytes, str, str]:
    if ctx.http_client is not None:
        return await _fetch_feed_with_validated_redirects(
            ctx.http_client,
            ctx,
            feed_url,
            etag=etag,
        )
    clamped_timeout = clamp_http_timeout_sec(ctx.config.timeout_sec)
    async with httpx.AsyncClient(
        timeout=float(clamped_timeout),
        follow_redirects=False,
    ) as owned_client:
        return await _fetch_feed_with_validated_redirects(
            owned_client,
            ctx,
            feed_url,
            etag=etag,
        )


def _feed_state_key(feed_url: str) -> IdentifierStr:
    return f"feed_{compute_sha256_hex(feed_url.encode('utf-8'))[:24]}"


def _load_feed_watermark(
    state_store: OperationalStatePort,
    feed_url: str,
) -> _PersistedFeedWatermark:
    rec = state_store.get_state(_FEED_WATERMARK_NAMESPACE, _feed_state_key(feed_url))
    if rec is None:
        return _PersistedFeedWatermark()
    return _PersistedFeedWatermark.model_validate_json(rec.payload_bytes.decode("utf-8"))


def _save_feed_watermark_cas(
    state_store: OperationalStatePort,
    feed_url: str,
    etag: str,
    new_guids: Sequence[str],
) -> None:
    state_key = _feed_state_key(feed_url)
    now_ms = max(0, int(time.time() * 1000))
    budget = LoopBudget(max_steps=_CAS_MAX_ATTEMPTS)
    attempt = 0
    while attempt < _CAS_MAX_ATTEMPTS:
        budget.tick()
        attempt += 1
        existing = state_store.get_state(_FEED_WATERMARK_NAMESPACE, state_key)
        expected_ver = 0
        prior_etag = ""
        prior_guids: tuple[str, ...] = ()
        if existing is not None:
            parsed = _PersistedFeedWatermark.model_validate_json(
                existing.payload_bytes.decode("utf-8")
            )
            expected_ver = existing.version
            prior_etag = parsed.etag
            prior_guids = parsed.seen_guids
        merged_guids = tuple(dict.fromkeys((*prior_guids, *new_guids)))[-_MAX_STORED_GUIDS:]
        updated = _PersistedFeedWatermark(
            etag=(etag or prior_etag)[:2048],
            seen_guids=merged_guids,
        )
        try:
            state_store.put_state_cas(
                _FEED_WATERMARK_NAMESPACE,
                state_key,
                updated.model_dump_json().encode("utf-8"),
                expected_version=expected_ver,
                updated_at_epoch_ms=now_ms,
            )
            return
        except CasConflictError:
            if attempt >= _CAS_MAX_ATTEMPTS:
                raise


def _item_to_core_envelope(
    item: NormalizedFeedItem,
    ingested_at: UtcIsoTimestampStr,
) -> ValidatedCoreEnvelope | None:
    wire = encode_jcs_arbitrary(
        {
            "entry_guid": item.entry_guid,
            "feed_format": item.feed_format.value,
            "title": item.title,
            "item_url": item.item_url,
            "summary": item.summary,
            "source_event_at": item.published_at,
        }
    )
    frame = frame_raw_wire(
        event_source=FeedEntryCoreRecord.__event_source__,
        event_discriminator=FeedEntryCoreRecord.__event_discriminator__,
        raw_payload=wire,
        ingested_at=ingested_at,
    )
    disp = ingest_wire_with_model(
        frame,
        FeedEntryCoreRecord,
        ingested_at,
        contract=FEED_ENTRY_CONTRACT,
    )
    return disp if isinstance(disp, ValidatedCoreEnvelope) else None


def _build_feed_capability_specs(connector_id: str) -> tuple[ConnectorCapabilitySpec, ...]:
    specs = (
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="feeds_fetch_items",
            description="Fetch sanitized RSS 2.0, Atom 1.0, or JSONFeed 1.1 items (READ_ONLY).",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
        ConnectorCapabilitySpec(
            connector_id=connector_id,
            name="feeds_search_items",
            description="Search sanitized items across configured syndication feeds (READ_ONLY).",
            posture=MutationPosture.READ_ONLY,
            posture_rank=0,
        ),
    )
    for spec in specs:
        if not admits_vertical_readonly_rank(spec.posture_rank):
            msg = f"Vertical feed capability '{spec.name}' violated READ_ONLY rank == 0 (INV-004)."
            raise ValueError(msg)
    return specs


def _resolve_feed_error_kind(exc: _QuarantinableFeedError) -> IdentifierStr:
    if isinstance(exc, httpx.HTTPStatusError):
        return f"http_{exc.response.status_code}"
    if isinstance(exc, httpx.TimeoutException | TimeoutError):
        return "timeout_error"
    if isinstance(exc, httpx.HTTPError):
        return "transport_error"
    if isinstance(exc, BudgetExceededError):
        return "response_size_exceeded"
    return "feed_parse_error"


def _classify_feed_poll_failure(
    feed_url: SanitizedUrlStr,
    exc: _QuarantinableFeedError,
) -> FeedPollFailure:
    compact = " ".join(str(exc).split())
    detail = (compact or type(exc).__name__)[:1024]
    return FeedPollFailure(
        feed_url=feed_url,
        error_kind=_resolve_feed_error_kind(exc),
        detail=detail,
    )


def _raise_if_all_feeds_failed(
    healthy_feeds: int,
    failed_feeds: Sequence[FeedPollFailure],
) -> None:
    if healthy_feeds > 0 or not failed_feeds:
        return
    summary = "; ".join(
        f"{item.feed_url} ({item.error_kind}: {item.detail[:160]})" for item in failed_feeds
    )
    msg = (
        f"All {len(failed_feeds)} configured syndication feeds failed during multi-feed poll: "
        f"{summary[:800]} (INV-019)."
    )
    raise ValueError(msg)


async def _fetch_single_plane_b_target(
    ctx: _FeedRuntimeCtx,
    target: SanitizedUrlStr,
    rem: int,
) -> tuple[NormalizedFeedItem, ...]:
    status, body, ct, _etag = await _dispatch_feed_fetch(ctx, target, etag="")
    if status == 304 or not body:
        return ()
    parsed = parse_feed_payload(
        body,
        feed_url=target,
        content_type=ct,
        default_timestamp=ctx.config.default_ingest_timestamp,
        item_limit=rem,
    )
    return parsed[:rem]


async def _poll_plane_b_target(
    ctx: _FeedRuntimeCtx,
    target: SanitizedUrlStr,
    rem: int,
    *,
    isolate_faults: bool,
) -> tuple[NormalizedFeedItem, ...] | FeedPollFailure:
    try:
        return await _fetch_single_plane_b_target(ctx, target, rem)
    except _FeedSecurityAirlockError:
        raise
    except (httpx.HTTPError, TimeoutError, BudgetExceededError, ValueError) as exc:
        if not isolate_faults:
            raise
        return _classify_feed_poll_failure(target, exc)


async def _fetch_plane_b_items(
    ctx: _FeedRuntimeCtx,
    feed_url: str | None,
    limit: int,
) -> FeedLookupResult:
    clamped = clamp_feed_item_limit(limit)
    targets = (sanitize_captured_url(feed_url),) if feed_url is not None else ctx.config.feed_urls
    isolate_faults = len(targets) > 1
    collected: list[NormalizedFeedItem] = []
    failed: list[FeedPollFailure] = []
    healthy_feeds = 0
    for target in targets:
        rem = clamped - len(collected)
        if rem <= 0:
            break
        outcome = await _poll_plane_b_target(ctx, target, rem, isolate_faults=isolate_faults)
        if isinstance(outcome, FeedPollFailure):
            failed.append(outcome)
            continue
        healthy_feeds += 1
        collected.extend(outcome)
    if isolate_faults:
        _raise_if_all_feeds_failed(healthy_feeds, failed)
    return FeedLookupResult(
        count=len(collected),
        items=tuple(collected),
        failed_feeds=tuple(failed),
    )


async def _fetch_and_parse_feed_for_ingest(
    ctx: _FeedRuntimeCtx,
    feed_url: SanitizedUrlStr,
    etag: str,
    remaining_limit: int,
) -> tuple[str, tuple[NormalizedFeedItem, ...]] | None:
    status, body, ct, resp_etag = await _dispatch_feed_fetch(ctx, feed_url, etag=etag)
    if status == 304 or not body:
        return None
    per_feed_cap = clamp_feed_item_limit(min(remaining_limit, ctx.config.item_limit_per_feed))
    items = parse_feed_payload(
        body,
        feed_url=feed_url,
        content_type=ct,
        default_timestamp=ctx.config.default_ingest_timestamp,
        item_limit=per_feed_cap,
    )
    return resp_etag, items


async def _poll_ingest_target(
    ctx: _FeedRuntimeCtx,
    feed_url: SanitizedUrlStr,
    etag: str,
    rem: int,
    *,
    isolate_faults: bool,
) -> tuple[str, tuple[NormalizedFeedItem, ...]] | FeedPollFailure | None:
    try:
        return await _fetch_and_parse_feed_for_ingest(ctx, feed_url, etag, rem)
    except _FeedSecurityAirlockError:
        raise
    except (httpx.HTTPError, TimeoutError, BudgetExceededError, ValueError) as exc:
        if not isolate_faults:
            raise
        return _classify_feed_poll_failure(feed_url, exc)


def _commit_ingested_feed_items(
    ctx: _FeedRuntimeCtx,
    feed_url: SanitizedUrlStr,
    wm: _PersistedFeedWatermark,
    fetched: tuple[str, tuple[NormalizedFeedItem, ...]],
    remaining_limit: int,
) -> list[ValidatedCoreEnvelope]:
    resp_etag, items = fetched
    seen = set(wm.seen_guids)
    newly_seen: list[str] = []
    envelopes: list[ValidatedCoreEnvelope] = []
    for item in items:
        if len(envelopes) >= remaining_limit:
            break
        newly_seen.append(item.entry_guid)
        if item.entry_guid in seen:
            continue
        seen.add(item.entry_guid)
        env = _item_to_core_envelope(item, ctx.config.default_ingest_timestamp)
        if env is not None:
            envelopes.append(env)
    if resp_etag or newly_seen:
        _save_feed_watermark_cas(ctx.state_store, feed_url, resp_etag, newly_seen)
    return envelopes


async def _ingest_feeds_batch(
    ctx: _FeedRuntimeCtx,
    limit: BoundedIngestBatchLimit,
) -> FeedIngestBatchReport:
    targets = ctx.config.feed_urls
    isolate_faults = len(targets) > 1
    envelopes: list[ValidatedCoreEnvelope] = []
    failed: list[FeedPollFailure] = []
    healthy_feeds = 0
    for feed_url in targets:
        rem = limit - len(envelopes)
        if rem <= 0:
            break
        wm = _load_feed_watermark(ctx.state_store, feed_url)
        outcome = await _poll_ingest_target(
            ctx,
            feed_url,
            wm.etag,
            rem,
            isolate_faults=isolate_faults,
        )
        if isinstance(outcome, FeedPollFailure):
            failed.append(outcome)
            continue
        healthy_feeds += 1
        if outcome is not None:
            envelopes.extend(_commit_ingested_feed_items(ctx, feed_url, wm, outcome, rem))
    if isolate_faults:
        _raise_if_all_feeds_failed(healthy_feeds, failed)
    return FeedIngestBatchReport(
        envelopes=tuple(envelopes),
        failed_feeds=tuple(failed),
    )


class FeedVerticalConnector:
    """Zero-kernel-churn READ_ONLY ConnectorPort for RSS 2.0, Atom 1.0, and JSONFeed 1.1."""

    @jezz_callable
    def __init__(
        self,
        config: FeedConnectorConfig,
        *,
        state_store: GuardedStateStore,
        http_client: GuardedAsyncHttpClient | None = None,
    ) -> None:
        self._ctx: _FeedRuntimeCtx = _FeedRuntimeCtx(
            config=config,
            state_store=state_store,
            http_client=http_client,
        )

    @property
    def connector_id(self) -> IdentifierStr:
        """Stable connector namespace identifier."""
        return self._ctx.config.connector_id

    @jezz_callable
    def capability_specs(self) -> tuple[ConnectorCapabilitySpec, ...]:
        """Return strictly READ_ONLY (rank == 0) Plane B capability descriptors (INV-004)."""
        return _build_feed_capability_specs(self._ctx.config.connector_id)

    @jezz_callable
    def bind_capabilities(self) -> tuple[BoundConnectorCapability, ...]:
        """Bind strictly READ_ONLY Plane B feed fetch and search callables."""
        ctx = self._ctx
        specs = {s.name: s for s in self.capability_specs()}

        async def feeds_fetch_items(
            feed_url: ShortText | None = None,
            limit: BoundedFeedItemLimit = 25,
        ) -> FeedLookupResult:
            return await _fetch_plane_b_items(ctx, feed_url, limit)

        async def feeds_search_items(
            query: ShortText,
            limit: BoundedFeedItemLimit = 25,
        ) -> FeedLookupResult:
            clamped = clamp_feed_item_limit(limit)
            fetch_cap = clamp_feed_item_limit(
                max(clamped, ctx.config.item_limit_per_feed * len(ctx.config.feed_urls))
            )
            fetched = await _fetch_plane_b_items(ctx, None, fetch_cap)
            needle = query.strip().lower()
            matched = [
                it
                for it in fetched.items
                if needle in it.title.lower()
                or needle in it.summary.lower()
                or needle in it.item_url.lower()
            ][:clamped]
            return FeedLookupResult(
                count=len(matched),
                items=tuple(matched),
                failed_feeds=fetched.failed_feeds,
            )

        return (
            BoundConnectorCapability(spec=specs["feeds_fetch_items"], handler=feeds_fetch_items),
            BoundConnectorCapability(spec=specs["feeds_search_items"], handler=feeds_search_items),
        )

    @jezz_callable
    async def ingest_with_quarantine(
        self,
        *,
        limit: BoundedIngestBatchLimit = 50,
    ) -> FeedIngestBatchReport:
        """Poll configured feeds isolating per-feed upstream faults when multi-feed (INV-019)."""
        return await _ingest_feeds_batch(self._ctx, limit)

    @jezz_callable
    async def ingest_batch(
        self,
        *,
        limit: BoundedIngestBatchLimit = 50,
    ) -> tuple[ValidatedCoreEnvelope, ...]:
        """Poll configured feeds with ETag/GUID watermarks into Alloy ValidatedCoreEnvelopes."""
        report = await self.ingest_with_quarantine(limit=limit)
        return report.envelopes
