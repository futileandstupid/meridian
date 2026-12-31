"""Unit and Hypothesis property tests for ``meridian.connectors`` (INV-004..INV-005, 010)."""

import asyncio
import codecs
import inspect
import socket
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import httpx
import pytest
from augur.domain import (
    ConnectorPort,
    ExternalCitationRef,
    MutationPosture,
    UpstreamCitationStatus,
    UpstreamCitationVerifierPort,
)
from augur.sandbox.monty_firewall import build_posture_scoped_toolset
from bedrock.domain import (
    BoundedCasVersion,
    BoundedInlineStateBytes,
    BoundedKeyPageLimit,
    BoundedSearchTopK,
    EmbeddingVectorTuple,
    HybridSearchHit,
    IndexedPassage,
    OperationalStatePort,
    VersionedStateRecord,
    compute_sha256_hex,
    parse_credential_vault_uri,
)
from bedrock.local import LocalCasArtifactLake, LocalSqliteStateStore
from hypothesis import given
from hypothesis import strategies as st
from jezz.guards import (
    BudgetExceededError,
    ContainedPath,
    FiniteFloat,
    IdentifierStr,
    NonNegativeInt,
    ShortText,
)
from jezz.secrets import DEFAULT_AGENT_REASON
from pydantic import SecretStr

from meridian.connectors import (
    BibliographicConnectorConfig,
    BibliographicLookupResult,
    BibliographicRegistryConnector,
    FeedConnectorConfig,
    FeedEntryCoreRecord,
    FeedFormatKind,
    FeedIngestBatchReport,
    FeedLookupResult,
    FeedPollFailure,
    FeedVerticalConnector,
    PocketCastsConnectorConfig,
    PocketCastsEpisodeFilter,
    PocketCastsEpisodeRecord,
    PocketCastsIngestBatchReport,
    PocketCastsVerticalConnector,
    assert_xml_free_of_doctype_and_entities,
    compute_pocketcasts_retry_delay_ms,
    compute_title_similarity_bps,
    count_author_surname_overlap,
    parse_feed_payload,
    reconstruct_openalex_abstract,
    validate_public_feed_url,
)

_RSS_SAMPLE_XML: bytes = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b"<rss version='2.0'><channel><title>Systems Security Feed</title>"
    b"<item><guid>rss-item-1</guid><title>Rust Memory Safety Advisory</title>"
    b"<link>https://blog.example.com/posts/rust-advisory?utm_source=rss&amp;token=dropme#top</link>"
    b"<description>Upgrade crate before 2.0 release.</description>"
    b"<pubDate>2026-12-16T01:00:00.000Z</pubDate></item></channel></rss>"
)

_ATOM_SAMPLE_XML: bytes = (
    b'<?xml version="1.0" encoding="UTF-8"?>'
    b"<feed xmlns='http://www.w3.org/2005/Atom'><title>Kernel Engineering Notes</title>"
    b"<entry><id>atom-entry-1</id><title>Zero-Copy Ring Buffers</title>"
    b"<link rel='alternate' href='https://notes.example.com/ring-buffers?fbclid=xyz#sec1'/>"
    b"<summary>Bounded DMA descriptor ring analysis.</summary>"
    b"<updated>2026-12-16T02:00:00.000Z</updated></entry></feed>"
)

_JSON_FEED_SAMPLE: bytes = (
    b'{"version": "https://jsonfeed.org/version/1.1", "title": "JSON Security Bulletin",'
    b' "items": ['
    b'{"id": "jf-1", "title": "JSONFeed Release Notes",'
    b' "url": "https://json.example.com/item/1?apikey=abc123",'
    b' "summary": null, "content_text": "Strict non-null extraction verified.",'
    b' "date_published": "2026-12-16T03:00:00.000Z"},'
    b'{"id": null, "title": null, "url": "https://json.example.com/ignored"}'
    b"]}"
)


class _HermeticVaultProvider:
    """Hermetic SecretProviderPort test double with LCOM4 == 1 shared state."""

    def __init__(self, entries: dict[str, str]) -> None:
        self._entries: dict[str, str] = dict(entries)

    def resolve_uri(
        self,
        ref_uri: ShortText,
        /,
        *,
        reason: ShortText = DEFAULT_AGENT_REASON,
    ) -> SecretStr:
        _ = reason
        if ref_uri not in self._entries:
            msg = f"Unregistered test vault URI '{ref_uri}'."
            raise KeyError(msg)
        return SecretStr(self._entries[ref_uri])

    def recorded_uris(self) -> tuple[str, ...]:
        return tuple(sorted(self._entries))


class _FaultyWatermarkStore:
    """OperationalStatePort wrapper injecting mid-batch read faults with LCOM4 == 1."""

    def __init__(
        self,
        delegate: OperationalStatePort,
        counters: dict[str, int],
    ) -> None:
        self._ctx: tuple[OperationalStatePort, dict[str, int]] = (delegate, counters)

    def get_state(
        self,
        namespace: IdentifierStr,
        state_key: IdentifierStr,
    ) -> VersionedStateRecord | None:
        delegate, counters = self._ctx
        counters["gets"] = counters.get("gets", 0) + 1
        fail_on_get = counters.get("fail_on_get", 0)
        if fail_on_get > 0 and counters["gets"] == fail_on_get:
            msg = "simulated mid-batch state read failure"
            raise OSError(msg)
        return delegate.get_state(namespace, state_key)

    def put_state_cas(
        self,
        namespace: IdentifierStr,
        state_key: IdentifierStr,
        payload_bytes: BoundedInlineStateBytes,
        *,
        expected_version: BoundedCasVersion,
        updated_at_epoch_ms: NonNegativeInt,
        spill_artifact_uri: ShortText | None = None,
    ) -> VersionedStateRecord:
        delegate, counters = self._ctx
        counters["puts"] = counters.get("puts", 0) + 1
        return delegate.put_state_cas(
            namespace,
            state_key,
            payload_bytes,
            expected_version=expected_version,
            updated_at_epoch_ms=updated_at_epoch_ms,
            spill_artifact_uri=spill_artifact_uri,
        )

    def list_namespace_keys(
        self,
        namespace: IdentifierStr,
        *,
        limit: BoundedKeyPageLimit = 100,
    ) -> tuple[IdentifierStr, ...]:
        return self._ctx[0].list_namespace_keys(namespace, limit=limit)


async def _invoke_async_bound[T](
    handler: Callable[..., object],
    expected_type: type[T],
    **kwargs: object,
) -> T:
    raw = handler(**kwargs)
    assert inspect.isawaitable(raw)
    resolved: object = await raw
    assert isinstance(resolved, expected_type)
    return resolved


def _dispatch_feed_special_routes(path: str) -> httpx.Response | None:
    if path == "/hop-to-atom":
        return httpx.Response(301, headers={"Location": "https://feeds.example.com/atom.xml"})
    if path == "/redirect-empty":
        return httpx.Response(302, headers={})
    if path == "/redirect-loop":
        return httpx.Response(302, headers={"Location": "https://feeds.example.com/redirect-loop"})
    if path == "/redirect-to-loopback":
        return httpx.Response(302, headers={"Location": "http://127.0.0.1/internal.xml"})
    if path == "/oversized.xml":
        return httpx.Response(
            200,
            content=b"<rss>" + (b"a" * 530_000) + b"</rss>",
            headers={"Content-Type": "application/rss+xml"},
        )
    return None


def _build_feed_mock_transport(poll_counts: dict[str, int]) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/rss.xml":
            poll_counts["rss"] = poll_counts.get("rss", 0) + 1
            if request.headers.get("If-None-Match") == '"etag-rss-v1"':
                return httpx.Response(304)
            return httpx.Response(
                200,
                content=_RSS_SAMPLE_XML,
                headers={"Content-Type": "application/rss+xml", "ETag": '"etag-rss-v1"'},
            )
        if path == "/atom.xml":
            return httpx.Response(
                200,
                content=_ATOM_SAMPLE_XML,
                headers={"Content-Type": "application/atom+xml"},
            )
        if path == "/feed.json":
            return httpx.Response(
                200,
                content=_JSON_FEED_SAMPLE,
                headers={"Content-Type": "application/feed+json"},
            )
        special = _dispatch_feed_special_routes(path)
        return special if special is not None else httpx.Response(404)

    return httpx.MockTransport(_handler)


def _build_pocketcasts_mock_transport(pc_attempts: dict[str, int]) -> httpx.MockTransport:
    episodes_payload = {
        "episodes": [
            {
                "uuid": "ep-valid-01",
                "podcastUuid": "pod-01",
                "podcastTitle": "Distributed Systems Hour",
                "title": "Consensus Under Partition",
                "playingStatus": "in_progress",
                "playedUpTo": 420,
                "url": "https://podcast.example.com/ep/1?token=redactme",
                "published": "2026-12-16T04:00:00Z",
            },
            {
                "uuid": None,
                "podcastUuid": "pod-01",
                "podcastTitle": None,
                "title": None,
                "playingStatus": "UNMODELED_DRIFT_ENUM",
                "playedUpTo": -99,
            },
        ]
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.headers.get("Authorization") == "Bearer pc-session-val-01"
        if request.url.path == "/user/podcast/list":
            return httpx.Response(
                200,
                json={
                    "podcasts": [
                        {
                            "uuid": "pod-01",
                            "title": "Distributed Systems Hour",
                            "url": "https://podcast.example.com/dsh?utm_source=pc",
                        },
                        {"uuid": None, "title": None},
                        "non-dict-podcast",
                    ]
                },
            )
        if request.url.path == "/user/episode/in_progress":
            pc_attempts["in_progress"] = pc_attempts.get("in_progress", 0) + 1
            if pc_attempts["in_progress"] == 1:
                return httpx.Response(429, headers={"Retry-After": "inf"})
            return httpx.Response(200, json=episodes_payload)
        if request.url.path == "/user/episode/starred":
            return httpx.Response(
                200,
                json={
                    "episodes": [
                        {
                            "uuid": "ep-star-01",
                            "podcastUuid": "pod-01",
                            "title": "Starred Consensus Episode",
                            "playingStatus": 2,
                            "playedUpTo": None,
                            "url": "javascript:alert(1)",
                        },
                        {
                            "uuid": "ep-bad-num",
                            "podcastUuid": "pod-01",
                            "title": "Bad Numeric Status",
                            "playingStatus": 99,
                        },
                    ]
                },
            )
        if request.url.path == "/user/episode/history":
            return httpx.Response(200, json={"episodes": []})
        return httpx.Response(404)

    return httpx.MockTransport(_handler)


async def _assert_pocketcasts_readonly_ingest(state_store: OperationalStatePort) -> None:
    recorded_sleeps: list[int] = []

    async def _record_sleep(ms: int) -> None:
        recorded_sleeps.append(ms)

    pc_attempts: dict[str, int] = {}
    vault = _HermeticVaultProvider({"env://POCKETCASTS_BEARER_REF": "pc-session-val-01"})
    assert vault.recorded_uris() == ("env://POCKETCASTS_BEARER_REF",)

    async with httpx.AsyncClient(
        transport=_build_pocketcasts_mock_transport(pc_attempts)
    ) as pc_http:
        pc_cfg = PocketCastsConnectorConfig.from_unclamped(
            credential_ref=parse_credential_vault_uri("env://POCKETCASTS_BEARER_REF"),
            timeout_sec=0,
            item_limit=25,
            base_backoff_ms=10,
        )
        assert pc_cfg.timeout_sec == 1
        assert pc_cfg.base_backoff_ms == 100

        pc_conn = PocketCastsVerticalConnector(
            pc_cfg,
            state_store=state_store,
            secret_provider=vault,
            http_client=pc_http,
            sleep_ms_fn=_record_sleep,
        )
        assert pc_conn.connector_id == "pocketcasts"
        assert isinstance(pc_conn, ConnectorPort)
        assert all(s.posture_rank == 0 for s in pc_conn.capability_specs())
        _ = build_posture_scoped_toolset(
            pc_conn.bind_capabilities(),
            session_ceiling=MutationPosture.READ_ONLY,
        )

        report = await pc_conn.ingest_with_quarantine(limit=25)
        assert recorded_sleeps == [100]
        assert len(report.validated_envelopes) == 1
        assert len(report.quarantined_items) == 1
        ep_rec = PocketCastsEpisodeRecord.from_core_event(report.validated_envelopes[0].core_event)
        assert ep_rec.episode_url == "https://podcast.example.com/ep/1"
        assert await pc_conn.ingest_batch(limit=25) == ()

        starred_report = await pc_conn.ingest_with_quarantine(
            limit=25,
            filter_mode=PocketCastsEpisodeFilter.STARRED,
        )
        assert len(starred_report.validated_envelopes) == 1
        assert len(starred_report.quarantined_items) == 1

        pc_bound = {b.spec.name: b.handler for b in pc_conn.bind_capabilities()}
        subs = await _invoke_async_bound(
            pc_bound["pocketcasts_list_subscriptions"],
            dict,
            limit=10,
        )
        eps = await _invoke_async_bound(
            pc_bound["pocketcasts_list_episodes"],
            dict,
            filter_mode=PocketCastsEpisodeFilter.IN_PROGRESS,
            limit=10,
        )
        hist = await _invoke_async_bound(
            pc_bound["pocketcasts_list_episodes"],
            dict,
            filter_mode=PocketCastsEpisodeFilter.HISTORY,
            limit=10,
        )
        assert subs["count"] == 1
        assert eps["count"] == 1
        assert hist["count"] == 0


async def test_feed_xxe_ssrf_and_pocketcasts_readonly_ingest(tmp_path: Path) -> None:
    """FeedVerticalConnector blocks XXE/SSRF/oversize and PocketCasts isolates drift."""
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "vertical_state.db"))
    xxe_payload = (
        b'<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
        b"<rss><channel></channel></rss>"
    )
    with pytest.raises(ValueError, match="DOCTYPE"):
        parse_feed_payload(xxe_payload, feed_url="https://blog.example.com/rss.xml")

    for forbidden_url in (
        "http://127.0.0.1/feed.xml",
        "http://10.1.2.3/feed.xml",
        "http://169.254.169.254/latest/meta-data",
        "http://localhost/feed.xml",
        "http://0x7f000001/feed.xml",
        "http://[::ffff:127.0.0.1]/feed.xml",
        "http://[2002:7f00:0001::1]/feed.xml",
    ):
        with pytest.raises(ValueError, match=r"non-global|non-public|Refusing|obfuscated"):
            await validate_public_feed_url(forbidden_url, require_resolvable_dns=False)

    assert (
        await validate_public_feed_url(
            "https://93.184.216.34/feed.xml",
            require_resolvable_dns=False,
        )
        == "https://93.184.216.34/feed.xml"
    )

    poll_counts: dict[str, int] = {}
    async with httpx.AsyncClient(transport=_build_feed_mock_transport(poll_counts)) as feed_http:
        feed_cfg = FeedConnectorConfig.from_unclamped(
            feed_urls=(
                "https://feeds.example.com/rss.xml?utm_medium=feed",
                "https://feeds.example.com/atom.xml",
                "https://feeds.example.com/feed.json",
            ),
            timeout_sec=99,
            item_limit_per_feed=500,
        )
        feed_conn = FeedVerticalConnector(feed_cfg, state_store=state_store, http_client=feed_http)
        assert feed_conn.connector_id == "feeds"
        assert isinstance(feed_conn, ConnectorPort)
        assert all(s.posture == MutationPosture.READ_ONLY for s in feed_conn.capability_specs())

        first_batch = await feed_conn.ingest_batch(limit=20)
        assert len(first_batch) == 3
        by_fmt = {
            FeedEntryCoreRecord.from_core_event(e.core_event).feed_format: (
                FeedEntryCoreRecord.from_core_event(e.core_event)
            )
            for e in first_batch
        }
        assert (
            by_fmt[FeedFormatKind.RSS_20].item_url == "https://blog.example.com/posts/rust-advisory"
        )
        assert by_fmt[FeedFormatKind.ATOM_10].item_url == "https://notes.example.com/ring-buffers"
        assert "None" not in by_fmt[FeedFormatKind.JSON_FEED_11].summary

        assert await feed_conn.ingest_batch(limit=20) == ()
        assert poll_counts["rss"] == 2

    await _assert_pocketcasts_readonly_ingest(state_store)


async def test_feed_plane_b_tools_redirect_ssrf_and_stream_byte_cap(tmp_path: Path) -> None:
    """FeedVerticalConnector Plane B lookup tools, redirect guards, and 512 KiB cap hold."""
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "feed_caps.db"))
    poll_counts: dict[str, int] = {}
    async with httpx.AsyncClient(transport=_build_feed_mock_transport(poll_counts)) as feed_http:
        feed_conn = FeedVerticalConnector(
            FeedConnectorConfig.from_unclamped(
                feed_urls=(
                    "https://feeds.example.com/hop-to-atom",
                    "https://feeds.example.com/feed.json",
                ),
            ),
            state_store=state_store,
            http_client=feed_http,
        )
        _ = build_posture_scoped_toolset(
            feed_conn.bind_capabilities(),
            session_ceiling=MutationPosture.READ_ONLY,
        )
        bound = {b.spec.name: b.handler for b in feed_conn.bind_capabilities()}
        fetched = await _invoke_async_bound(
            bound["feeds_fetch_items"],
            FeedLookupResult,
            feed_url="https://feeds.example.com/feed.json",
            limit=10,
        )
        assert fetched.count == 1
        searched = await _invoke_async_bound(
            bound["feeds_search_items"],
            FeedLookupResult,
            query="ring buffers",
            limit=10,
        )
        assert searched.count == 1

        for bad_path, pattern in (
            ("redirect-to-loopback", r"non-global|Refusing"),
            ("redirect-empty", r"omitted Location"),
            ("redirect-loop", r"Exceeded maximum redirect hops"),
        ):
            bad_conn = FeedVerticalConnector(
                FeedConnectorConfig.from_unclamped(
                    feed_urls=(f"https://feeds.example.com/{bad_path}",),
                ),
                state_store=state_store,
                http_client=feed_http,
            )
            with pytest.raises(ValueError, match=pattern):
                await bad_conn.ingest_batch(limit=5)

        huge_conn = FeedVerticalConnector(
            FeedConnectorConfig.from_unclamped(
                feed_urls=("https://feeds.example.com/oversized.xml",),
            ),
            state_store=state_store,
            http_client=feed_http,
        )
        with pytest.raises(BudgetExceededError):
            await huge_conn.ingest_batch(limit=5)


def test_feed_parser_bom_timestamps_rdf_and_malformed_inputs() -> None:
    """Feed parser handles UTF-16 BOM, RFC-2822 dates, RDF items, and rejects malformed feeds."""
    with pytest.raises(ValueError, match="NUL"):
        assert_xml_free_of_doctype_and_entities("<rss>\x00</rss>")

    rdf_utf16 = codecs.BOM_UTF16_LE + (
        "<rdf><item><title>RDF Item</title>"
        "<pubDate>Wed, 16 Dec 2026 05:00:00 GMT</pubDate></item>"
        "<item><description>Missing guid and title skipped</description></item></rdf>"
    ).encode("utf-16-le")
    rdf_items = parse_feed_payload(rdf_utf16, feed_url="https://feeds.example.com/rdf.xml")
    assert len(rdf_items) == 1
    assert rdf_items[0].published_at == "2026-12-16T05:00:00.000Z"

    atom_fallback = (
        b"<feed><entry><id>e1</id>"
        b"<link rel='enclosure' href='javascript:void(0)'/>"
        b"<link rel='related'>https://notes.example.com/rel</link>"
        b"<updated>not-a-valid-date</updated></entry></feed>"
    )
    atom_items = parse_feed_payload(atom_fallback, feed_url="https://notes.example.com/atom.xml")
    assert len(atom_items) == 1
    assert atom_items[0].item_url == "https://notes.example.com/atom.xml"

    for invalid_payload in (
        b"<rss><channel><unclosed>",
        b"<html><body>not a feed</body></html>",
        b"{malformed json",
        b'["not-an-object"]',
        b'{"version": "1.1"}',
    ):
        with pytest.raises(ValueError):
            parse_feed_payload(invalid_payload, feed_url="https://feeds.example.com/bad")

    jf_items = parse_feed_payload(
        b'{"items": ["skip-str", {"id": "ok-1", "title": "Valid"}]}',
        feed_url="https://feeds.example.com/jf.json",
        item_limit=1,
    )
    assert len(jf_items) == 1


async def test_dns_loop_getaddrinfo_ssrf_and_pocketcasts_error_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Async getaddrinfo blocks DNS rebinding/failures and PocketCasts enforces caps/retries."""
    loop = asyncio.get_running_loop()
    dns_mode = {"state": "private"}

    async def _fake_getaddrinfo(
        host: str | bytes | None,
        port: str | int | None,
        *,
        family: int = 0,
        type: int = 0,
        proto: int = 0,
        flags: int = 0,
    ) -> list[
        tuple[
            socket.AddressFamily,
            socket.SocketKind,
            int,
            str,
            tuple[str, int] | tuple[str, int, int, int],
        ]
    ]:
        _ = (host, port, family, type, proto, flags)
        if dns_mode["state"] == "oserror":
            raise socket.gaierror("nxdomain")
        if dns_mode["state"] == "empty":
            return []
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.42", 443))]

    monkeypatch.setattr(loop, "getaddrinfo", _fake_getaddrinfo)
    with pytest.raises(ValueError, match="non-global"):
        await validate_public_feed_url("https://rebind.example.com/feed.xml")
    dns_mode["state"] = "empty"
    with pytest.raises(ValueError, match="zero addresses"):
        await validate_public_feed_url("https://empty.example.com/feed.xml")
    dns_mode["state"] = "oserror"
    with pytest.raises(ValueError, match="DNS resolution failed"):
        await validate_public_feed_url("https://nx.example.com/feed.xml")

    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "pc_https.db"))
    vault = _HermeticVaultProvider({"env://POCKETCASTS_BEARER_REF": "pc-session-val-02"})
    insecure_cfg = PocketCastsConnectorConfig(
        credential_ref=parse_credential_vault_uri("env://POCKETCASTS_BEARER_REF"),
        base_url="http://api.pocketcasts.com",
    )
    pc_conn = PocketCastsVerticalConnector(
        insecure_cfg,
        state_store=state_store,
        secret_provider=vault,
    )
    with pytest.raises(ValueError, match="https://"):
        await pc_conn.ingest_batch(limit=5)

    await _assert_pocketcasts_retry_exhaustion_and_byte_cap(state_store, vault)


async def _assert_pocketcasts_retry_exhaustion_and_byte_cap(
    state_store: OperationalStatePort,
    vault: _HermeticVaultProvider,
) -> None:
    mode = {"kind": "503"}

    def _err_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        if mode["kind"] == "503":
            return httpx.Response(503, headers={"Retry-After": "not-a-number"})
        if mode["kind"] == "oversize":
            return httpx.Response(200, content=b"{" + (b"x" * 60_000))
        return httpx.Response(200, content=b"[1, 2, 3]")

    async def _noop_sleep(ms: int) -> None:
        assert ms >= 100

    async with httpx.AsyncClient(transport=httpx.MockTransport(_err_handler)) as err_http:
        pc_conn = PocketCastsVerticalConnector(
            PocketCastsConnectorConfig(
                credential_ref=parse_credential_vault_uri("env://POCKETCASTS_BEARER_REF"),
                max_response_bytes=4_096,
            ),
            state_store=state_store,
            secret_provider=vault,
            http_client=err_http,
            sleep_ms_fn=_noop_sleep,
        )
        with pytest.raises(RuntimeError, match="exhausted retries"):
            await pc_conn.ingest_batch(limit=5)
        mode["kind"] = "oversize"
        with pytest.raises(BudgetExceededError):
            await pc_conn.ingest_batch(limit=5)
        mode["kind"] = "list_root"
        with pytest.raises(ValueError, match="Expected JSON object"):
            await pc_conn.ingest_batch(limit=5)


def _assert_inv010_rfc9110_retry_after_cases() -> None:
    assert compute_pocketcasts_retry_delay_ms("9" * 6_000, attempt=1, base_backoff_ms=250) == 60_000
    assert compute_pocketcasts_retry_delay_ms("0" * 6_000, attempt=1, base_backoff_ms=250) == 100
    assert (
        compute_pocketcasts_retry_delay_ms(("0" * 5_000) + "7", attempt=1, base_backoff_ms=250)
        == 7_000
    )
    assert compute_pocketcasts_retry_delay_ms(" 15 ", attempt=1, base_backoff_ms=250) == 15_000
    for non_rfc_token in ("1_0", "nan", "Infinity", "inf", "+inf", "-inf", "-5", "1.5", "\u0662"):
        assert (
            compute_pocketcasts_retry_delay_ms(non_rfc_token, attempt=2, base_backoff_ms=250) == 500
        )


async def test_inv010_pocketcasts_rfc9110_retry_after_and_staged_watermarks(
    tmp_path: Path,
) -> None:
    """Retry-After enforces RFC 9110 digits and ingest stages CAS commits after full batch."""
    _assert_inv010_rfc9110_retry_after_cases()

    base_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "pc_staged.db"))
    counters: dict[str, int] = {"fail_on_get": 2}
    faulty_store = _FaultyWatermarkStore(base_store, counters)
    vault = _HermeticVaultProvider({"env://POCKETCASTS_BEARER_REF": "pc-session-val-03"})
    batch_payload = {
        "episodes": [
            {
                "uuid": "ep-stage-01",
                "podcastUuid": "pod-01",
                "title": "First Staged Episode",
                "playingStatus": "in_progress",
                "playedUpTo": 120,
            },
            {
                "uuid": "ep-stage-02",
                "podcastUuid": "pod-01",
                "title": "Second Staged Episode",
                "playingStatus": "in_progress",
                "playedUpTo": 240,
            },
        ]
    }

    def _batch_handler(request: httpx.Request) -> httpx.Response:
        _ = request
        return httpx.Response(200, json=batch_payload)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_batch_handler)) as pc_http:
        pc_conn = PocketCastsVerticalConnector(
            PocketCastsConnectorConfig(
                credential_ref=parse_credential_vault_uri("env://POCKETCASTS_BEARER_REF"),
            ),
            state_store=faulty_store,
            secret_provider=vault,
            http_client=pc_http,
        )
        with pytest.raises(OSError, match="simulated mid-batch state read failure"):
            await pc_conn.ingest_with_quarantine(limit=10)
        assert counters.get("puts", 0) == 0

        counters["fail_on_get"] = 0
        recovered = await pc_conn.ingest_with_quarantine(limit=10)
        assert len(recovered.validated_envelopes) == 2

        ep1_key = f"pc_ep_{compute_sha256_hex(b'ep-stage-01')[:24]}"
        existing_ep1 = base_store.get_state("meridian_pocketcasts_episode_watermarks", ep1_key)
        assert existing_ep1 is not None
        base_store.put_state_cas(
            "meridian_pocketcasts_episode_watermarks",
            ep1_key,
            b"{corrupt-watermark-json",
            expected_version=existing_ep1.version,
            updated_at_epoch_ms=1,
        )
        corrupt_recovery = await pc_conn.ingest_with_quarantine(limit=10)
        assert len(corrupt_recovery.validated_envelopes) == 1
        rehydrated = PocketCastsEpisodeRecord.from_core_event(
            corrupt_recovery.validated_envelopes[0].core_event
        )
        assert rehydrated.episode_uuid == "ep-stage-01"
        assert await pc_conn.ingest_batch(limit=10) == ()


@given(
    keyword=st.sampled_from(("DOCTYPE", "doctype", "DoCtYpE", "ENTITY", "entity", "eNtItY")),
    leading_ws=st.sampled_from(("", " ", "  ", "\t")),
    retry_header=st.sampled_from(
        (
            None,
            "",
            "bad",
            "1_0",
            "-inf",
            "inf",
            "+inf",
            "Infinity",
            "999999",
            "15",
            "-5",
            "0",
            "nan",
            "1.5",
        )
    ),
)
def test_hypothesis_xxe_declaration_rejection_and_retry_after_clamping(
    keyword: str,
    leading_ws: str,
    retry_header: str | None,
) -> None:
    """Property: any case/whitespace DOCTYPE or ENTITY fails and Retry-After clamps into bounds."""
    malicious_xml = f"<?xml version='1.0'?><!{leading_ws}{keyword} x 'y'><rss/>"
    with pytest.raises(ValueError):
        assert_xml_free_of_doctype_and_entities(malicious_xml)

    delay_ms = compute_pocketcasts_retry_delay_ms(retry_header, attempt=1, base_backoff_ms=250)
    assert 100 <= delay_ms <= 60_000
    expected_by_hdr: dict[str | None, int] = {"999999": 60_000, "15": 15_000, "0": 100}
    assert delay_ms == expected_by_hdr.get(retry_header, 250)


async def _assert_inv013_endpoint_path_guards(
    pc_http: httpx.AsyncClient,
    state_store: OperationalStatePort,
    vault: _HermeticVaultProvider,
    seen_paths: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prefixed_conn = PocketCastsVerticalConnector(
        PocketCastsConnectorConfig(
            credential_ref=parse_credential_vault_uri("env://POCKETCASTS_BEARER_REF"),
            base_url="https://api.pocketcasts.com/v1",
        ),
        state_store=state_store,
        secret_provider=vault,
        http_client=pc_http,
    )
    assert await prefixed_conn.ingest_batch(limit=5) == ()
    assert "/v1/user/episode/in_progress" in seen_paths

    pc_module = sys.modules["meridian.connectors.pocketcasts"]
    for bad_endpoint in (
        ".",
        "..",
        "/user/./in_progress",
        "/user/../escaped",
        "/../escaped",
        "/user/%2e/in_progress",
        "/user/%2E%2e/escaped",
        "/user/episode/in_progress?foo=1",
        "/user/episode/in_progress#frag",
        "/user\\episode\\in_progress",
    ):
        monkeypatch.setattr(
            pc_module,
            "_EPISODE_FILTER_ENDPOINTS",
            {PocketCastsEpisodeFilter.IN_PROGRESS: bad_endpoint},
        )
        with pytest.raises(ValueError):
            await prefixed_conn.ingest_batch(limit=5)


async def test_inv013_pocketcasts_quarantine_overflow_and_endpoint_path_guards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PocketCasts caps quarantined_items at 500 with overflow count and guards endpoint paths."""
    state_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "pc_inv013.db"))
    vault = _HermeticVaultProvider({"env://POCKETCASTS_BEARER_REF": "pc-session-inv013"})
    malformed_batch: list[dict[str, object]] = [
        {"uuid": None, "playingStatus": "UNMODELED_DRIFT"} for _ in range(507)
    ]
    valid_tail: list[dict[str, object]] = [
        {
            "uuid": "ep-after-overflow-01",
            "podcastUuid": "pod-01",
            "title": "First Valid After 507 Quarantined",
            "playingStatus": "in_progress",
            "playedUpTo": 60,
        },
        {
            "uuid": "ep-after-overflow-02",
            "podcastUuid": "pod-01",
            "title": "Second Valid After 507 Quarantined",
            "playingStatus": "in_progress",
            "playedUpTo": 120,
        },
    ]
    seen_paths: list[str] = []

    def _overflow_and_path_handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/user/episode/in_progress":
            return httpx.Response(200, json={"episodes": [*malformed_batch, *valid_tail]})
        return httpx.Response(200, json={"episodes": []})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_overflow_and_path_handler)
    ) as pc_http:
        overflow_conn = PocketCastsVerticalConnector(
            PocketCastsConnectorConfig(
                credential_ref=parse_credential_vault_uri("env://POCKETCASTS_BEARER_REF"),
            ),
            state_store=state_store,
            secret_provider=vault,
            http_client=pc_http,
        )
        report = await overflow_conn.ingest_with_quarantine(limit=25)
        assert isinstance(report, PocketCastsIngestBatchReport)
        assert len(report.validated_envelopes) == 2
        assert len(report.quarantined_items) == 500
        assert report.quarantined_overflow_count == 7

        await _assert_inv013_endpoint_path_guards(
            pc_http,
            state_store,
            vault,
            seen_paths,
            monkeypatch,
        )


_XXE_DOCTYPE_XML: bytes = (
    b'<?xml version="1.0"?><!DOCTYPE rss [<!ENTITY xxe "boom">]><rss><channel/></rss>'
)
_XXE_ENTITY_XML: bytes = b'<?xml version="1.0"?><!ENTITY solo "boom"><rss><channel/></rss>'


def _feed_wm_key(feed_url: str) -> str:
    return f"feed_{compute_sha256_hex(feed_url.encode('utf-8'))[:24]}"


def _dispatch_inv019_fault_route(path: str) -> httpx.Response:
    if path == "/dead-503.xml":
        return httpx.Response(503)
    if path == "/timeout-err.xml":
        raise httpx.ReadTimeout("simulated upstream read timeout")
    if path == "/transport-err.xml":
        raise httpx.ConnectError("simulated upstream connection refused")
    if path == "/malformed.xml":
        return httpx.Response(
            200,
            content=b"<rss><channel><unclosed>",
            headers={"Content-Type": "application/rss+xml"},
        )
    if path == "/malformed.json":
        return httpx.Response(
            200,
            content=b"{broken-json-feed",
            headers={"Content-Type": "application/feed+json"},
        )
    if path == "/xxe-doctype.xml":
        return httpx.Response(
            200,
            content=_XXE_DOCTYPE_XML,
            headers={"Content-Type": "application/rss+xml"},
        )
    if path == "/xxe-entity.xml":
        return httpx.Response(
            200,
            content=_XXE_ENTITY_XML,
            headers={"Content-Type": "application/rss+xml"},
        )
    special = _dispatch_feed_special_routes(path)
    return special if special is not None else httpx.Response(404)


def _build_inv019_feed_transport(route_state: dict[str, str]) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/rss.xml":
            if route_state.get("rss_mode") == "503":
                return httpx.Response(503)
            if request.headers.get("If-None-Match") == '"etag-rss-v1"':
                return httpx.Response(304)
            return httpx.Response(
                200,
                content=_RSS_SAMPLE_XML,
                headers={"Content-Type": "application/rss+xml", "ETag": '"etag-rss-v1"'},
            )
        if path == "/atom.xml":
            return httpx.Response(
                200,
                content=_ATOM_SAMPLE_XML,
                headers={"Content-Type": "application/atom+xml"},
            )
        return _dispatch_inv019_fault_route(path)

    return httpx.MockTransport(_handler)


async def _assert_inv019_partial_failure_and_watermarks(
    feed_http: httpx.AsyncClient,
    state_store: OperationalStatePort,
    route_state: dict[str, str],
) -> None:
    dead_url = "https://feeds.example.com/dead-404.xml"
    rss_url = "https://feeds.example.com/rss.xml"
    atom_url = "https://feeds.example.com/atom.xml"
    conn = FeedVerticalConnector(
        FeedConnectorConfig.from_unclamped(feed_urls=(dead_url, rss_url, atom_url)),
        state_store=state_store,
        http_client=feed_http,
    )
    report = await conn.ingest_with_quarantine(limit=25)
    assert isinstance(report, FeedIngestBatchReport)
    assert len(report.envelopes) == 2
    assert len(report.failed_feeds) == 1
    assert isinstance(report.failed_feeds[0], FeedPollFailure)
    assert report.failed_feeds[0].feed_url == dead_url
    assert "404" in report.failed_feeds[0].error_kind or "404" in report.failed_feeds[0].detail

    ns = "meridian_vertical_feed_watermarks"
    assert state_store.get_state(ns, _feed_wm_key(dead_url)) is None
    rss_wm = state_store.get_state(ns, _feed_wm_key(rss_url))
    atom_wm = state_store.get_state(ns, _feed_wm_key(atom_url))
    assert rss_wm is not None and rss_wm.version == 1
    assert atom_wm is not None and atom_wm.version == 1

    assert await conn.ingest_batch(limit=25) == ()
    route_state["rss_mode"] = "503"
    transient_rep = await conn.ingest_with_quarantine(limit=25)
    assert len(transient_rep.failed_feeds) == 2
    rss_after_fault = state_store.get_state(ns, _feed_wm_key(rss_url))
    assert rss_after_fault is not None and rss_after_fault.version == 1
    assert rss_after_fault.payload_bytes == rss_wm.payload_bytes
    route_state["rss_mode"] = "ok"


async def _assert_inv019_plane_b_and_fault_varieties(
    feed_http: httpx.AsyncClient,
    state_store: OperationalStatePort,
) -> None:
    conn = FeedVerticalConnector(
        FeedConnectorConfig.from_unclamped(
            feed_urls=(
                "https://feeds.example.com/dead-404.xml",
                "https://feeds.example.com/timeout-err.xml",
                "https://feeds.example.com/transport-err.xml",
                "https://feeds.example.com/oversized.xml",
                "https://feeds.example.com/malformed.xml",
                "https://feeds.example.com/malformed.json",
                "https://feeds.example.com/atom.xml",
            )
        ),
        state_store=state_store,
        http_client=feed_http,
    )
    rep = await conn.ingest_with_quarantine(limit=25)
    assert len(rep.envelopes) == 1
    assert len(rep.failed_feeds) == 6
    assert {f.error_kind for f in rep.failed_feeds} == {
        "http_404",
        "timeout_error",
        "transport_error",
        "response_size_exceeded",
        "feed_parse_error",
    }

    bound = {b.spec.name: b.handler for b in conn.bind_capabilities()}
    fetched = await _invoke_async_bound(bound["feeds_fetch_items"], FeedLookupResult, limit=10)
    assert fetched.count == 1
    assert len(fetched.failed_feeds) == 6
    searched = await _invoke_async_bound(
        bound["feeds_search_items"],
        FeedLookupResult,
        query="ring buffers",
        limit=10,
    )
    assert searched.count == 1
    assert len(searched.failed_feeds) == 6

    with pytest.raises(httpx.HTTPStatusError):
        await _invoke_async_bound(
            bound["feeds_fetch_items"],
            FeedLookupResult,
            feed_url="https://feeds.example.com/dead-404.xml",
            limit=5,
        )


async def _assert_inv019_fail_closed_and_security_airlocks(
    feed_http: httpx.AsyncClient,
    state_store: OperationalStatePort,
) -> None:
    dead_conn = FeedVerticalConnector(
        FeedConnectorConfig.from_unclamped(
            feed_urls=(
                "https://feeds.example.com/dead-404.xml",
                "https://feeds.example.com/dead-503.xml",
            )
        ),
        state_store=state_store,
        http_client=feed_http,
    )
    dead_bound = {b.spec.name: b.handler for b in dead_conn.bind_capabilities()}
    with pytest.raises(ValueError, match=r"dead-404\.xml.*dead-503\.xml"):
        await dead_conn.ingest_batch(limit=10)
    with pytest.raises(ValueError, match=r"dead-404\.xml.*dead-503\.xml"):
        await _invoke_async_bound(dead_bound["feeds_fetch_items"], FeedLookupResult, limit=10)
    with pytest.raises(ValueError, match=r"dead-404\.xml.*dead-503\.xml"):
        await _invoke_async_bound(
            dead_bound["feeds_search_items"],
            FeedLookupResult,
            query="kernel",
            limit=10,
        )

    single_dead = FeedVerticalConnector(
        FeedConnectorConfig.from_unclamped(feed_urls=("https://feeds.example.com/dead-404.xml",)),
        state_store=state_store,
        http_client=feed_http,
    )
    with pytest.raises(httpx.HTTPStatusError):
        await single_dead.ingest_with_quarantine(limit=5)

    for airlock_url, pattern in (
        ("http://127.0.0.1/feed.xml", r"non-global|Refusing"),
        ("https://feeds.example.com/redirect-to-loopback", r"non-global|Refusing"),
        ("https://feeds.example.com/xxe-doctype.xml", r"DOCTYPE"),
        ("https://feeds.example.com/xxe-entity.xml", r"ENTITY"),
    ):
        airlock_conn = FeedVerticalConnector(
            FeedConnectorConfig.from_unclamped(
                feed_urls=(airlock_url, "https://feeds.example.com/atom.xml")
            ),
            state_store=state_store,
            http_client=feed_http,
        )
        airlock_bound = {b.spec.name: b.handler for b in airlock_conn.bind_capabilities()}
        with pytest.raises(ValueError, match=pattern):
            await airlock_conn.ingest_with_quarantine(limit=10)
        with pytest.raises(ValueError, match=pattern):
            await _invoke_async_bound(
                airlock_bound["feeds_fetch_items"],
                FeedLookupResult,
                limit=10,
            )


async def test_inv019_multi_feed_fault_isolation_watermarks_and_security_airlocks(
    tmp_path: Path,
) -> None:
    """Multi-feed polls quarantine per-feed faults while preserving CAS watermarks & airlocks."""
    wm_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "inv019_wm.db"))
    variety_store = LocalSqliteStateStore(ContainedPath.from_parts(tmp_path, "inv019_var.db"))
    route_state: dict[str, str] = {"rss_mode": "ok"}
    async with httpx.AsyncClient(transport=_build_inv019_feed_transport(route_state)) as feed_http:
        await _assert_inv019_partial_failure_and_watermarks(feed_http, wm_store, route_state)
        await _assert_inv019_plane_b_and_fault_varieties(feed_http, variety_store)
        await _assert_inv019_fail_closed_and_security_airlocks(feed_http, variety_store)


_INV019_HYPOTHESIS_FEED_URLS: tuple[tuple[str, str], ...] = (
    ("https://feeds.example.com/rss.xml", "healthy"),
    ("https://feeds.example.com/atom.xml", "healthy"),
    ("https://feeds.example.com/dead-404.xml", "fault"),
    ("https://feeds.example.com/dead-503.xml", "fault"),
    ("https://feeds.example.com/transport-err.xml", "fault"),
    ("https://feeds.example.com/oversized.xml", "fault"),
    ("https://feeds.example.com/malformed.xml", "fault"),
    ("http://127.0.0.1/feed.xml", "airlock"),
    ("https://feeds.example.com/redirect-to-loopback", "airlock"),
    ("https://feeds.example.com/xxe-doctype.xml", "airlock"),
)


async def _run_inv019_property_trial(
    entries: tuple[tuple[str, str], ...],
    db_dir: Path,
) -> tuple[int, int]:
    urls = tuple(u for u, _kind in entries)
    kinds = tuple(k for _u, k in entries)
    store = LocalSqliteStateStore(ContainedPath.from_parts(db_dir, "prop_inv019.db"))
    async with httpx.AsyncClient(transport=_build_inv019_feed_transport({})) as feed_http:
        conn = FeedVerticalConnector(
            FeedConnectorConfig.from_unclamped(feed_urls=urls),
            state_store=store,
            http_client=feed_http,
        )
        bound = {b.spec.name: b.handler for b in conn.bind_capabilities()}
        if "airlock" in kinds:
            with pytest.raises(ValueError):
                await conn.ingest_with_quarantine(limit=25)
            with pytest.raises(ValueError):
                await _invoke_async_bound(bound["feeds_fetch_items"], FeedLookupResult, limit=25)
            return (-1, -1)
        if len(entries) == 1 and kinds[0] == "fault":
            with pytest.raises((httpx.HTTPError, BudgetExceededError, ValueError)):
                await conn.ingest_with_quarantine(limit=25)
            return (-1, -1)
        healthy_urls = [u for u, k in entries if k == "healthy"]
        fault_urls = [u for u, k in entries if k == "fault"]
        if not healthy_urls:
            with pytest.raises(ValueError):
                await conn.ingest_with_quarantine(limit=25)
            with pytest.raises(ValueError):
                await _invoke_async_bound(bound["feeds_fetch_items"], FeedLookupResult, limit=25)
            return (-1, -1)
        rep = await conn.ingest_with_quarantine(limit=25)
        assert [f.feed_url for f in rep.failed_feeds] == fault_urls
        fetched = await _invoke_async_bound(bound["feeds_fetch_items"], FeedLookupResult, limit=25)
        assert fetched.count == len(healthy_urls)
        assert [f.feed_url for f in fetched.failed_feeds] == fault_urls
        for f_url in fault_urls:
            assert store.get_state("meridian_vertical_feed_watermarks", _feed_wm_key(f_url)) is None
        return (len(rep.envelopes), len(rep.failed_feeds))


@given(
    entries=st.lists(
        st.sampled_from(_INV019_HYPOTHESIS_FEED_URLS),
        min_size=1,
        max_size=4,
        unique_by=lambda pair: pair[0],
    ).map(tuple),
)
def test_hypothesis_inv019_multi_feed_quarantine_vs_fail_closed_airlocks(
    entries: tuple[tuple[str, str], ...],
) -> None:
    """Property: multi-feed polls isolate non-airlock faults iff >=1 feed is healthy & multi-URL."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        env_count, fail_count = asyncio.run(
            _run_inv019_property_trial(entries, Path(tmp_dir).resolve())
        )
    has_airlock = any(kind == "airlock" for _url, kind in entries)
    healthy_total = sum(1 for _url, kind in entries if kind == "healthy")
    fault_total = sum(1 for _url, kind in entries if kind == "fault")
    if has_airlock or healthy_total == 0:
        assert (env_count, fail_count) == (-1, -1)
    else:
        assert (env_count, fail_count) == (healthy_total, fault_total)


class _BiblioTestIndex:
    """In-memory HybridIndexPort double for bibliographic ladder tests with LCOM4 == 1."""

    def __init__(self) -> None:
        self._rows: list[IndexedPassage] = []

    def upsert_passages(self, passages: Sequence[IndexedPassage]) -> int:
        self._rows.extend(passages)
        return len(passages)

    def search_hybrid(
        self,
        corpus_namespace: IdentifierStr,
        query_text: ShortText,
        *,
        query_embedding: EmbeddingVectorTuple = (),
        top_k: BoundedSearchTopK = 10,
        lexical_weight: FiniteFloat = 0.5,
    ) -> tuple[HybridSearchHit, ...]:
        _ = (query_text, query_embedding, lexical_weight)
        matched = [p for p in self._rows if p.corpus_namespace == corpus_namespace][:top_k]
        return tuple(
            HybridSearchHit(
                passage=p,
                lexical_score=1.0,
                vector_score=0.0,
                fused_score=1.0,
            )
            for p in matched
        )


def _dispatch_biblio_mock_route(
    request: httpx.Request,
    counters: dict[str, int],
) -> httpx.Response:
    host = request.url.host
    path = request.url.path
    counters[host] = counters.get(host, 0) + 1
    assert "scholar.google" not in host

    if path == "/works/10.1038/s41586-025-00001-1" and host == "api.crossref.org":
        assert "mailto=research@example.org" in str(request.url) or (
            "mailto:research@example.org" in request.headers.get("User-Agent", "")
        )
        return httpx.Response(
            200,
            json={
                "message": {
                    "DOI": "10.1038/s41586-025-00001-1",
                    "title": ["Quantum Error Mitigation at Scale"],
                    "author": [{"family": "Kandala", "given": "Abhinav"}],
                    "issued": {"date-parts": [[2025]]},
                    "container-title": ["Nature"],
                }
            },
        )
    if path == "/works/https://doi.org/10.1038/s41586-025-00001-1" and host == "api.openalex.org":
        return httpx.Response(
            200,
            json={
                "id": "https://openalex.org/W1",
                "doi": "https://doi.org/10.1038/s41586-025-00001-1",
                "display_name": "Quantum Error Mitigation at Scale",
                "publication_year": 2025,
                "authorships": [{"author": {"display_name": "Abhinav Kandala"}}],
                "best_oa_location": {
                    "is_oa": True,
                    "pdf_url": None,
                    "landing_page_url": "https://oa.example.org/papers/qem-2025.txt",
                },
                "abstract_inverted_index": {
                    "Zero-noise": [0],
                    "extrapolation": [1],
                    "reduces": [2],
                    "bias.": [3],
                },
            },
        )
    if host == "oa.example.org" and path == "/papers/qem-2025.txt":
        return httpx.Response(
            200,
            text='Full primary text: "zero-noise extrapolation suppresses hardware bias by 10x".',
            headers={"Content-Type": "text/plain; charset=utf-8"},
        )
    return _dispatch_biblio_secondary_routes(request, counters)


def _dispatch_biblio_secondary_routes(
    request: httpx.Request,
    counters: dict[str, int],
) -> httpx.Response:
    host = request.url.host
    path = request.url.path
    if "10.1126/science.paywalled24" in path:
        if host == "api.crossref.org":
            if counters.get("rate_limit_once", 0) == 0:
                counters["rate_limit_once"] = 1
                return httpx.Response(429, headers={"Retry-After": "1"})
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1126/science.paywalled24",
                        "title": ["Topological Superconductivity in Nanowires"],
                        "author": [{"family": "Lutchyn", "given": "Roman"}],
                        "issued": {"date-parts": [[2024]]},
                        "abstract": (
                            "<jats:p>Official deposited abstract: "
                            '"Majorana zero modes exhibit quantized conductance".</jats:p>'
                        ),
                    }
                },
            )
        return httpx.Response(404)
    if "10.1109/metaonly.2024.99" in path:
        if host == "api.crossref.org":
            return httpx.Response(
                200,
                json={
                    "message": {
                        "DOI": "10.1109/metaonly.2024.99",
                        "title": ["Paywalled Register-Transfer Verification"],
                        "author": [{"family": "Pnueli", "given": "Amir"}],
                        "issued": {"date-parts": [[2024]]},
                    }
                },
            )
        return httpx.Response(404)
    return _dispatch_biblio_arxiv_and_openalex_routes(request)


def _dispatch_biblio_arxiv_and_openalex_routes(request: httpx.Request) -> httpx.Response:
    host = request.url.host
    path = request.url.path
    query_str = str(request.url.query)
    if host == "export.arxiv.org" and ("2401.99999" in query_str or "search_query=" in query_str):
        return httpx.Response(
            200,
            content=(
                b'<?xml version="1.0" encoding="UTF-8"?>'
                b"<feed xmlns='http://www.w3.org/2005/Atom'>"
                b"<entry><id>http://arxiv.org/abs/2401.99999v1</id>"
                b"<title>Verifiable Deductive SMT Kernels</title>"
                b"<summary>arXiv official abstract text for deductive SMT kernels.</summary>"
                b"<published>2024-01-15T00:00:00Z</published>"
                b"<link title='html' href='https://oa.example.org/arxiv/2401.99999.html'/>"
                b"<author><name>Leonardo de Moura</name></author></entry></feed>"
            ),
            headers={"Content-Type": "application/atom+xml"},
        )
    if host == "oa.example.org" and path == "/arxiv/2401.99999.html":
        return httpx.Response(
            200,
            text=(
                "<html><body><h1>SMT Kernels</h1>"
                "<p>Verified full-text HTML body for SMT.</p></body></html>"
            ),
            headers={"Content-Type": "text/html; charset=utf-8"},
        )
    if host == "export.arxiv.org" and "9999.00001" in query_str:
        return httpx.Response(
            200,
            content=b'<!DOCTYPE feed [<!ENTITY xxe "boom">]><feed/>',
            headers={"Content-Type": "application/atom+xml"},
        )
    if host == "api.openalex.org" and "search=" in query_str:
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W_REAL",
                        "doi": "https://doi.org/10.1038/nature14539",
                        "display_name": "Deep Learning",
                        "publication_year": 2015,
                        "ids": {
                            "pmid": "https://pubmed.ncbi.nlm.nih.gov/26017442",
                            "pmcid": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC999111",
                        },
                        "primary_location": {"source": {"display_name": "Nature"}},
                        "open_access": {"oa_url": "https://oa.example.org/papers/binary.pdf"},
                        "authorships": [
                            {"author": {"display_name": "Yann LeCun"}},
                            {"author": {"display_name": "Yoshua Bengio"}},
                            {"author": {"display_name": "Geoffrey Hinton"}},
                        ],
                    }
                ]
            },
        )
    return _dispatch_biblio_pubmed_and_search_routes(request)


def _dispatch_biblio_pubmed_and_search_routes(request: httpx.Request) -> httpx.Response:
    host = request.url.host
    path = request.url.path
    query_str = str(request.url.query)
    if host == "oa.example.org" and path == "/papers/binary.pdf":
        return httpx.Response(
            200,
            content=b"%PDF-1.7 binary payload falls back cleanly",
            headers={"Content-Type": "application/pdf"},
        )
    if host == "api.crossref.org" and "query.bibliographic=" in query_str:
        return httpx.Response(
            200,
            json={
                "message": {
                    "items": [
                        {
                            "DOI": "10.1038/nature14539",
                            "title": ["Deep Learning"],
                            "author": [{"family": "LeCun", "given": "Yann"}],
                            "issued": {"date-parts": [["2015"]]},
                            "container-title": ["Nature"],
                        }
                    ]
                }
            },
        )
    if host == "eutils.ncbi.nlm.nih.gov" and path.endswith("/esearch.fcgi"):
        return httpx.Response(200, json={"esearchresult": {"idlist": ["38001234"]}})
    if host == "eutils.ncbi.nlm.nih.gov" and "db=pubmed" in query_str:
        return httpx.Response(
            200,
            content=(
                b'<?xml version="1.0"?>'
                b"<PubmedArticleSet><PubmedArticle><MedlineCitation>"
                b"<Article><Journal><JournalIssue><PubDate><Year>2024</Year></PubDate>"
                b"</JournalIssue><Title>Cell</Title></Journal>"
                b"<ArticleTitle>CRISPR Epigenome Editing Fidelity</ArticleTitle>"
                b"<Abstract><AbstractText>Official PubMed abstract prose.</AbstractText></Abstract>"
                b"<AuthorList><Author><LastName>Doudna</LastName><ForeName>Jennifer</ForeName>"
                b"</Author></AuthorList></Article></MedlineCitation>"
                b"<PubmedData><ArticleIdList>"
                b"<ArticleId IdType='pubmed'>38001234</ArticleId>"
                b"<ArticleId IdType='pmc'>PMC999111</ArticleId>"
                b"<ArticleId IdType='doi'>10.1016/j.cell.2024.01.001</ArticleId>"
                b"</ArticleIdList></PubmedData></PubmedArticle></PubmedArticleSet>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    if host == "eutils.ncbi.nlm.nih.gov" and "db=pmc" in query_str:
        return httpx.Response(
            200,
            content=(
                b'<?xml version="1.0"?>'
                b"<pmc-articleset><article><body><p>"
                b'PMC open-access full text: "epigenome editing achieves 99.4% target specificity".'
                b"</p></body></article></pmc-articleset>"
            ),
            headers={"Content-Type": "application/xml"},
        )
    return httpx.Response(404)


async def _assert_biblio_airlocks_and_plane_b(
    conn: BibliographicRegistryConnector,
    lake: LocalCasArtifactLake,
    index: _BiblioTestIndex,
) -> None:
    assert isinstance(conn, ConnectorPort)
    assert isinstance(conn, UpstreamCitationVerifierPort)
    assert conn.connector_id == "bibliographic"
    specs = conn.capability_specs()
    assert {s.name for s in specs} == {"bibliographic_lookup_work", "bibliographic_search_works"}
    assert all(s.posture == MutationPosture.READ_ONLY and s.posture_rank == 0 for s in specs)
    assert await conn.ingest_batch(limit=10) == ()
    _ = build_posture_scoped_toolset(
        conn.bind_capabilities(),
        session_ceiling=MutationPosture.READ_ONLY,
        timeout_sec=15,
    )

    bound = {b.spec.name: b.handler for b in conn.bind_capabilities()}
    arxiv_lookup = await _invoke_async_bound(
        bound["bibliographic_lookup_work"],
        BibliographicLookupResult,
        identifier="arXiv:2401.99999",
    )
    assert arxiv_lookup.count >= 1
    assert arxiv_lookup.works[0].arxiv_id == "2401.99999"

    doi_lookup = await _invoke_async_bound(
        bound["bibliographic_lookup_work"],
        BibliographicLookupResult,
        identifier="https://doi.org/10.1038/s41586-025-00001-1",
    )
    assert doi_lookup.count >= 1
    pmid_lookup = await _invoke_async_bound(
        bound["bibliographic_lookup_work"],
        BibliographicLookupResult,
        identifier="PMID: 38001234",
    )
    assert pmid_lookup.count == 1
    assert pmid_lookup.works[0].pmcid == "PMC999111"
    free_lookup = await _invoke_async_bound(
        bound["bibliographic_lookup_work"],
        BibliographicLookupResult,
        identifier="Deep Learning",
    )
    assert free_lookup.count >= 1
    search_out = await _invoke_async_bound(
        bound["bibliographic_search_works"],
        BibliographicLookupResult,
        query="Deep Learning",
        limit=10,
    )
    assert search_out.count >= 2

    with pytest.raises(ValueError, match=r"DOCTYPE|ENTITY"):
        await conn.verify_citations(
            (
                ExternalCitationRef(
                    ref_id="ref-xxe",
                    raw_citation_text="arXiv:9999.00001",
                    arxiv_id="9999.00001",
                ),
            ),
            lake,
            index,
        )

    zero_hop_ref = ExternalCitationRef(
        ref_id="ref-zero-hop",
        raw_citation_text="10.1038/s41586-025-00001-1",
        doi="10.1038/s41586-025-00001-1",
    )
    zero_out, zero_recs, zero_psgs = await conn.verify_citations(
        (zero_hop_ref,),
        lake,
        index,
        max_hop_depth=0,
    )
    assert zero_out == (zero_hop_ref,)
    assert zero_recs == () and zero_psgs == ()


async def test_inv_bib_001_002_bibliographic_registry_three_tier_ladder_and_airlocks(
    tmp_path: Path,
) -> None:
    """BibliographicRegistryConnector enforces READ_ONLY airlocks and the 3-tier ladder."""
    assert (
        reconstruct_openalex_abstract({"Quantum": [0], "mitigation": [1]}) == "Quantum mitigation"
    )
    assert compute_title_similarity_bps("Quantum Error Mitigation", "Quantum Error Mitigation") == (
        10_000
    )
    assert count_author_surname_overlap(("A. Kandala",), ("Abhinav Kandala",)) == 1

    with pytest.raises(ValueError):
        BibliographicConnectorConfig(
            crossref_base_url="https://scholar.google.com",
        )

    counters: dict[str, int] = {}
    slept_ms: list[int] = []

    async def _record_sleep(ms: int) -> None:
        slept_ms.append(ms)

    lake = LocalCasArtifactLake(ContainedPath.from_parts(tmp_path, "bib_lake"))
    index = _BiblioTestIndex()
    cfg = BibliographicConnectorConfig.from_unclamped(
        polite_mailto="research@example.org",
        timeout_sec=12,
        base_backoff_ms=200,
    )
    transport = httpx.MockTransport(lambda req: _dispatch_biblio_mock_route(req, counters))
    async with httpx.AsyncClient(transport=transport) as mock_http:
        conn = BibliographicRegistryConnector(
            cfg,
            http_client=mock_http,
            sleep_ms_fn=_record_sleep,
        )
        await _assert_biblio_airlocks_and_plane_b(conn, lake, index)

        refs = (
            ExternalCitationRef(
                ref_id="tier1-oa",
                raw_citation_text="Kandala (2023) Quantum Error Mitigation at Scale",
                doi="10.1038/s41586-025-00001-1",
                attributed_authors=("Kandala",),
                published_year=2023,
            ),
            ExternalCitationRef(
                ref_id="tier2-abs",
                raw_citation_text="Lutchyn (2024) Topological Superconductivity in Nanowires",
                doi="10.1126/science.paywalled24",
                attributed_authors=("Lutchyn",),
                published_year=2024,
            ),
            ExternalCitationRef(
                ref_id="tier3-meta",
                raw_citation_text="Pnueli (2024) Paywalled Register-Transfer Verification",
                doi="10.1109/metaonly.2024.99",
                attributed_authors=("Pnueli",),
                published_year=2024,
            ),
            ExternalCitationRef(
                ref_id="tier1-pmc-xml",
                raw_citation_text="Doudna (2024) CRISPR Epigenome Editing Fidelity PMID:38001234",
                attributed_authors=("Doudna, Jennifer",),
                published_year=2024,
            ),
            ExternalCitationRef(
                ref_id="tier1-arxiv-html",
                raw_citation_text=(
                    "de Moura (2024) Verifiable Deductive SMT Kernels arXiv:2401.99999"
                ),
                arxiv_id="2401.99999",
                attributed_authors=("de Moura",),
                published_year=2024,
            ),
            ExternalCitationRef(
                ref_id="tier3-chimera",
                raw_citation_text=(
                    "LeCun, Bengio, Hinton (2015), Autonomous Hyperdimensional Compiler Fusion, "
                    "Nature."
                ),
                attributed_authors=("LeCun", "Bengio", "Hinton"),
                published_year=2015,
                venue="Nature",
            ),
        )
        resolved, receipts, passages = await conn.verify_citations(refs, lake, index)
        by_id = {r.ref_id: r for r in resolved}
        assert by_id["tier1-oa"].status == UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT
        assert by_id["tier1-oa"].resolved_artifact_uri is not None
        assert by_id["tier1-pmc-xml"].status == UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT
        assert by_id["tier1-arxiv-html"].status == UpstreamCitationStatus.VERIFIED_PRIMARY_TEXT
        assert by_id["tier2-abs"].status == UpstreamCitationStatus.VERIFIED_ABSTRACT_ONLY
        assert by_id["tier2-abs"].resolved_artifact_uri is not None
        assert by_id["tier3-meta"].status == UpstreamCitationStatus.VERIFIED_METADATA_ONLY
        assert by_id["tier3-meta"].resolved_artifact_uri is None
        assert by_id["tier3-chimera"].status == UpstreamCitationStatus.PHANTOM_OR_MISQUOTED
        assert len(receipts) == 4
        assert len(passages) >= 4
        assert slept_ms == [1_000]
