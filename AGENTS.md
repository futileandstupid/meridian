# `meridian` — Statutory Workspace Instructions

## Role & Topological Dependencies
`futileandstupid/meridian` depends downward on `jezz@v0.9.3`, `bedrock@v0.1.0`, `alloy@v0.1.0`, `augur@v0.1.0`, and `conduit@v0.1.0` under **Permit-and-Contract Engineering (`PCE`)** and **Jezz Software Building Code (`JBC` Edition 1.3)**:
- Zero hardcoded filesystem paths (`JBC-SEC-006`), personal feed subscriptions, PocketCasts tokens, or Capacities space IDs (`JBC-SEC-002`). All paths derive from `ContainedPath` anchors; all credentials resolve via `CredentialVaultUriRef` (`pass://`, `keychain://`, `op://`, `env://`).
- Vertical connectors (`FeedVerticalConnector`, `PocketCastsVerticalConnector`) enforce strictly `MutationPosture.READ_ONLY` (`rank == 0`, proved via `admits_vertical_readonly_rank`), implement `augur.domain.ConnectorPort` with `0` upstream edits to `augur` or `bedrock` (`INV-STG5-003`), reject XML `<!DOCTYPE` / `<!ENTITY` declarations prior to parsing, and stream HTTP bodies under a `512 KiB` cap with global-IP SSRF checks.
- Every `DomainResearchProfile` enforces least-privilege toolset binding (`INV-STG5-001`): undeclared connector IDs and undeclared capability names are unreachable in Monty `CodeMode` and stdio MCP sessions.

## Compartment Topology (`src/meridian/`)
- `meridian/domain` — Frozen Pydantic v2 profile/rubric/domain-output schemas and Z3-proved posture/limit/timeout/backoff kernels.
- `meridian/connectors` — `FeedVerticalConnector` (RSS/Atom/JSONFeed) and `PocketCastsVerticalConnector` (`READ_ONLY`).
- `meridian/profiles` — Least-privilege capability binder, domain rubric verifier, and `software_advisory`, `personal_synthesis`, and `media_feeds` profiles.
- `meridian/gateway` — `meridian` CLI (`list-profiles`, `run-profile`, `ingest-vertical`, `mcp`, `seal`), stdio MCP server, and transactional workspace sealer.
