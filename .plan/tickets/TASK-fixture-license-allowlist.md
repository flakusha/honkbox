<!-- SPDX-License-Identifier: AGPL-3.0-or-later-->
<!-- SPDX-FileCopyrightText: 2026 honkbox contributors (formerly sd-rip)-->

# TASK: Fixture-licence allowlist and per-fixture licence record

<!-- markdownlint-disable MD013 MD034 -->

Status: proposed
Priority: P1
Epic: epic-model-feedback
Owner: unassigned
Acceptance: every validation fixture carries a source URL, licence id and attribution, an allowlist file names the admitted licence ids, and NC or research-only sources are refused by the gate that already exists.
Verification: `cargo test --locked -p honkbox-server --bin honkbox fixtures`, `bun run test:server`, `bun run deny`
Links: `.tmp/research/procedural-modeling-synthesis-2026-12-13.md` (T7, gate precondition), `.tmp/research/procedural-modeling-existing-solutions-and-plugins-2026-12-13.md` (§8(a) #5), `.tmp/intercom/RECONCILE-ticket-candidates-2026-12-13.md` (C26), `.plan/tickets/TASK-cc0-pack-fetch.md` (done — sha + licence rows), `.plan/tickets/TASK-model-license-registry.md` (done), `.plan/tickets/TASK-nc-weight-gate.md` (done)
Resources: the fixture directory itself; no network

## Context

`[FACT]` The processing corpus that every G0–G5 item depends on does not exist, and its first precondition is a
licence allowlist. `[FACT]` `TASK-cc0-pack-fetch.md` already records sha + licence rows for shipped assets; this
ticket is the same discipline for **test fixtures**. `[UNKNOWN]` Which sources are admitted is OD-16 — the
mechanism ships, the list does not, until that is answered.

## Change

- An allowlist file names the admitted licence ids.
- Each fixture's record carries source URL, licence id and attribution.
- NC / research-only sources are refused by the same gate `TASK-nc-weight-gate` already uses.
- Poly Haven's API ToS (unique `Referer`, attribution, no scraping) is recorded as a **use** constraint, not a
  licence.

## Acceptance criteria

- [ ] The allowlist file exists and every fixture's record carries source URL, licence and attribution.
- [ ] An NC or research-only fixture is refused by the existing gate, asserted by one fixture.
- [ ] The admitted **source list** is not invented here: the ticket records OD-16's answer or stays unpopulated.
- [ ] Poly Haven's API ToS obligations are recorded as use constraints, separate from the CC0 asset licence.
- [ ] No fixture is committed without its record.

## Non-goals

- No corpus contents (that is the deferred corpus ticket), no in-tree depth/normal weights, no Blender demo files
  (`[UNVERIFIED]`, HTTP 403).
