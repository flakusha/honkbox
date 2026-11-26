# FEAT: Audio attachment in the chat contract

**Status:** Not Started
**Priority:** low
**Effort:** Large
**Epic:** epic-llm-training
**Tags:** llm, audio, mmproj, multimodal
**Caveats:** TOCTOU, security, authorization, parallelism, lock/unlock lifecycle, partial failure, rollback, stale state, data races, idempotency, observability

**Summary:**

The vendored `mtmd` already accepts audio bitmaps (Gemma 4 audio test needs
`--jinja`, `vendor/.../tools/mtmd/tests.sh:118`, `mtmd.h:159-205`), but the
worker contract only carries images (`ChatMessage::images`). Add an audio
attachment kind so "audio initially" is honest instead of implied.

**Context:** The vendored mtmd accepts audio, but the worker contract does not, so capability claims would be dishonest.
**Acceptance Criteria:**

- `ChatMessage` gains a typed audio attachment (inline bytes or stored artifact
  id) with explicit format/sample-rate declaration; unknown formats 400.
- The llama.cpp path forwards audio bitmaps to `mtmd`; a model without an
  audio projector answers a named 400/501, never silent drop.
- Capability row advertises `audio_in` only when the loaded mmproj has an audio
  projector; `/v1/models` and `/v1/capabilities` agree.
- Bounded size and duration; refusal happens before load, not after.
- Contract test with a short synthetic clip and a text-only model refusal.

**Links:** `.tmp/research/discovery-toolcall-research-model-2026-11-30.md` §8
("Audio/image/video scope"), `crates/llm-worker/src/lib.rs:111-187`.


git issue: 4148d92
