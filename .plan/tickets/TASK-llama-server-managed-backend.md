# TASK: Managed external llama-server chat backend (phase 1)

Status: done (2026-12-11, branch feat/llama-server-managed-2026-12-11)
Priority: P1
Epic: epic-external-tools
Owner: unassigned
Acceptance: `--llm-backend llama-server` serves chat through the honkbox-managed
`[apps.llama_server]` child (option C, design
`.tmp/intercom/DESIGN-llama-server-backend-2026-12-11.md`): one wire client, two
ownership modes beside BYO `--llm-backend attached`. Backend id
`llama-server-managed`; capabilities stay fail-closed (no llama.cpp-only
features); supervisor lease honesty per director Q1.
Verification: unit tests (config/argv/capabilities/client) + real-binary smoke
against build-vk llama-server (stories260K Vulkan offload; Qwen4-35B bounded
partial offload) — see `.tmp/intercom/FIXED-llama-server-managed-2026-12-11.md`.
Links: `.tmp/intercom/DESIGN-llama-server-backend-2026-12-11.md`,
`.tmp/intercom/FIXED-llama-binaries-proof-2026-12-11.md`,
`FEAT-llama-server-client-backend.md`, `TASK-llama-server-attach.md`
Resources: no new crate, no new dependency (reqwest + base64 already linked).

## Outcome checklist

- [x] Config `[apps.llama_server]` keys `auto_start`/`n_gpu_layers`/`n_ctx`/
  `threads`/`mmproj`/`embedding` + env overrides (invalid env = warning);
  example toml + docs parity, `HONKBOX_LLAMA_SERVER_BIN` docs fix.
- [x] Supervisor argv extensions only when configured; generated api-key stored
  on Entry (never status/logs/Debug) + `Manager::api_key()`; mmproj sibling
  discovery; Q1 zero-GPU-slot supervisor demand in chat-consuming managed mode.
- [x] Lazy `ManagedLlm` (no probe at construct; honest 503 until Ready; model
  mismatch = 400); BYO `AttachedLlm` generalized with `backend_id` field;
  managed-with-mmproj vision data-URI parts; raw-text `tokenize` only.
- [x] `--llm-backend llama-server` wiring; mutual-exclusion + unix-host startup
  exit-1s; `auto_start` in `serve()` (start + poll Ready before chat, fail loud).
- [x] `ManagedEmbed` (`llama-server-managed-embed`) wired via the embed cache
  only when `--llm-backend llama-server` and `embedding = true`.
- [x] Capabilities: vision built iff managed + resolved mmproj (or compiled
  in-process path); engine version pin from supervisor status.
- [ ] DEFERRED (honest): DAS/swap for managed (phase-2 restart-child design);
  `logits_topk` stays Unsupported (CLI keeps in-process GGUF path); `top_p`
  stays locally rejected (Q2); CLI `chat` subcommand has no managed manager
  (serve-only phase 1); `kv_quant`/`offload_kqv` not mapped to spawn argv.
- [x] Real-binary smoke verdicts recorded in the FIXED doc: stories260K PASS
  (real reply via llama-server-managed); Qwen4-35B IQ4_XS bounded PASS (ready
  ~35 s, 4-token chat length-capped, no crash). Known issue at the time: SIGTERM
  to honkbox orphans the child (teardown is API/graceful-path only) - see FIXED doc.
- [x] SIGTERM/SIGINT teardown (2026-12-11, branch feat/sigterm-p0-2026-12-11,

Deferred 2026-12-19: the box is explicitly DEFERRED (honest) for the phase-2 restart-child design (explicit out-of-scope).
  GPU-stabilization P0): `serve()` now races the Salvo graceful drain
  (30 s bound) against ctrl_c + unix SIGTERM, then runs the existing
  `apps.shutdown()` (process-group kill + reap, lease drop) and exits 0.
  Smoke (managed stories260K, real binary): child dead, honkbox port free,
  exit 0 — `.tmp/intercom/FIXED-sigterm-p0-2026-12-11.md`.

## Director decisions applied

Q1 zero-slot supervisor demand for chat-consuming managed mode (per-request
leases remain the gate; standalone managed apps keep full-slot lease).
Q2 keep `top_p` local rejection phase 1. Q3 no probe dirs beyond
config > env > PATH. Q7 no `extra_args`.
