# FEAT: [llm.ash] config + capabilities (CpuMoePolicy, MTP, KV options)

Status: proposed
Priority: P0
Epic: epic-ash-server-wiring
Owner: unassigned
Acceptance: keys round-trip config->loader->echo->capabilities under
compiled+configured+measured honesty; absent block = today's behaviour.
Verification: server config+capabilities suites; ash policy-ladder tests;
capabilities golden changes only with wired+measured rows.
Links: DECISIONS §2; PLAN-ash-offloading §5.2-5.4; PLAN-mtp §1.3/§6.5;
PLAN-kv §4.2; config/llm.rs:1-27; capabilities.rs:210-220,256-342.

## Change

- Prereq (offload §5.4): ffn_layer(bool)->CpuMoePolicy through
  loader.rs:657-700 + Qwen4LazyStore; Qwen4LoadOptions gains cpu_moe
  (default {0}=all-device; fixes lazy doc lie moe_offload.rs:6-7).
- [llm.ash] in config/llm.rs+load.rs (env pattern: invalid env warns,
  invalid file fatal): n_cpu_moe, host_expert_cache_mib, qwen4_mtp
  (+sidecar path when mtp P0a lands), qwen35 kv_dtype/gpu_attention.
  Ash keys on non-ash backend refuse by name.
- Capabilities once, one rule: features.ash_offload (compiled+configured+
  measured); MTP mode only configured+measured (greedy caveat until
  rejection sampling); kv_cache_persist stays false/absent (kv §4.2).
  Load echo: admitted placement + charged bytes (no new endpoint).

## Acceptance criteria

- [ ] Absent block byte-identical (golden capabilities + logits).
- [ ] Per-key file->env->loader->echo test; invalid handling as above.
- [ ] Mechanical flag=>measurement-row assertion in capabilities tests.
- [ ] n_cpu_moe=0 = all-device on eager AND lazy paths.

## Outcome

(pending)

git issue: a932d95
