# TASK: Rollback/kill-switch — llama escape hatch survives the flip

Status: proposed
Priority: P1
Epic: epic-ash-server-wiring
Owner: unassigned
Acceptance: one config value returns to llama.cpp, no rebuild, forever;
feature-list rollback rehearsed. Lands before (c) Stage 3.
Verification: server config+backend-selection suites; recorded rehearsal.
Links: DECISIONS §1.2/§3; PLAN-ash-default §4; backends.rs LlmBackend arms;
Cargo.toml:215,224. Resources: none.

## Change

- Runtime hatch (exists: [llm] backend / --llm-backend): pin contract —
  same slug serves via llama after one-value flip; backend_id/capabilities
  delta only. Invalid value refuses by name at startup.
- Build hatch: remove ash-llm from release (:215)/default (:224), one line.
- Document hatch in configuration guide SAME change as any flip.

## Acceptance criteria

- [ ] Rehearsal: default-ash build -> flip config -> green on llama.
- [ ] Invalid backend value fails loudly naming it. Hatch documented.

## Outcome

(pending)

git issue: e237e6f
