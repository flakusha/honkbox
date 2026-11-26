# LANE: ash-llm-resume (2026-12-03)

- Worktree: `/home/flak/git-ai/honkbox/tree/feat-ash-llm-impl`
- Branch: `feat/ash-llm-impl` (HEAD already at master `7a304cc`)
- Claimed by: `resume-ash-llm`
- Slice: CPU-only named-error prompt/payload validation in `crates/ash-backend/src/llm/sampling.rs` and `crates/ash-backend/src/llm/sampling/tests.rs` (in-flight work from the aborted lane).
- Excluded: GPU/Vulkan execution, model downloads, licence-gated fixtures, master and sibling worktrees, generated DTOs.
- Gates: shared `/tmp/cargo` with `flock /tmp/cargo/serialize.lock`; scoped `-p honkbox-ash-backend` only.
