# BUG: Windows dir-fsync after rename reports committed artifact as error

Status: done
**Scope:** F1 windows dir-fsync + F2 prompt_tokens true length
Priority: P2
Epic: epic-persistent-inference-cache
Owner: unassigned
Acceptance: on Windows, write_atomic/copy_file_atomic no longer return Err for an artifact already renamed into place; directory fsync is #[cfg(unix)]-gated (best-effort/no-op elsewhere) or the call returns Ok once the rename succeeds and logs any dir-fsync failure.
Verification: cargo test --locked -p honkbox-server (jobs tests); Windows target check/CI release matrix clean
Links: .tmp/intercom/REVIEW-review-fixes-2026-12-12.md F1 (crates/server/src/jobs.rs:1338-1363, fsync_commit, review-fixes branch commit 3606f54; landed on master via 839a3dea, fix/review-fixes-final); .github/workflows/ci.yml build matrix (Windows is a CI release target)

## Finding (REVIEW F1, verbatim gist)

Directory fsync via fs::File::open(dir) fails on Windows (dirs are not openable that way), and the error is propagated after the rename — so on Windows write_atomic/copy_file_atomic rename the artifact into place and then return Err, i.e. callers see failure for a committed file on every call. Also changes contract on all platforms: previously swallowed flush errors now fail a possibly-committed write. Windows is a CI release target.

Severity: CORRECTNESS (med). Filed by lane followups-tickets-drift (2026-12-12) from the review-fixes review; the fsync_commit code landed on master via 839a3dea (fix/review-fixes-final) — this ticket tracks the Windows dir-fsync fix against that master code.

## Change

- Gate the directory fsync in fsync_commit on #[cfg(unix)] (best-effort/no-op on other platforms), or return Ok once the rename succeeds and log any dir-fsync failure instead of propagating it. Pick one; the invariant is: post-rename dir-fsync failure never reports a committed artifact as failed.
- Audit the other callers of the fsync-propagating path for the same post-commit error contract.

## Acceptance criteria

- [x] fsync_commit compiles/behaves on Windows: dir-fsync is cfg-gated or post-rename failures are logged, not propagated.
- [x] A committed (renamed) artifact is never reported as Err solely due to dir-fsync failure, on any platform.
- [x] Unix durability intent preserved: dir-fsync still attempted where supported.


git issue: ace09bd

**Resolved:** 2026-12-13 registry-driven close: git issue ace09bd (registry tip: a04ca232 Konstantin Fedotov Close issue)
