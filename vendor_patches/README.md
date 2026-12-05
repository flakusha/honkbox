# vendor_patches/ — patch stack for the fetched vendor/diffusion-rs tree

`vendor/` is gitignored scratch, never committed. `bun scripts/vendor-patches.ts sync`
converges it from the pins in `vendor.manifest.toml` (shallow clone at `rev`,
nested copies materialized inside, pruned dirs dropped), then applies these
patches in manifest order. A missing file or failed hunk is a loud error naming
the patch, never a silent skip. Re-running sync is safe: the applied prefix is
skipped. The escape hatch is `rm -rf vendor/` + sync — there is no `--force`.

## Add a patch

1. Edit the file under `vendor/`, then save just that change with ROOT-relative
   prefixes (`vendor/` itself is ignored, so plain `git diff` sees nothing):
   `git -C vendor/diffusion-rs diff --src-prefix=a/vendor/diffusion-rs/ --dst-prefix=b/vendor/diffusion-rs/ -- <path> > vendor_patches/NNNN-slug.patch`
   (a patch may also CREATE a file — keep its `/dev/null` pre-image — or
   DELETE one, like 0000 does. If the file is already touched by the stack,
   trim the diff by hand to just your new hunk.)
2. List it in `vendor.manifest.toml` (`patches = [..., "NNNN-slug.patch"]`).
3. `bun scripts/vendor-patches.ts sync` lands it — the worktree already
   contains your edit, so the patch reverse-checks and is skipped as applied.

## Layer convention (llama.cpp family)

One patch = one revertible unit, named `<family><seq>-<slug>.patch` (family
`0xxx` sd.cpp, `1xxx` llama.cpp, `2xxx` whisper.cpp). Every llama.cpp patch
that touches the C/C++ tree or its build is placed in exactly one layer and
may depend ONLY on lower layers:

- **F0 — ABI**: op ids, type enums, push-constant layouts, shim entry points.
- **F1 — plumbing**: build flags, link directives, buffer types, cache
  wiring, wrapper builders.
- **F2 — kernels**: `.comp` shaders + `vulkan-shaders-gen.cpp` variants.
- **F3 — graph/fusion**.
- **F4 — scheduler/policy** (prefer own-side code over F4 patches).

Every llama.cpp patch file starts with a header block (`#` comment lines, the
diff follows):

```
# Layer: F1
# Upstream-PR: https://github.com/ggml-org/llama.cpp/pull/NNNN  (or: none)
# Provenance: where the code came from, and what upstream state it was
#   regenerated against.
# KLD: measured prefill-logit KLD vs the unpatched build (or: n/a with a
#   one-line reason, e.g. link-time only).
```

### Per-patch gate (four steps, in order)

1. `bun scripts/vendor-patches.ts sync --dry-run` converges.
2. Vulkan + lavapipe build green (CI already has a lavapipe smoke).
3. Numerics: prefill-logit KLD vs the unpatched build on the pinned tiny
   GGUF, same prompt, greedy — `bun run bench:llm:kld` against two
   `honkbox logits` dumps. Ceiling: `--max-kld` (default 0.05,
   **provisional** until stock-vs-stock noise is measured on lavapipe);
   fail-closed when either side covers less than `--min-covered` (default
   0.95) of the compared probability mass.
4. Ceiling-harness t/s before/after (`scripts/llm-bench/`), plus a provenance
   header on every added shader and a NOTICE entry.

Current llama.cpp stack: `1000-llama-cpp-sys-4-vendor-hash-link.patch` and
`1200-llama-cpp-sys-4-link-source.patch` (build-script `HONKBOX_LLAMA_LINK_SOURCE`
identity validation) — both **F1** (build.rs plumbing, no C/C++ source edit).

## Move the base (bump a rev)

1. Put the new full SHA in `vendor.manifest.toml` (`rev` or a nested entry).
2. `rm -rf vendor/` + `bun scripts/vendor-patches.ts sync` (a rev move under
   a dirty tree is refused, so the from-scratch fetch doubles as the move flow).
3. If a patch's context drifted, regenerate it against the new tree, lowest
   layer first (F0 → F4), and re-sync.
   0000 comes first: it adapts upstream sd.cpp to our C ABI.

## Dry run

`sync --dry-run` is network-free and mutation-free: it reports would-fetch /
would-move / would-apply / already-applied per entry and exits non-zero when
the tree is not converged.
