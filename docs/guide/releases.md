# Releases: cutting and verifying a honkbox release

A release is one signed annotated git tag (`vX.Y.Z`) pushed by the maintainer.
The `Release` GitHub Actions workflow builds, packages and publishes the GitHub
Release for that tag. The workflow creates no tags and never verifies GPG
signatures — the maintainer's signature is the trust anchor, and the workflow
only checks the tag's shape, its ancestry and the version.

Source of truth: [`release.yml`](../../.github/workflows/release.yml) and
[`package-release.ts`](../../scripts/package-release.ts).

**Status: DISABLED / unmeasured.** The `build` job in
[`release.yml`](../../.github/workflows/release.yml) is inert (`if: ${{
false }}`), so pushing a `v*` tag or dispatching the workflow validates the tag
but compiles and publishes no release artifacts. No release build has completed
on a GitHub-hosted runner: the 90-minute timeout, 14 GB runner disk budget,
`ort` link source, `Lindera.dev` dictionary fetch, artifact sizes, and
byte-reproducibility of the macOS `.tar.gz` and Windows `.zip` remain unverified.
The acceptance criteria in
[`FEAT-release-builds.md`](../../.plan/tickets/FEAT-release-builds.md) remain
open; re-enable the `build` job only after one real runner build is verified.

## Guard: what the workflow enforces

The `guard` job runs first and fails the release if any of these does not hold:

1. **Shape** — the tag matches `vX.Y.Z`, with an optional `-prerelease` suffix.
2. **Annotated** — the tag object is a `git tag`, not a lightweight tag
   (`git cat-file -t` must print `tag`).
3. **Ancestry** — the tagged commit is already an ancestor of the default
   branch.
4. **Version** — the tag version equals `[workspace.package] version` in
   `Cargo.toml`.

The build job re-checks the version a second time against cargo's own manifest
resolution, so a hand-edited `Cargo.toml` cannot drift past the guard.

## Cutting a release

```sh
# 1. bump the version
#    [workspace.package] version = "X.Y.Z" in Cargo.toml
git commit -am "release: X.Y.Z"

# 2. create and push a signed annotated tag
git tag -s -a vX.Y.Z -m "honkbox X.Y.Z"
git push origin vX.Y.Z

# 3. watch the `Release` workflow in the Actions tab
```

Pushing the tag triggers the workflow, but with the `build` job disabled it
only runs the `guard` job — no artifacts are built or published. This section
is a runbook for re-enabling a still-unverified build matrix after one real
runner build succeeds.

## What is shipped

| OS | Arch | Build | Archive |
| --- | --- | --- | --- |
| linux | x86_64 | Vulkan-capable | `honkbox-<version>-linux-x86_64.tar.gz` |
| windows | x86_64 | CPU-only | `honkbox-<version>-windows-x86_64.zip` |
| macos | aarch64 | CPU-only | `honkbox-<version>-macos-aarch64.tar.gz` |

Exact build commands, as run by the workflow:

```sh
# linux x86_64 (Vulkan)
cargo build --release --locked -p honkbox-server --no-default-features --features vulkan,llm-vision,llm-moe-cache,barcode,ocr-ocrs

# windows x86_64 (CPU-only)
cargo build --release --locked -p honkbox-server --no-default-features --features llm-vision,llm-moe-cache,barcode,ocr-ocrs

# macos aarch64 (CPU-only)
cargo build --release --locked -p honkbox-server --no-default-features --features llm-vision,llm-moe-cache,barcode,ocr-ocrs
```

Linux ships the Vulkan build; Windows and macOS stay CPU-only. Windows is the
only target packaged as a `.zip`. The archive name pattern is
`honkbox-<version>-<os>-<arch>.{tar.gz,zip}`, and every archive is published
with a `.sha256` sidecar of the same name.

### What the shipped binary contains

Included: Vulkan (Linux only), vision chat (`llm-vision`), the MoE expert-cache
knobs (`llm-moe-cache`), barcode/QR decode (`barcode`) and Latin OCR
(`ocr-ocrs`).

Not included: the audio.cpp STT backend and the Silero VAD (`audio-cpp` /
`audio-vad`), nor in-process llama.cpp Vulkan (`llm-vulkan`, opt-in and
unstable in the full server binary per `crates/server/Cargo.toml:141-148`).
`audio-cpp` is omitted to keep the build inside the unmeasured 90-minute /
14 GB runner budget (its earlier CMake configure failure is now patched by
`vendor_patches/1210-audio-cpp-cmake-guard-tests.patch`). `audio-vad` is
omitted because `ort` disables `download-binaries` and this workflow
provisions no `ORT_LIB_PATH` link source
(`BUG-ort-no-nonlinux-distribution`). A server configured to use those
backends fails loudly at startup instead of degrading silently.

## Verifying a downloaded artifact

```sh
sha256sum -c honkbox-<version>-<os>-<arch>.tar.gz.sha256
```

On Windows:

```sh
certutil -hashfile honkbox-<version>-windows-x86_64.zip SHA256
```

Compare the printed digest with the one in the `.sha256` sidecar.

Archive layout — a single top-level directory `honkbox-<version>-<os>-<arch>/`
containing:

- `honkbox` (or `honkbox.exe` on Windows) — the server binary.
- `LICENSES/AGPL-3.0-or-later.txt` — the license text that must ship with the
  binary.
- `NOTICE` — the attribution notice.

## Dry runs

`workflow_dispatch` runs the workflow manually. With the `tag` input set to the
tag to build and `dry_run: true`, the workflow builds, packages and uploads the
artifacts but creates **no** GitHub Release. Use it to exercise the build matrix
before tagging.

## Cost and time

The build compiles llama.cpp, whisper.cpp and stable-diffusion.cpp from source
(plus the Rust workspace) on 4-core runners (3-core / 7 GB RAM on macOS). No
release build has completed, so all figures are **estimates**: tens of minutes
per OS against an unmeasured 90-minute timeout, an 8-13 GB target dir against
14 GB of runner disk, and runner disk exhaustion as the usual failure mode;
the workflow prints `df -h` before the build for that reason. One build-time
network fetch remains in every shipped feature set: `lindera-ipadic` downloads
~12.9 MB from `Lindera.dev` per clean target dir (see
`.tmp/research/ReviewedReleaseBuild.md` §2.1).

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Guard fails: "is not a vX.Y.Z release tag" | tag shape | rename the tag to `vX.Y.Z` (optional `-suffix`) |
| Guard fails: "is a commit tag; releases require an ANNOTATED tag" | lightweight tag | recreate the tag with `git tag -s -a` |
| Guard fails: "is not an ancestor of origin/<default branch>" | tagged commit not on the default branch | merge or push the commit to the default branch first |
| Guard fails: "tag version != workspace version" | `Cargo.toml` version does not match the tag | bump `[workspace.package] version` and retag |
| Build job times out | native build exceeded the unmeasured 90-minute budget | rerun; if it persists, look at runner disk and CPU contention, then measure one real runner build |
| "no zip-capable tool found" | windows packaging found neither powershell, pwsh nor bsdtar | a runner image change; rerun, or install one of the three |
| A native build fails | llama.cpp / whisper.cpp / sd.cpp compile error | read the failing step log; the target dir is not cached, so a rerun is a clean build |

The `release` job never runs half-way: two runs for the same ref cannot race,
because the workflow's concurrency group does not cancel in-progress runs.
Re-running a tag that already has a release refreshes the assets instead of
failing.
