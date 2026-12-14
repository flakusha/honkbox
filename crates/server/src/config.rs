//! Model roots config: `[models]` + optional `[discovery]` in
//! `<data_dir>/honkbox.toml`, env wins over file. Also `[jobs]` GC settings
//! (`gc_ttl` / `gc_max_bytes`, seconds / bytes, env `HONKBOX_GC_TTL` /
//! `HONKBOX_GC_MAX_BYTES`), `[swap]` LLM swap settings (`enabled`,
//! `llm_ttl_secs`, `llm_max_loaded`, `max_ttl_secs`, `pin`, env
//! `HONKBOX_SWAP_LLM_TTL` / `HONKBOX_SWAP_LLM_MAX_LOADED` /
//! `HONKBOX_SWAP_MAX_TTL` / `HONKBOX_SWAP_PIN` /
//! `HONKBOX_SWAP_MAX_RESIDENT_BYTES` / `HONKBOX_SWAP_PREFIX_LAYOUT_DIAG`), `[core] data_dir`, the
//! `[server] queue_wait_secs` admission-queue bound (REQ-6 Option A, env
//! `HONKBOX_QUEUE_WAIT_SECS`), the `[artifacts] max_artifact_bytes`
//! binary-artifact total cap (TASK-binary-artifact-api, env
//! `HONKBOX_ARTIFACT_MAX_BYTES`), and the `[ledger]` resource-ledger knobs
//! (TASK-resource-ledger-bounded-queue: `gpu_slots`, `vram_budget_bytes`,
//! `ram_budget_bytes`, `cpu_threads`, `oom_headroom_bytes`, `queue_cap`
//! with `HONKBOX_LEDGER_*` env stages, plus the file-only per-kind maps
//! `[ledger.queue_caps]` / `[ledger.vram_demand]`), and `[licenses]` serving
//! gates (`enforce` default `false`; territory `unknown` and commercial `true`
//! apply only when enforced; env `HONKBOX_LICENSES_ENFORCE`,
//! `HONKBOX_LICENSES_TERRITORY` / `HONKBOX_LICENSES_COMMERCIAL`).
//!
//! The ONE data-dir knob resolves `--data-dir` CLI flag > `HONKBOX_DATA_DIR`
//! env > `[core] data_dir` file key > `$XDG_STATE_HOME/honkbox` (empty or
//! relative env/XDG values are treated as unset; fallback
//! `$HOME/.local/state/honkbox`). Everything derives from it:
//! `<data_dir>/honkbox.toml` (config), `jobs/`, `logs/honkbox.log`,
//! `registry.sqlite3`, `models/{llm,sd,stt,tts,ocr}` (the audio starters plus
//! the managed download roots appended by `append_managed_roots`). The
//! file-*locating* default is
//! pure-env (no file read, no cwd), so the config file lives inside the data
//! dir without circularity; a file `[core] data_dir` refines the derived
//! roots but cannot move the file itself (one-pass).
//!
//! Precedence for model roots: built-in defaults → config file → env
//! (`HONKBOX_LLM_DIRS`, `HONKBOX_COMFYUI_DIR` / `HONKBOX_COMFYUI_DIRS`,
//! `HONKBOX_STT_DIRS`, `HONKBOX_TTS_DIRS`, `HONKBOX_OCR_DIRS`,
//! `HONKBOX_DISCOVERY_LLM_DIRS`, `HONKBOX_DISCOVERY_COMFYUI_DIRS`,
//! `HONKBOX_DISCOVERY_STT_DIRS`, `HONKBOX_DISCOVERY_TTS_DIRS`,
//! `HONKBOX_DISCOVERY_OCR_DIRS`); the curated catalog's VRAM budget rides
//! `[models] vram_budget_bytes` with `HONKBOX_VRAM_BUDGET` as its env stage.
//! The HF convention roots (`HF_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME`)
//! are appended to the LLM roots without replacing the defaults.
//!
//! Operator model bindings (REQ-2) ride `[[models.entry]]` — an array of
//! tables *under* the existing `[models]` table (a top-level `[[models]]`
//! array would collide with the roots table). Each entry targets a scan hit
//! by exact `slug` **or** by `match` on the weight file's name (the stable
//! choice for HF snapshots whose slug embeds a content sha); declaring both
//! or neither is a config error. It may declare `aliases` (operator-declared
//! only — never filename-derived), an optional `advertise_as` marker naming
//! the explicit default (it must be one of the entry's `aliases` or its own
//! `slug`; absent keeps the pre-marker behavior where the first alias is the
//! served `id`), and `capabilities` overrides (`chat`, `embeddings`,
//! `tool_calling`, `vision`; each `Option<bool>`, absent keys keep the
//! kind-inferred default; a `chat = false` + `embeddings = true` pair also
//! reclassifies the emitted `kind` so embedding GGUFs under an LLM root stay
//! discoverable). Name conflicts (two entries claiming one name, a name
//! colliding with another entry's canonical slug, an empty name, or one
//! `match` hitting several files) are a **hard startup error**: the
//! merged-config rules fail at load, the scan-dependent ones are validated
//! against the live scan in `routes::bind_entries`.
//! Structured tables have no env stage in this config's house pattern (all
//! `HONKBOX_*` env vars are scalars/path lists), so entries are file-only.
//!
//! Per-slug LLM cache controls ride `[[models.entry]] cache`: `n_ctx` (the
//! KV cache's context size in tokens), `kv_quant` (`"f16"` | `"q8_0"` —
//! `q8_0` halves the cache bytes) and `offload` (`false` keeps the cache in
//! RAM instead of the VRAM). The knobs bound the attention cache of the
//! loaded pipeline and are off until an entry declares them (absent keys
//! keep the backend default). The cache never exceeds the global
//! `[models] vram_budget_bytes` ceiling: the loader clamps `n_ctx` to it.
//!
//! Auth (REQ-7): `[server] auth` is `"none"` (default) or `"bearer"`;
//! `[auth] api_key_env` names the env var holding the bearer key (default
//! `HONKBOX_API_KEY`). Only the NAME is configured; the key VALUE is read
//! at request time via `std::env` in the route middleware (so rotation
//! works without a restart) and is never logged, never in metrics, and
//! never in any config dump — these types store the env-var name only.
//!
//! Signed URLs and scoped keys (file-only): `[auth] signed_url_secret_env`
//! names the env var holding the signed-URL HMAC secret (default
//! `HONKBOX_SIGNED_URL_SECRET`) and `signed_url_ttl_secs` bounds signed-URL
//! lifetime (default 300). `[[auth.scopes]]` entries carry `api_key_env` (the
//! NAME of a key env var) plus a `scopes` list, de-duplicated by
//! `api_key_env`. Only NAMES are stored — never secret VALUES.
//!
//! JWT bearer arm (additive, `[auth] jwt_*`): `jwt_secret_env` names the env
//! var holding the HS256 secret and/or `jwt_jwks_url` points at the
//! issuer JWKS (RS256); `jwt_issuer`/`jwt_audience` pin `iss`/`aud` and
//! `jwt_clock_skew_secs` bounds `exp`/`nbf` leeway (default 60). Unset pair
//! keeps the legacy env-key path byte-for-byte.
//!
//! `[safety.nsfw]` holds the NSFW gate: `enabled` (default false), `policy`
//! (`flag|block|off`, default `flag`), `model_version` (default
//! `stub-nsfw-v1`), `threshold` (0..=1, default 0.8) and `classifier_bin`
//! (optional path, default unset).
//!
//! `[python]` holds the optional sidecar: `enabled` (default false), `venv`
//! (default `<data_dir>/sidecar/venv`, or `sidecar/venv` without a data dir),
//! `timeout_secs` (default 300) and `model_allowlist` (default empty).

// The `use` imports below are kept for the inline `config/tests.rs` harness,
// which reaches parent names through `use super::*`.
use std::collections::BTreeMap;
#[cfg(test)]
use std::ffi::OsStr;
#[cfg(test)]
use std::path::Path;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Duration;

#[cfg(test)]
use honkbox_residency::ResourceKind;

#[cfg(test)]
use crate::jobs::{DEFAULT_GC_MAX_BYTES, DEFAULT_GC_TTL};

// Mesh proxy client + its `[mesh]` config (TASK-mesh-client-spike).
// Declared HERE with the jobs.rs/determinism.rs `#[path]` precedent: main.rs
// keeps only `mod config;`, and every test harness that includes this module
// transitively compiles the mesh config types too.
#[path = "mesh.rs"]
pub mod mesh;

// Explicit `#[path]` attributes keep every sub-module anchored to
// `src/config/` when this file is included by bin-only test harnesses via
// `#[path = "../src/config.rs"] mod config;`.
#[path = "config/apps.rs"]
mod apps;
#[path = "config/auth.rs"]
mod auth;
#[path = "config/core.rs"]
mod core;
#[path = "config/downloads.rs"]
mod downloads;
#[path = "config/entries.rs"]
mod entries;
#[path = "config/env_file.rs"]
mod env_file;
#[path = "config/file.rs"]
mod file;
#[path = "config/jobs.rs"]
mod jobs;
#[path = "config/ledger.rs"]
mod ledger;
#[path = "config/llm.rs"]
mod llm;
#[path = "config/load.rs"]
mod load;
#[path = "config/models.rs"]
mod models;
#[path = "config/python.rs"]
mod python;
#[path = "config/roots.rs"]
mod roots;
#[path = "config/safety.rs"]
mod safety;
#[path = "config/staging.rs"]
mod staging;
#[path = "config/swap.rs"]
mod swap;
#[path = "config/util.rs"]
mod util;
#[path = "config/vision.rs"]
mod vision;

#[allow(unused_imports)] // consumed by the lib crate, not by every #[path] harness
pub use apps::*;
pub use auth::*;
pub use core::*;
pub use env_file::*;
pub use jobs::*;
pub use ledger::*;
#[allow(unused_imports)] // consumed by the lib crate, not by every #[path] harness
pub use llm::*;
pub use load::*;
pub use models::*;
#[allow(unused_imports)] // consumed by the lib crate, not by every #[path] harness
pub use python::*;
pub use safety::*;
pub use swap::*;
#[allow(unused_imports)] // consumed by the lib crate, not by every #[path] harness
pub use vision::*;

// Private imports keep the pre-cut `super::*` helper names available to the
// unchanged inline test module.
#[cfg(test)]
use auth::{parse_env_name, parse_scopes};
#[cfg(test)]
use core::{resolve_data_dir, server_settings};
#[cfg(test)]
use file::{FileJobs, FileLedger, FileNsfw, FileSwap, FileTools};
#[cfg(test)]
use jobs::gc_settings;
#[cfg(test)]
use ledger::ledger_settings;
#[cfg(test)]
use python::python_venv_default;
#[cfg(test)]
use roots::{RootStages, apply_env, apply_hf_env, vram_budget_settings};
#[cfg(test)]
use safety::resolve_nsfw;
#[cfg(test)]
use staging::stage_config_file;
#[cfg(test)]
use swap::swap_settings;
#[cfg(test)]
use util::expand_home;

#[cfg(test)]
#[path = "config/tests.rs"]
mod tests;
