#![allow(clippy::manual_let_else)]
//! Offline model conversion CLIs (`TASK-honkbox-quantize-wrapper`,
//! `TASK-export-lora-offline-wrapper`).
//!
//! Both subcommands are thin subprocess wrappers around the vendored
//! `llama.cpp` tools. Flags and stdout are passed through byte-for-byte;
//! there is no Rust port, no HTTP surface, and no bundled corpus or adapter.
//! The binary is resolved from `--binary`, falling back to the tool name on
//! `PATH` (the operator builds the vendored tool and puts it there).

use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Vendored `quantize` tool name.
const QUANTIZE_BIN: &str = "llama-quantize";
/// Vendored `export-lora` tool name.
const EXPORT_LORA_BIN: &str = "llama-export-lora";

/// `honkbox quantize` flags: upstream vocabulary, no re-computation.
// ponytail: the five bools mirror upstream flags; one CLI struct beats five enums.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, clap::Args)]
pub(crate) struct QuantizeArgs {
    /// Input GGUF path (operator-local).
    #[arg(value_name = "INPUT")]
    input: PathBuf,
    /// Output GGUF path.
    #[arg(value_name = "OUTPUT")]
    output: PathBuf,
    /// Quant type label, e.g. `Q4_K_M`.
    #[arg(value_name = "TYPE")]
    quant_type: String,
    /// Importance matrix file produced by the operator's calibration run.
    #[arg(long)]
    imatrix: Option<PathBuf>,
    /// Permit requantizing tensors that are already quantized.
    #[arg(long)]
    allow_requantize: bool,
    /// Quantize specific tensors to specific types (repeatable).
    #[arg(long = "tensor-type")]
    tensor_type: Vec<String>,
    /// Keep the input file's shard layout instead of writing one file.
    #[arg(long)]
    keep_split: bool,
    /// Override model metadata by `KEY=VALUE` (repeatable).
    #[arg(long = "override-kv")]
    override_kv: Vec<String>,
    /// Leave `output.weight` unquantized.
    #[arg(long)]
    leave_output_tensor: bool,
    /// Disable k-quant mixtures.
    #[arg(long)]
    pure: bool,
    /// Override the vendored tool path (default: `llama-quantize` on `PATH`).
    #[arg(long)]
    binary: Option<PathBuf>,
}

/// `honkbox export-lora` flags: conversion only, no runtime adapter apply.
#[derive(Debug, clap::Args)]
pub(crate) struct ExportLoraArgs {
    /// Base model GGUF path.
    #[arg(short = 'm', long)]
    model: PathBuf,
    /// Adapter path (comma-separated for several adapters).
    #[arg(long, required_unless_present = "lora_scaled")]
    lora: Option<String>,
    /// Adapter path with an explicit `FNAME:SCALE` (comma-separated).
    #[arg(long, required_unless_present = "lora")]
    lora_scaled: Option<String>,
    /// Merged GGUF path; omitted means the tool's own default output name.
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,
    /// Override the vendored tool path (default: `llama-export-lora` on `PATH`).
    #[arg(long)]
    binary: Option<PathBuf>,
}

/// Refuse a requantize of an already-quantized input before any spawn.
///
/// The label comes from the landed registry header probe (`general.file_type`),
/// never the file name. `--allow-requantize` is the explicit escape hatch.
pub(crate) fn requantize_guard(input: &Path, quant_type: &str, allow: bool) -> Result<(), String> {
    if allow {
        return Ok(());
    }
    if let Some(label) = honkbox_registry::probe_quant_label(input)
        && label.eq_ignore_ascii_case(quant_type)
    {
        return Err(format!(
            "already quantized to {label}: pass --allow-requantize to requantize"
        ));
    }
    Ok(())
}

/// Delegate to one vendored tool. Child stdout/stderr are copied as raw
/// bytes; a non-zero child status is a named CLI error.
pub(crate) fn run(binary: &Path, args: &[OsString], stdout: &mut dyn Write) -> Result<(), String> {
    let output = Command::new(binary)
        .args(args)
        .output()
        .map_err(|err| format!("cannot run {}: {err}", binary.display()))?;
    stdout
        .write_all(&output.stdout)
        .map_err(|err| format!("write stdout: {err}"))?;
    std::io::stderr()
        .write_all(&output.stderr)
        .map_err(|err| format!("write stderr: {err}"))?;
    if !output.status.success() {
        return Err(format!(
            "{} exited with {}",
            binary.display(),
            output.status
        ));
    }
    Ok(())
}

/// `honkbox quantize`: guard, then delegate with flags in a fixed order.
pub(crate) fn quantize(args: QuantizeArgs) -> Result<(), String> {
    quantize_to(args, &mut std::io::stdout())
}

fn quantize_to(args: QuantizeArgs, stdout: &mut dyn Write) -> Result<(), String> {
    let QuantizeArgs {
        input,
        output,
        quant_type,
        imatrix,
        allow_requantize,
        tensor_type,
        keep_split,
        override_kv,
        leave_output_tensor,
        pure,
        binary,
    } = args;
    requantize_guard(&input, &quant_type, allow_requantize)?;

    let mut tool_args: Vec<OsString> = vec![
        input.into_os_string(),
        output.into_os_string(),
        OsString::from(quant_type),
    ];
    if let Some(path) = imatrix {
        tool_args.push(OsString::from("--imatrix"));
        tool_args.push(path.into_os_string());
    }
    for spec in tensor_type {
        tool_args.push(OsString::from("--tensor-type"));
        tool_args.push(OsString::from(spec));
    }
    for entry in override_kv {
        tool_args.push(OsString::from("--override-kv"));
        tool_args.push(OsString::from(entry));
    }
    if keep_split {
        tool_args.push(OsString::from("--keep-split"));
    }
    if leave_output_tensor {
        tool_args.push(OsString::from("--leave-output-tensor"));
    }
    if pure {
        tool_args.push(OsString::from("--pure"));
    }
    if allow_requantize {
        tool_args.push(OsString::from("--allow-requantize"));
    }

    run(
        &binary.unwrap_or_else(|| PathBuf::from(QUANTIZE_BIN)),
        &tool_args,
        stdout,
    )
}

/// `honkbox export-lora`: conversion-only delegation to `llama-export-lora`.
pub(crate) fn export_lora(args: ExportLoraArgs) -> Result<(), String> {
    export_lora_to(args, &mut std::io::stdout())
}

fn export_lora_to(args: ExportLoraArgs, stdout: &mut dyn Write) -> Result<(), String> {
    let ExportLoraArgs {
        model,
        lora,
        lora_scaled,
        output,
        binary,
    } = args;
    let mut tool_args: Vec<OsString> = vec![OsString::from("-m"), model.into_os_string()];
    if let Some(value) = lora {
        tool_args.push(OsString::from("--lora"));
        tool_args.push(OsString::from(value));
    }
    if let Some(value) = lora_scaled {
        tool_args.push(OsString::from("--lora-scaled"));
        tool_args.push(OsString::from(value));
    }
    if let Some(path) = output {
        tool_args.push(OsString::from("-o"));
        tool_args.push(path.into_os_string());
    }

    run(
        &binary.unwrap_or_else(|| PathBuf::from(EXPORT_LORA_BIN)),
        &tool_args,
        stdout,
    )
}

/// Vendored `perplexity` tool name.
const PERPLEXITY_BIN: &str = "llama-perplexity";

/// `honkbox perplexity` flags: offline fixture scoring by default,
/// passthrough to the vendored tool otherwise. The passthrough side mirrors
/// the upstream flag vocabulary (`--kl-divergence`, `--kl-divergence-base`,
/// `--show-statistics`, `--no-ppl`, `--output-frequency`, `--save-frequency`,
/// `--in-file`, `--nextn`); `--process-output` stays unmirrored (its toggle
/// semantics are unknown upstream).
// ponytail: the bools mirror upstream flags; one CLI struct beats many enums.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, clap::Args)]
pub(crate) struct PerplexityArgs {
    /// Offline path: score a dumped-logits JSONL fixture (no model load).
    #[arg(long, value_name = "JSONL")]
    from_logits: Option<PathBuf>,
    /// Offline path: pair two `honkbox logits --out` dumps (same prompt)
    /// plus a token-id file, then score (no model load).
    #[arg(long, num_args = 2, value_names = ["BASE", "CAND"])]
    from_dumps: Option<Vec<PathBuf>>,
    /// Token-id file for `--from-dumps` (one id per line).
    #[arg(long, value_name = "TOKENS")]
    tokens: Option<PathBuf>,
    /// Scoreboard model label (offline; default: fixture file stem).
    #[arg(long)]
    label: Option<String>,
    /// Quant label recorded in the scoreboard row (offline).
    #[arg(long)]
    quant: Option<String>,
    /// Model size in bytes recorded in the row (offline; 0 = unknown).
    #[arg(long)]
    size_bytes: Option<u64>,
    /// Append the JSONL row here (offline); the row also prints to stdout.
    #[arg(long, value_name = "SCOREBOARD")]
    scoreboard: Option<PathBuf>,
    /// Model GGUF path (passthrough).
    #[arg(long, value_name = "GGUF")]
    model: Option<PathBuf>,
    /// Prompt file path (passthrough).
    #[arg(long, value_name = "FILE")]
    prompt: Option<PathBuf>,
    /// Context size (passthrough).
    #[arg(long)]
    ctx_size: Option<u32>,
    /// Batch size (passthrough).
    #[arg(long)]
    batch_size: Option<u32>,
    /// KLD against the base dump (passthrough; dumps stay operator-local,
    /// 11–37 GiB at LLaMA-2/3 scale — never in CI).
    #[arg(long)]
    kl_divergence: bool,
    /// Base logits dump for KLD (passthrough).
    #[arg(long, value_name = "FILE")]
    kl_divergence_base: Option<PathBuf>,
    /// Print the full upstream stat set (passthrough).
    #[arg(long)]
    show_statistics: bool,
    /// Skip perplexity, KLD only (passthrough imatrix vocabulary).
    #[arg(long)]
    no_ppl: bool,
    /// imatrix print cadence (passthrough vocabulary).
    #[arg(long)]
    output_frequency: Option<u32>,
    /// imatrix resume-save cadence (passthrough vocabulary).
    #[arg(long)]
    save_frequency: Option<u32>,
    /// imatrix merge input (passthrough vocabulary).
    #[arg(long, value_name = "FILE")]
    in_file: Option<PathBuf>,
    /// MTP draft depth (passthrough vocabulary).
    #[arg(long)]
    nextn: Option<u32>,
    /// Extra verbatim args after `--` (passthrough).
    #[arg(last = true)]
    extra: Vec<OsString>,
    /// Override the vendored tool path (default: `llama-perplexity` on `PATH`).
    #[arg(long)]
    binary: Option<PathBuf>,
}

/// `honkbox perplexity`: offline fixture scoring, else delegation with
/// flags in a fixed order.
pub(crate) fn perplexity(args: PerplexityArgs) -> Result<(), String> {
    perplexity_to(args, &mut std::io::stdout())
}

fn perplexity_to(args: PerplexityArgs, stdout: &mut dyn Write) -> Result<(), String> {
    let PerplexityArgs {
        from_logits,
        from_dumps,
        tokens,
        label,
        quant,
        size_bytes,
        scoreboard,
        model,
        prompt,
        ctx_size,
        batch_size,
        kl_divergence,
        kl_divergence_base,
        show_statistics,
        no_ppl,
        output_frequency,
        save_frequency,
        in_file,
        nextn,
        extra,
        binary,
    } = args;
    if from_logits.is_some() && from_dumps.is_some() {
        return Err(
            "perplexity_one_source: pass --from-logits or --from-dumps, not both".to_owned(),
        );
    }
    if let Some(fixture) = from_logits {
        return crate::perplexity::run_offline(
            &fixture,
            crate::perplexity::RowMeta {
                label,
                quant,
                size_bytes,
                scoreboard,
            },
            stdout,
        );
    }
    if let Some(dumps) = from_dumps {
        let (base, candidate) = match dumps.as_slice() {
            [base, candidate] => (base, candidate),
            _ => {
                return Err(
                    "perplexity_from_dumps_needs_two: pass --from-dumps BASE CAND".to_owned(),
                );
            }
        };
        let tokens_path = tokens.as_deref().ok_or_else(|| {
            "perplexity_tokens_required: --from-dumps needs --tokens IDS".to_owned()
        })?;
        return crate::perplexity::run_pair(
            base,
            candidate,
            tokens_path,
            crate::perplexity::RowMeta {
                label,
                quant,
                size_bytes,
                scoreboard,
            },
            stdout,
        );
    }

    let mut tool_args: Vec<OsString> = Vec::new();
    push_path(&mut tool_args, "--model", model);
    push_path(&mut tool_args, "--prompt", prompt);
    push_number(&mut tool_args, "--ctx-size", ctx_size);
    push_number(&mut tool_args, "--batch-size", batch_size);
    push_switch(&mut tool_args, "--kl-divergence", kl_divergence);
    push_path(&mut tool_args, "--kl-divergence-base", kl_divergence_base);
    push_switch(&mut tool_args, "--show-statistics", show_statistics);
    push_switch(&mut tool_args, "--no-ppl", no_ppl);
    push_number(&mut tool_args, "--output-frequency", output_frequency);
    push_number(&mut tool_args, "--save-frequency", save_frequency);
    push_path(&mut tool_args, "--in-file", in_file);
    push_number(&mut tool_args, "--nextn", nextn);
    tool_args.extend(extra);

    run(
        &binary.unwrap_or_else(|| PathBuf::from(PERPLEXITY_BIN)),
        &tool_args,
        stdout,
    )
}

/// Passthrough helpers: one optional `--flag value`, one bare `--flag`.
fn push_path(tool_args: &mut Vec<OsString>, flag: &str, path: Option<PathBuf>) {
    if let Some(path) = path {
        tool_args.push(OsString::from(flag));
        tool_args.push(path.into_os_string());
    }
}

fn push_number(tool_args: &mut Vec<OsString>, flag: &str, value: Option<u32>) {
    if let Some(value) = value {
        tool_args.push(OsString::from(flag));
        tool_args.push(OsString::from(value.to_string()));
    }
}

fn push_switch(tool_args: &mut Vec<OsString>, flag: &str, on: bool) {
    if on {
        tool_args.push(OsString::from(flag));
    }
}
#[cfg(all(test, unix))]
#[path = "llama_cli/tests.rs"]
mod tests;
