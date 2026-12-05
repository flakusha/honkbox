use std::env;
use std::path::{Path, PathBuf};
use std::process::{exit, Command};

#[path = "lib.rs"]
mod native_lib_source;

fn die(message: &str) -> ! {
    eprintln!("native-lib-source: {message}");
    exit(2);
}

fn host_target() -> String {
    let output = Command::new("rustc")
        .arg("-vV")
        .output()
        .unwrap_or_else(|err| die(&format!("cannot read rustc host triple: {err}")));
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .find_map(|line| line.strip_prefix("host: "))
        .map(str::trim)
        .unwrap_or_else(|| die("rustc -vV has no host line"))
        .to_string()
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let crate_name = args.first().map(String::as_str).unwrap_or_else(|| {
        die("usage: native-lib-source <whisper|ort> [--backend-flags csv] -- <command> [args...]")
    });
    let separator = args
        .iter()
        .position(|arg| arg == "--")
        .unwrap_or_else(|| die("expected `--` before the cargo command"));
    let mut backend_flags = "cpu".to_string();
    let mut index = 1;
    while index < separator {
        if args[index] == "--backend-flags" {
            index += 1;
            if index >= separator {
                die("--backend-flags needs a value");
            }
            backend_flags = args[index].clone();
            index += 1;
        } else {
            die(&format!("unknown gate argument {}", args[index]));
        }
    }
    let command = args
        .get(separator + 1)
        .unwrap_or_else(|| die("missing command"));

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let repo_root = manifest_dir
        .parent()
        .and_then(Path::parent)
        .unwrap_or_else(|| die("tool crate is outside the repository"));
    let target = host_target();
    let spec = match crate_name {
        "whisper" => native_lib_source::whisper_spec(repo_root, &target, &backend_flags),
        "ort" => native_lib_source::ort_spec(repo_root, &target, &backend_flags),
        other => die(&format!("unknown crate {other:?}; expected whisper or ort")),
    };
    // validate BEFORE spawning the command: an invalid identity never reaches
    // a build script, a compiler, or a downloader.
    let selected = native_lib_source::select(&spec).unwrap_or_else(|err| die(&err));

    let mut child = Command::new(command);
    child.args(&args[separator + 2..]);
    if let Some(resolved) = selected {
        if crate_name == "ort" {
            child.env("ORT_LIB_PATH", resolved.root.join("lib"));
            child.env("ORT_SKIP_DOWNLOAD", "1");
            child.env("ORT_OFFLINE", "1");
            child.env(
                "ORT_PREFER_DYNAMIC_LINK",
                if resolved.kind == "shared" { "1" } else { "0" },
            );
        }
    }
    let status = child
        .status()
        .unwrap_or_else(|err| die(&format!("cannot execute {command}: {err}")));
    exit(status.code().unwrap_or(1));
}
