use std::collections::BTreeMap;
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

/// Default env file name under the data dir (same dir as `honkbox.toml`).
pub const ENV_FILE_NAME: &str = "honkbox.env";
/// Env var overriding the env file path.
pub const ENV_FILE_ENV: &str = "HONKBOX_ENV_FILE";

static LOADED: LazyLock<Mutex<BTreeMap<String, String>>> =
    LazyLock::new(|| Mutex::new(BTreeMap::new()));

fn store() -> &'static Mutex<BTreeMap<String, String>> {
    &LOADED
}

/// Look up a key: real process env wins, then the loaded env file.
pub fn get(name: &str) -> Option<String> {
    if let Ok(v) = std::env::var(name) {
        return Some(v);
    }
    store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .get(name)
        .cloned()
}

/// Resolve the env file path: explicit CLI arg > `HONKBOX_ENV_FILE` env (absolute,
/// non-empty) > default under `located_data_dir` (same location `honkbox.toml` lives in).
pub fn resolve_env_file(
    cli: Option<PathBuf>,
    env: Option<std::ffi::OsString>,
    located_data_dir: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(p) = cli {
        return Some(p);
    }
    if let Some(v) = env
        && !v.is_empty()
    {
        let p = PathBuf::from(&v);
        if p.is_absolute() {
            return Some(p);
        }
    }
    located_data_dir.map(|d| d.join(ENV_FILE_NAME))
}

/// Load a dotenv-style env file into the process env-file store. Existing process
/// env vars win at lookup time (`get` checks real env first). Lines: `KEY=VALUE`,
/// `#` comments, blank lines, optional `export ` prefix. Quotes (`"`/`'`) around
/// the value are stripped. Returns the number of keys stored. Missing file is not
/// an error (`Ok(0)`).
pub fn load_env_file(path: &Path) -> Result<usize, String> {
    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(e) => return Err(format!("read env file {}: {e}", path.display())),
    };
    let mut map = store()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut set = 0usize;
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line).trim();
        let Some((key, val)) = line.split_once('=') else {
            return Err(format!(
                "env file {}:{}: expected KEY=VALUE",
                path.display(),
                idx + 1
            ));
        };
        let key = key.trim();
        if key.is_empty() || !key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            return Err(format!(
                "env file {}:{}: invalid key {key:?}",
                path.display(),
                idx + 1
            ));
        }
        let val = strip_quotes(val.trim()).to_owned();
        // real env wins at lookup; store regardless so later lookups are consistent
        map.entry(key.to_owned()).or_insert(val);
        set += 1;
    }
    Ok(set)
}

fn strip_quotes(v: &str) -> &str {
    if v.len() >= 2 {
        let bytes = v.as_bytes();
        let first = bytes[0];
        let last = bytes[v.len() - 1];
        if (first == b'"' && last == b'"') || (first == b'\'' && last == b'\'') {
            return &v[1..v.len() - 1];
        }
    }
    v
}

/// Template content for a new env file. Names only, no secrets.
pub fn template() -> &'static str {
    "\
# honkbox environment file (dotenv-style: KEY=VALUE)
# Lives in the XDG state data dir alongside honkbox.toml.
# Real process environment variables win over values here.
# Keep this file private (it may contain secrets).
#
# Download provider tokens (names referenced by [downloads] *_token_env):
#HF_TOKEN=
#CIVITAI_TOKEN=
"
}

/// Create the env file template at `path` if it does not exist.
/// Returns `Ok(true)` if created, `Ok(false)` if it already existed.
pub fn init_env_file(path: &Path) -> Result<bool, String> {
    if path.exists() {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create env file dir {}: {e}", parent.display()))?;
    }
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("create env file {}: {e}", path.display()))?;
    f.write_all(template().as_bytes())
        .map_err(|e| format!("write env file {}: {e}", path.display()))?;
    // best-effort private perms on unix
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(true)
}
