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

/// Resolve the env file path: explicit CLI arg (relative or absolute) >
/// `HONKBOX_ENV_FILE` env (must be non-empty and absolute; a relative value is
/// silently ignored) > default under `located_data_dir` (same location `honkbox.toml` lives in).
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

/// Candidate env files in load order (first wins on duplicate keys): an explicit
/// CLI path (relative or absolute) or an absolute `HONKBOX_ENV_FILE` when set
/// (a relative env value is silently ignored), otherwise the repo/project folder
/// (`<repo_dir>/honkbox.env`, i.e. the current working directory) followed by the
/// XDG state data dir (`<data_dir>/honkbox.env`, same dir as `honkbox.toml`).
/// Duplicate paths are collapsed.
pub fn resolve_env_files(
    cli: Option<PathBuf>,
    env: Option<std::ffi::OsString>,
    located_data_dir: Option<&Path>,
    repo_dir: Option<&Path>,
) -> Vec<PathBuf> {
    if let Some(p) = cli {
        return vec![p];
    }
    if let Some(v) = env
        && !v.is_empty()
    {
        let p = PathBuf::from(&v);
        if p.is_absolute() {
            return vec![p];
        }
    }
    let mut files = Vec::with_capacity(2);
    if let Some(d) = repo_dir {
        files.push(d.join(ENV_FILE_NAME));
    }
    if let Some(d) = located_data_dir {
        let p = d.join(ENV_FILE_NAME);
        if !files.contains(&p) {
            files.push(p);
        }
    }
    files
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
# Real process env always wins. Values load into honkbox's in-memory env store (not exported):
# download-token lookups (config::get) see them; HONKBOX_* config loading reads process env.
# Keep this file private (it may contain secrets).
#
# Download provider tokens (names referenced by [downloads] *_token_env):
#HF_TOKEN=
#CIVITAI_TOKEN=
#GITHUB_TOKEN=
#MODELSCOPE_TOKEN=
#ZENODO_TOKEN=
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

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        honkbox_residency::scratch_dir(&format!("env-{name}")).expect("mkdir")
    }

    #[test]
    fn resolve_env_files_precedence_order() {
        let repo = Path::new("/repo");
        let data = Path::new("/data");
        let explicit = PathBuf::from("/explicit.env");

        assert_eq!(
            resolve_env_files(Some(explicit.clone()), None, Some(data), Some(repo)),
            vec![explicit]
        );
        let from_env = PathBuf::from("/from-env.env");
        assert_eq!(
            resolve_env_files(
                None,
                Some(from_env.clone().into_os_string()),
                Some(data),
                Some(repo)
            ),
            vec![from_env]
        );
        assert_eq!(
            resolve_env_files(None, None, Some(data), Some(repo)),
            vec![repo.join(ENV_FILE_NAME), data.join(ENV_FILE_NAME)]
        );
        // repo == data dir: collapse the duplicate
        assert_eq!(
            resolve_env_files(None, None, Some(repo), Some(repo)),
            vec![repo.join(ENV_FILE_NAME)]
        );
        // no repo dir: XDG only
        assert_eq!(
            resolve_env_files(None, None, Some(data), None),
            vec![data.join(ENV_FILE_NAME)]
        );
    }

    #[test]
    fn repo_file_wins_over_xdg_on_overlap() {
        let repo = temp_dir("repo-wins-repo");
        let xdg = temp_dir("repo-wins-xdg");
        let key = "HONKBOX_TEST_ENVFILE_REPO_WINS_8K2";
        fs::write(repo.join(ENV_FILE_NAME), format!("{key}=repo\n")).expect("write");
        fs::write(xdg.join(ENV_FILE_NAME), format!("{key}=xdg\n")).expect("write");
        let files = resolve_env_files(None, None, Some(&xdg), Some(&repo));
        for f in &files {
            load_env_file(f).expect("load");
        }
        assert_eq!(get(key).as_deref(), Some("repo"));
        let _ = fs::remove_dir_all(&repo);
        let _ = fs::remove_dir_all(&xdg);
    }

    #[test]
    fn loads_repo_only_and_xdg_only() {
        let repo = temp_dir("solo-repo");
        let xdg = temp_dir("solo-xdg");
        let k_repo = "HONKBOX_TEST_ENVFILE_SOLO_REPO_8K2";
        let k_xdg = "HONKBOX_TEST_ENVFILE_SOLO_XDG_8K2";
        fs::write(repo.join(ENV_FILE_NAME), format!("{k_repo}=repo\n")).expect("write");
        fs::write(xdg.join(ENV_FILE_NAME), format!("{k_xdg}=xdg\n")).expect("write");
        for f in resolve_env_files(None, None, Some(&xdg), Some(&repo)) {
            load_env_file(&f).expect("load");
        }
        assert_eq!(get(k_repo).as_deref(), Some("repo"));
        assert_eq!(get(k_xdg).as_deref(), Some("xdg"));
        let _ = fs::remove_dir_all(&repo);
        let _ = fs::remove_dir_all(&xdg);
    }

    #[test]
    fn real_env_wins_over_env_file() {
        let dir = temp_dir("real-env");
        let key = "PATH";
        let real = std::env::var(key).expect("PATH is set in the test environment");
        let path = dir.join(ENV_FILE_NAME);
        fs::write(&path, format!("{key}=file\n")).expect("write");
        load_env_file(&path).expect("load");
        // Real process env wins at lookup even though the file defines the key.
        assert_eq!(get(key), Some(real));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn explicit_env_file_wins_over_repo_and_xdg() {
        let repo = temp_dir("explicit-repo");
        let xdg = temp_dir("explicit-xdg");
        let explicit = temp_dir("explicit-file").join("custom.env");
        let key = "HONKBOX_TEST_ENVFILE_EXPLICIT_8K2";
        fs::write(repo.join(ENV_FILE_NAME), format!("{key}=repo\n")).expect("write");
        fs::write(xdg.join(ENV_FILE_NAME), format!("{key}=xdg\n")).expect("write");
        fs::write(&explicit, format!("{key}=explicit\n")).expect("write");
        let files = resolve_env_files(Some(explicit.clone()), None, Some(&xdg), Some(&repo));
        assert_eq!(files, vec![explicit.clone()]);
        for f in &files {
            load_env_file(f).expect("load");
        }
        assert_eq!(get(key).as_deref(), Some("explicit"));
        let _ = fs::remove_dir_all(&repo);
        let _ = fs::remove_dir_all(&xdg);
        let _ = fs::remove_dir_all(explicit.parent().expect("parent"));
    }
}
