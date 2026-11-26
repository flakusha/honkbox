use super::*;
use salvo::http::ResBody;
use std::sync::atomic::{AtomicU64, Ordering};
use tokio::sync::Mutex;

static ENV_LOCK: Mutex<()> = Mutex::const_new(());
static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

/// Restores the env override even when a test panics; the lock is held
/// separately by the test for its whole body.
struct EnvRestore(&'static str);

impl Drop for EnvRestore {
    fn drop(&mut self) {
        super::super::set_env_var(self.0, None);
    }
}

fn scratch(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "honkbox-shader-route-{}-{}-{tag}",
        std::process::id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

#[cfg(unix)]
fn fake_binary(tag: &str, script: &str) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;

    let dir = scratch(tag);
    let path = dir.join("validator");
    let staged = dir.join("validator.staged");
    std::fs::write(&staged, script).expect("fake validator");
    let mut perms = std::fs::metadata(&staged).expect("stat").permissions();
    perms.set_mode(0o755);
    std::fs::set_permissions(&staged, perms).expect("chmod");
    std::fs::rename(staged, &path).expect("rename");
    path
}

fn request(shader: &str, filename: Option<&str>) -> ShaderValidateRequest {
    ShaderValidateRequest {
        shader: shader.to_owned(),
        filename: filename.map(str::to_owned),
    }
}

fn body(response: Response) -> (StatusCode, serde_json::Value) {
    let status = response.status_code.unwrap_or(StatusCode::OK);
    let bytes = match response.body {
        ResBody::Once(bytes) => bytes.to_vec(),
        _ => Vec::new(),
    };
    (status, serde_json::from_slice(&bytes).unwrap_or_default())
}

#[tokio::test]
async fn an_absent_validator_is_a_named_501() {
    let _guard = ENV_LOCK.lock().await;
    let _restore = EnvRestore(SHADER_VALIDATOR_ENV);
    let missing = scratch("missing").join("no-such-validator");
    super::super::set_env_var(SHADER_VALIDATOR_ENV, Some(&missing.to_string_lossy()));
    let (status, value) =
        body(post_shader_validate(Ok(request("shader_type spatial;", None))).await);
    assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
    assert_eq!(value["error"]["code"], "shader_validator_unavailable");
    assert!(
        value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not installed")
    );
}

#[cfg(unix)]
#[tokio::test]
async fn a_diagnostic_from_the_validator_names_the_shader_and_line() {
    let _guard = ENV_LOCK.lock().await;
    let _restore = EnvRestore(SHADER_VALIDATOR_ENV);
    let bin = fake_binary(
        "diagnostic",
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'validator 2.0'; exit 0; fi\nprintf '%s\\n' \"$1:7: unexpected token\"\nexit 1\n",
    );
    let staged_dir = bin.parent().expect("parent").to_string_lossy().into_owned();
    super::super::set_env_var(SHADER_VALIDATOR_ENV, Some(&bin.to_string_lossy()));
    let (status, value) = body(
        post_shader_validate(Ok(request("shader_type spatial;", Some("hero.gdshader")))).await,
    );
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["valid"], false);
    assert_eq!(value["tool"], "shader_validator");
    assert_eq!(value["filename"], "hero.gdshader");
    assert_eq!(value["issues"][0]["file"], "hero.gdshader");
    assert_eq!(value["issues"][0]["line"], 7);
    assert_eq!(value["issues"][0]["message"], "unexpected token");
    assert!(!value.to_string().contains(&staged_dir), "{value}");
}

#[cfg(unix)]
#[tokio::test]
async fn a_clean_shader_returns_a_named_result() {
    let _guard = ENV_LOCK.lock().await;
    let _restore = EnvRestore(SHADER_VALIDATOR_ENV);
    let bin = fake_binary(
        "clean",
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo 'validator 2.0'; exit 0; fi\necho OK\n",
    );
    super::super::set_env_var(SHADER_VALIDATOR_ENV, Some(&bin.to_string_lossy()));
    let (status, value) =
        body(post_shader_validate(Ok(request("shader_type spatial;", None))).await);
    assert_eq!(status, StatusCode::OK, "{value}");
    assert_eq!(value["valid"], true);
    assert_eq!(value["version"], "2.0");
    assert_eq!(value["issues"], serde_json::json!([]));
}

#[cfg(unix)]
#[tokio::test]
async fn a_path_like_filename_is_a_named_400() {
    let _guard = ENV_LOCK.lock().await;
    let _restore = EnvRestore(SHADER_VALIDATOR_ENV);
    let bin = fake_binary("bad-name", "#!/bin/sh\necho 'validator 2.0'\n");
    super::super::set_env_var(SHADER_VALIDATOR_ENV, Some(&bin.to_string_lossy()));
    let (status, value) = body(
        post_shader_validate(Ok(request(
            "shader_type spatial;",
            Some("../evil.gdshader"),
        )))
        .await,
    );
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(value["error"]["code"], "invalid_shader_validate_request");
}
