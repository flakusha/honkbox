use super::file::FileDownloads;

/// Resolved `[downloads]` settings: default token env-var NAMES for provider
/// auth. Values (secrets) are read from those env vars at fetch time; only
/// the NAMES are stored here and in logs/docs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[allow(clippy::struct_field_names)] // every field is a `<provider>_token_env` name
pub struct DownloadsConfig {
    /// Env-var NAME holding the Hugging Face bearer token used for `hf`
    /// downloads when a request omits `token_env`.
    pub hf_token_env: Option<String>,
    /// Env-var NAME holding the Civitai API token used for direct downloads
    /// whose URL host is `civitai.com` (or a subdomain) when a request omits
    /// `token_env`.
    pub civitai_token_env: Option<String>,
    /// Env-var NAME holding the GitHub token used for `github_release`
    /// downloads when a request omits `token_env`. Optional: public
    /// release assets need no credential; the token only widens access
    /// to private repositories and the authenticated API rate limit.
    pub github_token_env: Option<String>,
    /// Env-var NAME holding the `ModelScope` token used for `model_scope`
    /// downloads when a request omits `token_env`. Optional: public
    /// repos need no credential; the token only enables private repos.
    pub modelscope_token_env: Option<String>,
    /// Env-var NAME holding the `Zenodo` token used for `zenodo`
    /// downloads when a request omits `token_env`. Optional: public
    /// records need no credential; the token only widens access
    /// (restricted records / authenticated rate limits).
    pub zenodo_token_env: Option<String>,
}

/// Resolve `[downloads]` token env-var names: file values, then env overrides.
/// An empty/whitespace env value is ignored (keeps the file/default). The
/// resolved value is an env-var NAME only; the secret itself is never read here.
pub(super) fn downloads_settings(
    file: &FileDownloads,
    hf_env: Option<&str>,
    civitai_env: Option<&str>,
    github_env: Option<&str>,
    modelscope_env: Option<&str>,
    zenodo_env: Option<&str>,
) -> Result<DownloadsConfig, String> {
    let mut cfg = DownloadsConfig {
        hf_token_env: clean_name(file.hf_token_env.as_deref(), "[downloads] hf_token_env")?,
        civitai_token_env: clean_name(
            file.civitai_token_env.as_deref(),
            "[downloads] civitai_token_env",
        )?,
        github_token_env: clean_name(
            file.github_token_env.as_deref(),
            "[downloads] github_token_env",
        )?,
        modelscope_token_env: clean_name(
            file.modelscope_token_env.as_deref(),
            "[downloads] modelscope_token_env",
        )?,
        zenodo_token_env: clean_name(
            file.zenodo_token_env.as_deref(),
            "[downloads] zenodo_token_env",
        )?,
    };
    if let Some(v) = clean_name(hf_env, "HONKBOX_DOWNLOADS_HF_TOKEN_ENV")? {
        cfg.hf_token_env = Some(v);
    }
    if let Some(v) = clean_name(civitai_env, "HONKBOX_DOWNLOADS_CIVITAI_TOKEN_ENV")? {
        cfg.civitai_token_env = Some(v);
    }
    if let Some(v) = clean_name(github_env, "HONKBOX_DOWNLOADS_GITHUB_TOKEN_ENV")? {
        cfg.github_token_env = Some(v);
    }
    if let Some(v) = clean_name(modelscope_env, "HONKBOX_DOWNLOADS_MODELSCOPE_TOKEN_ENV")? {
        cfg.modelscope_token_env = Some(v);
    }
    if let Some(v) = clean_name(zenodo_env, "HONKBOX_DOWNLOADS_ZENODO_TOKEN_ENV")? {
        cfg.zenodo_token_env = Some(v);
    }
    Ok(cfg)
}

fn clean_name(v: Option<&str>, key: &str) -> Result<Option<String>, String> {
    let Some(v) = v else { return Ok(None) };
    let v = v.trim();
    if v.is_empty() {
        return Ok(None);
    }
    let mut bytes = v.bytes();
    let first_ok = bytes
        .next()
        .is_some_and(|b| b.is_ascii_uppercase() || b == b'_');
    let rest_ok = bytes.all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    if first_ok && rest_ok {
        Ok(Some(v.to_owned()))
    } else {
        Err(format!(
            "{key} must be an env-var NAME matching [A-Z_][A-Z0-9_]*, got {v:?}"
        ))
    }
}
