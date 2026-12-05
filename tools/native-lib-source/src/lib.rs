#![allow(dead_code)] // included as a module by build scripts; not all crates use every item

// Shared, dependency-free selector for honkbox's material native link sources.
// Included by the whisper-rs-sys vendor patch and linked by the ort gate binary.
// Anything outside `vendor` must carry a complete identity manifest; no fallback.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

pub const MANIFEST_FILE: &str = "honkbox-lib-identity.toml";

const REQUIRED_FIELDS: [&str; 8] = [
    "source_rev",
    "patch_hashes",
    "target_triple",
    "kind",
    "library_checksums",
    "abi_sentinel",
    "header_sha256",
    "backend_flags",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Source {
    Vendor,
    Pinned(PathBuf),
    System(PathBuf),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub source: Source,
    pub root: PathBuf,
    pub kind: String,
    pub libraries: Vec<String>,
}

pub struct Spec {
    pub env_name: String,
    pub patch_files: Vec<String>,
    pub header_rel: String,
    pub repo_root: PathBuf,
    pub target: String,
    pub backend_flags: String,
}

pub fn whisper_spec(repo_root: &Path, target: &str, backend_flags: &str) -> Spec {
    Spec {
        env_name: "HONKBOX_WHISPER_LINK_SOURCE".into(),
        patch_files: vec![
            "2000-localize-whisper-ggml.patch".into(),
            "2100-rename-whisper-vk-instance.patch".into(),
            "2101-rename-whisper-ggml-comdat.patch".into(),
            "2200-whisper-link-source.patch".into(),
        ],
        header_rel: "include/whisper.h".into(),
        repo_root: repo_root.to_path_buf(),
        target: target.into(),
        backend_flags: backend_flags.into(),
    }
}

pub fn ort_spec(repo_root: &Path, target: &str, backend_flags: &str) -> Spec {
    Spec {
        env_name: "HONKBOX_ORT_LINK_SOURCE".into(),
        // ort-sys is the published tarball: no vendor_patches entry exists and
        // adding one would rewrite Cargo.lock, which this lane must not do.
        patch_files: Vec::new(),
        header_rel: "include/onnxruntime_c_api.h".into(),
        repo_root: repo_root.to_path_buf(),
        target: target.into(),
        backend_flags: backend_flags.into(),
    }
}

pub fn select(spec: &Spec) -> Result<Option<Resolved>, String> {
    let raw = match env::var(&spec.env_name) {
        Ok(value) => value,
        Err(env::VarError::NotPresent) => return Ok(None),
        Err(err) => return Err(format!("{} is not readable: {err}", spec.env_name)),
    };
    resolve_value(spec, &raw)
}

pub fn resolve_value(spec: &Spec, raw: &str) -> Result<Option<Resolved>, String> {
    if raw == "vendor" {
        return Ok(None);
    }
    let (source, path) = if let Some(path) = raw.strip_prefix("pinned:") {
        (Source::Pinned(PathBuf::new()), path)
    } else if let Some(path) = raw.strip_prefix("system:") {
        (Source::System(PathBuf::new()), path)
    } else {
        return Err(format!(
            "{} must be unset, vendor, pinned:<absolute-dir> or system:<absolute-prefix>, got {raw:?}",
            spec.env_name
        ));
    };
    if path.is_empty() {
        return Err(format!("{} path is empty in {raw:?}", spec.env_name));
    }
    let given = PathBuf::from(path);
    if !given.is_absolute() {
        return Err(format!(
            "{} path must be absolute, got {path:?}",
            spec.env_name
        ));
    }
    let root = fs::canonicalize(&given)
        .map_err(|err| format!("{} path {path:?} is unusable: {err}", spec.env_name))?;
    if !root.is_dir() {
        return Err(format!(
            "{} path {path:?} is not a directory",
            spec.env_name
        ));
    }
    let resolved = validate(spec, source, root)?;
    Ok(Some(resolved))
}

fn validate(spec: &Spec, source: Source, root: PathBuf) -> Result<Resolved, String> {
    let manifest_path = root.join(MANIFEST_FILE);
    let manifest = fs::read_to_string(&manifest_path).map_err(|err| {
        format!(
            "missing identity manifest {}: {err}",
            manifest_path.display()
        )
    })?;
    let fields = parse_manifest(&manifest_path, &manifest)?;
    for field in REQUIRED_FIELDS {
        match fields.get(field) {
            None => {
                return Err(format!(
                    "identity manifest {} has no {field}",
                    manifest_path.display()
                ))
            }
            Some(value) if value.is_empty() && field != "patch_hashes" => {
                return Err(format!(
                    "identity manifest {} has empty {field}",
                    manifest_path.display()
                ));
            }
            Some(_) => {}
        }
    }

    let rev = &fields["source_rev"];
    if rev.chars().any(char::is_whitespace) || rev.len() > 128 {
        return Err(format!("invalid source_rev {rev:?}"));
    }

    let recorded_patches = split(&fields["patch_hashes"]);
    if recorded_patches.len() != spec.patch_files.len() {
        return Err(format!(
            "patch_hashes has {} entries; crate expects {}",
            recorded_patches.len(),
            spec.patch_files.len()
        ));
    }
    for (file, declared) in spec.patch_files.iter().zip(recorded_patches) {
        if !is_sha256(declared) {
            return Err(format!(
                "patch hash for {file} is not a sha256 digest: {declared:?}"
            ));
        }
        let patch_path = spec.repo_root.join("vendor_patches").join(file);
        let bytes = fs::read(&patch_path)
            .map_err(|err| format!("cannot verify patch {}: {err}", patch_path.display()))?;
        let actual = sha256(&bytes);
        if actual != declared {
            return Err(format!(
                "patch hash mismatch for {file}: manifest says {declared}, file is {actual}"
            ));
        }
    }

    if fields["target_triple"] != spec.target {
        return Err(format!(
            "target_triple mismatch: identity says {}, build target is {}",
            fields["target_triple"], spec.target
        ));
    }
    let kind = fields["kind"].as_str();
    if kind != "static" && kind != "shared" {
        return Err(format!("kind must be static or shared, got {kind:?}"));
    }

    let lib_dir = root.join("lib");
    let mut libraries = Vec::new();
    for entry in split(&fields["library_checksums"]) {
        let (name, declared) = entry.split_once(':').ok_or_else(|| {
            format!("library_checksums entry {entry:?} must be <filename>:<sha256>")
        })?;
        let (name, declared) = (name.trim(), declared.trim());
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name == "."
            || name == ".."
        {
            return Err(format!("invalid library filename {name:?}"));
        }
        if !is_sha256(declared) {
            return Err(format!(
                "library hash for {name} is not a sha256 digest: {declared:?}"
            ));
        }
        let path = lib_dir.join(name);
        let bytes = fs::read(&path)
            .map_err(|err| format!("cannot verify library {}: {err}", path.display()))?;
        let actual = sha256(&bytes);
        if actual != declared {
            return Err(format!(
                "library checksum mismatch for {name}: manifest says {declared}, file is {actual}"
            ));
        }
        libraries.push(name.to_string());
    }
    if libraries.is_empty() {
        return Err("library_checksums must name at least one library".into());
    }

    let header_path = root.join(&spec.header_rel);
    let header = fs::read(&header_path)
        .map_err(|err| format!("missing ABI header {}: {err}", header_path.display()))?;
    let actual_header = sha256(&header);
    if actual_header != fields["header_sha256"] {
        return Err(format!(
            "header_sha256 mismatch for {}: manifest says {}, file is {actual_header}",
            header_path.display(),
            fields["header_sha256"]
        ));
    }
    let sentinel = &fields["abi_sentinel"];
    if !String::from_utf8_lossy(&header).contains(sentinel) {
        return Err(format!(
            "abi_sentinel {sentinel:?} not found in {}",
            header_path.display()
        ));
    }

    let declared_flags: BTreeSet<&str> = split(&fields["backend_flags"]).into_iter().collect();
    let expected_flags: BTreeSet<&str> = split(&spec.backend_flags).into_iter().collect();
    if declared_flags != expected_flags {
        return Err(format!(
            "backend_flags mismatch: identity has {:?}, build expects {:?}",
            declared_flags, expected_flags
        ));
    }

    Ok(Resolved {
        source,
        root,
        kind: kind.into(),
        libraries,
    })
}

fn parse_manifest(
    path: &Path,
    text: &str,
) -> Result<std::collections::BTreeMap<String, String>, String> {
    let mut fields = std::collections::BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| format!("{} line {} has no '='", path.display(), index + 1))?;
        let key = key.trim();
        let value = value.trim().trim_matches('"');
        if fields.insert(key.to_string(), value.to_string()).is_some() {
            return Err(format!("{} has duplicate key {key}", path.display()));
        }
    }
    Ok(fields)
}

fn split(value: &str) -> Vec<&str> {
    value
        .split(',')
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .collect()
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

pub fn emit_cargo_links(resolved: &Resolved) {
    println!(
        "cargo:rustc-link-search=native={}",
        resolved.root.join("lib").display()
    );
    for name in &resolved.libraries {
        let stem = Path::new(name)
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or(name);
        let stem = stem
            .strip_prefix("lib")
            .filter(|s| !s.is_empty())
            .unwrap_or(stem);
        println!("cargo:rustc-link-lib={}={}", resolved.kind, stem);
    }
}

// std-only SHA-256: the selector runs inside build scripts and must not add
// build-dependencies (a Cargo.lock change is forbidden on this lane).
pub fn sha256(input: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h = [
        0x6a09e667u32,
        0xbb67ae85,
        0x3c6ef372,
        0xa54ff53a,
        0x510e527f,
        0x9b05688c,
        0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (input.len() as u64).wrapping_mul(8);
    let mut padded = input.to_vec();
    padded.push(0x80);
    while padded.len() % 64 != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in w[..16].iter_mut().enumerate() {
            let bytes: [u8; 4] = chunk[i * 4..i * 4 + 4].try_into().expect("chunk word");
            *word = u32::from_be_bytes(bytes);
        }
        for i in 16..64 {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d) = (h[0], h[1], h[2], h[3]);
        let (mut e, mut f, mut g, mut hh) = (h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    h.iter().map(|word| format!("{word:08x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_dir() -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = env::temp_dir().join(format!("honkbox-link-source-{nanos}"));
        fs::create_dir_all(dir.join("lib")).expect("fixture lib dir");
        fs::create_dir_all(dir.join("include")).expect("fixture include dir");
        dir
    }

    #[test]
    fn sha256_matches_known_vector() {
        assert_eq!(
            sha256(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn valid_identity_resolves_and_bad_fields_fail_closed() {
        let dir = fixture_dir();
        let lib = b"fake static archive";
        let header = b"#define ONNX_RUNTIME_C_API_H\nOrtGetApiBase();\n";
        fs::write(dir.join("lib/libonnxruntime.a"), lib).expect("fixture lib");
        fs::write(dir.join("include/onnxruntime_c_api.h"), header).expect("fixture header");
        let manifest = format!(
            "source_rev = 0123456789abcdef\npatch_hashes = \ntarget_triple = test-target\nkind = static\nlibrary_checksums = libonnxruntime.a:{}\nabi_sentinel = OrtGetApiBase\nheader_sha256 = {}\nbackend_flags = cpu\n",
            sha256(lib),
            sha256(header)
        );
        fs::write(dir.join(MANIFEST_FILE), manifest).expect("fixture manifest");
        let spec = ort_spec(&dir, "test-target", "cpu");
        let value = format!("system:{}", dir.display());
        let resolved = resolve_value(&spec, &value)
            .expect("valid identity")
            .expect("system");
        assert_eq!(resolved.kind, "static");
        assert_eq!(resolved.libraries, ["libonnxruntime.a"]);

        let bad_value = format!("system:{}", dir.join("missing").display());
        assert!(resolve_value(&spec, &bad_value).is_err());
        assert!(resolve_value(&spec, "relative/path").is_err());
        assert!(resolve_value(&spec, "pinned").is_err());
        assert_eq!(resolve_value(&spec, "vendor").expect("vendor"), None);
    }
}
