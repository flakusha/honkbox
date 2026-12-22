use super::{
    AliasRow, Db, EntryOverride, SCHEMA_VERSION, db_path_from, env_db_path, kind_str, parse_kind,
    set_db_override,
};
use crate::{CatalogEntry, ModelKind};
use std::path::PathBuf;

fn temp_dir(tag: &str) -> PathBuf {
    honkbox_residency::bucket_dir(&format!("db-test-{}-{tag}", std::process::id()))
        .expect("create tempdir")
}

fn temp_db(tag: &str) -> PathBuf {
    temp_dir(tag).join("registry.sqlite3")
}

fn entry(slug: &str, kind: ModelKind, path: &str, bytes: u64) -> CatalogEntry {
    CatalogEntry {
        slug: slug.into(),
        kind,
        category: "checkpoints".into(),
        path: path.into(),
        bytes,
        metadata: None,
        detection: None,
        components: Vec::new(),
    }
}

fn split_components(tag: &str) -> Vec<crate::split_gguf::SplitGgufComponent> {
    let dir = temp_dir(tag);
    (1..=2)
        .map(|i| crate::split_gguf::SplitGgufComponent {
            path: dir.join(format!("model-{i:05}").as_str()),
            slug: format!("llm:model-{i:05}"),
            bytes: 100 * u64::from(i),
            part_index: i,
            part_total: 2,
        })
        .collect()
}

fn real_file(tag: &str, name: &str) -> String {
    let p = temp_dir(tag).join(name);
    std::fs::write(&p, b"x").expect("write");
    p.to_string_lossy().into_owned()
}

#[test]
fn roundtrip_upsert_load_prune() {
    let tag = "roundtrip";
    let db = Db::open(&temp_db(tag)).expect("open");
    assert_eq!(db.count(), 0);
    let live = real_file(tag, "a.safetensors");
    let gone = format!("{live}.missing");
    let mut entries = vec![
        entry("comfy:a.safetensors", ModelKind::Sd, &live, 111),
        entry("comfy:b.safetensors", ModelKind::Lora, &gone, 222),
        entry("llm:sub/c.gguf", ModelKind::Llm, "/nowhere/c.gguf", 333),
    ];
    // The grouped split-GGUF entry carries its per-part components; they
    // must survive store → load (offline fallback reports completeness).
    let mut grouped = entry("llm:split/d.gguf", ModelKind::Llm, "/nowhere/d.gguf", 600);
    grouped.components = split_components(tag);
    entries.push(grouped);
    db.upsert_entries(&entries, 1_700_000).expect("upsert");
    assert_eq!(db.count(), 4);
    // Upsert is keyed by slug: re-inserting updates in place.
    db.upsert_entries(
        &[entry("comfy:a.safetensors", ModelKind::Sd, &live, 999)],
        1_700_001,
    )
    .expect("re-upsert");
    assert_eq!(db.count(), 4);
    let loaded = db.load_entries().expect("load");
    assert_eq!(loaded.len(), 4);
    assert_eq!(loaded[0].slug, "comfy:a.safetensors"); // slug-sorted
    assert_eq!(loaded[0].bytes, 999);
    assert_eq!(loaded[0].kind, ModelKind::Sd);
    // Ungrouped entries carry no components; the grouped set round-trips.
    assert!(loaded.iter().all(|e| e.metadata.is_none()));
    assert!(loaded[0].components.is_empty(), "components are empty");
    assert_eq!(loaded[2].slug, "llm:split/d.gguf");
    assert_eq!(loaded[2].components, split_components(tag));
    let pruned = db.prune_missing_roots().expect("prune");
    assert_eq!(pruned, 3); // nonexistent paths only
    std::fs::remove_file(&live).expect("rm");
    assert_eq!(db.prune_missing_roots().expect("prune2"), 1);
    assert_eq!(db.count(), 0);
}

#[test]
fn model_kind_strings_roundtrip_all_new_variants() {
    let db = Db::open(&temp_db("kind-strings")).expect("open");
    let kinds = [
        ModelKind::TextEncoder,
        ModelKind::Tae,
        ModelKind::VisionProjector,
        ModelKind::SpeculativeDecoder,
        ModelKind::Upscaler,
        ModelKind::ControlLora,
        ModelKind::IpAdapter,
        ModelKind::Unknown,
    ];
    let entries: Vec<CatalogEntry> = kinds
        .iter()
        .enumerate()
        .map(|(index, kind)| {
            entry(
                &format!("comfy:{index}"),
                *kind,
                &format!("/models/{index}"),
                1,
            )
        })
        .collect();
    db.upsert_entries(&entries, 1).expect("upsert");
    let loaded = db.load_entries().expect("load");
    assert_eq!(loaded.len(), kinds.len());
    for (entry, expected) in loaded.iter().zip(&kinds) {
        assert_eq!(entry.kind, *expected, "{}", entry.slug);
        let wire = serde_json::to_string(expected).expect("serialize kind");
        assert_eq!(
            kind_str(*expected),
            wire.trim_matches('"'),
            "{}",
            entry.slug
        );
    }
    assert_eq!(parse_kind("future-kind"), ModelKind::Unknown);
}

#[test]
fn schema_version_from_empty() {
    let path = temp_db("fromempty");
    let db = Db::open(&path).expect("open");
    let v: String = db
        .conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'schema_version'",
            [],
            |r| r.get(0),
        )
        .expect("version row");
    assert_eq!(v, SCHEMA_VERSION.to_string());
    // Older schema is dropped and recreated at the current version.
    db.conn
        .execute_batch(
            "DROP TABLE entries; INSERT OR REPLACE INTO meta VALUES ('schema_version', '0');",
        )
        .expect("downgrade");
    drop(db);
    let db = Db::open(&path).expect("reopen");
    assert_eq!(db.count(), 0);
    db.upsert_entries(&[entry("llm:x.gguf", ModelKind::Llm, "/x", 1)], 5)
        .expect("upsert");
    assert_eq!(db.count(), 1);
}

#[test]
fn disabled_mode_is_no_op() {
    use std::ffi::OsString;
    assert_eq!(db_path_from(Some("off".into()), None), None);
    assert_eq!(db_path_from(Some(OsString::new()), None), None);
    assert_eq!(
        db_path_from(
            Some("/tmp/honkbox/db-test-envpath.sqlite3".into()),
            Some(PathBuf::from("/default/ignored"))
        ),
        Some(PathBuf::from("/tmp/honkbox/db-test-envpath.sqlite3"))
    );
    // Unset env: the injected default wins when absolute; a relative or
    // missing default disables rather than landing in an arbitrary cwd.
    assert_eq!(
        db_path_from(None, Some(PathBuf::from("/home/u/registry.sqlite3"))),
        Some(PathBuf::from("/home/u/registry.sqlite3"))
    );
    assert_eq!(db_path_from(None, None), None);
    assert_eq!(
        db_path_from(None, Some(PathBuf::from("rel/db.sqlite3"))),
        None
    );
    // Override wins over env/default; `set_db_override(None)` disables.
    set_db_override(Some(PathBuf::from("/tmp/honkbox/db-override.sqlite3")));
    assert_eq!(
        env_db_path(Some(PathBuf::from("/default/registry.sqlite3"))),
        Some(PathBuf::from("/tmp/honkbox/db-override.sqlite3"))
    );
    set_db_override(None);
    assert_eq!(env_db_path(None), None);
    set_db_override(None::<PathBuf>); // restore env-driven resolution
}

#[test]
fn bindings_roundtrip_and_orphan_prune() {
    let tag = "bindings";
    let db = Db::open(&temp_db(tag)).expect("open");
    let live = real_file(tag, "m.gguf");
    db.upsert_entries(&[entry("llm:m.gguf", ModelKind::Llm, &live, 10)], 1)
        .expect("upsert");
    db.sync_bindings(
        &[AliasRow {
            alias: "qwen3-embed".into(),
            slug: "llm:m.gguf".into(),
        }],
        &[EntryOverride {
            slug: "llm:m.gguf".into(),
            capabilities_json: r#"{"chat":false,"embeddings":true}"#.into(),
        }],
    )
    .expect("sync");
    let (aliases, overrides) = db.load_bindings().expect("load");
    assert_eq!(
        aliases,
        vec![AliasRow {
            alias: "qwen3-embed".into(),
            slug: "llm:m.gguf".into(),
        }]
    );
    assert_eq!(overrides.len(), 1);
    assert_eq!(overrides[0].slug, "llm:m.gguf");
    assert_eq!(
        overrides[0].capabilities_json,
        r#"{"chat":false,"embeddings":true}"#
    );

    // Replace-all: an emptied config clears the tables.
    db.sync_bindings(&[], &[]).expect("clear");
    let (aliases, overrides) = db.load_bindings().expect("load empty");
    assert_eq!(aliases.len(), 0);
    assert_eq!(overrides.len(), 0);

    // Bindings whose slug has no cached entry are not served.
    db.sync_bindings(
        &[AliasRow {
            alias: "orphan".into(),
            slug: "llm:gone.gguf".into(),
        }],
        &[EntryOverride {
            slug: "llm:gone.gguf".into(),
            capabilities_json: "{}".into(),
        }],
    )
    .expect("sync orphan");
    let (aliases, overrides) = db.load_bindings().expect("load orphans");
    assert_eq!(aliases.len(), 0);
    assert_eq!(overrides.len(), 0);
}

#[test]
fn corrupted_db_file_is_recreated() {
    let path = temp_db("corrupt");
    std::fs::write(&path, b"definitely not a sqlite db").expect("corrupt");
    let db = Db::open(&path).expect("recreate");
    assert_eq!(db.count(), 0);
    db.upsert_entries(&[entry("llm:y.gguf", ModelKind::Llm, "/y", 2)], 7)
        .expect("upsert");
    assert_eq!(db.count(), 1);
}

fn provenance(slug: &str, probed_at: u64) -> crate::provenance::ProvenanceRecord {
    crate::provenance::ProvenanceRecord {
        slug: slug.into(),
        schema_version: crate::provenance::PROVENANCE_SCHEMA_VERSION,
        probe_version: crate::provenance::PROBE_VERSION,
        probed_at,
        file_size: 42,
        file_sha256: None,
        provider: "user_supplied".into(),
        repo_id: None,
        revision: None,
        source_path: None,
        declared_name: None,
        architecture: None,
        base_model: None,
        identity_status: crate::provenance::IdentityStatus::Unknown,
        confidence: crate::provenance::Confidence::Unknown,
        reason_code: "no_evidence".into(),
        evidence: vec!["hf_cache_path".into()],
        conversion: None,
    }
}

#[test]
fn provenance_roundtrip_is_slug_sorted() {
    let path = temp_db("prov-roundtrip");
    let db = Db::open(&path).expect("open");
    assert_eq!(
        db.load_provenance().expect("load empty"),
        Vec::<crate::provenance::ProvenanceRecord>::new()
    );
    db.upsert_provenance(&[
        provenance("z:model.gguf", 22),
        provenance("a:model.gguf", 11),
    ])
    .expect("upsert");
    let loaded = db.load_provenance().expect("load");
    assert_eq!(loaded.len(), 2);
    assert_eq!(loaded[0].slug, "a:model.gguf");
    assert_eq!(loaded[0].probed_at, 11);
    assert_eq!(loaded[1].slug, "z:model.gguf");
    assert_eq!(loaded[1].probed_at, 22);
    drop(db);
    let db = Db::open(&path).expect("reopen");
    assert_eq!(db.load_provenance().expect("reload"), loaded);
}

#[test]
fn provenance_invalidated_on_path_change() {
    let tag = "prov-path";
    let db = Db::open(&temp_db(tag)).expect("open");
    let first = real_file(tag, "first.gguf");
    db.upsert_entries(&[entry("llm:m.gguf", ModelKind::Llm, &first, 10)], 1)
        .expect("upsert");
    db.upsert_provenance(&[provenance("llm:m.gguf", 7)])
        .expect("provenance");
    assert_eq!(db.load_provenance().expect("load").len(), 1);
    let second = real_file(tag, "second.gguf");
    db.upsert_entries(&[entry("llm:m.gguf", ModelKind::Llm, &second, 10)], 2)
        .expect("path change");
    assert_eq!(
        db.load_provenance().expect("after path change"),
        Vec::<crate::provenance::ProvenanceRecord>::new()
    );
}

#[test]
fn provenance_invalidated_on_byte_change() {
    let tag = "prov-bytes";
    let path = real_file(tag, "m.gguf");
    let db = Db::open(&temp_db(tag)).expect("open");
    db.upsert_entries(&[entry("llm:m.gguf", ModelKind::Llm, &path, 10)], 1)
        .expect("upsert");
    db.upsert_provenance(&[provenance("llm:m.gguf", 7)])
        .expect("provenance");
    assert_eq!(db.load_provenance().expect("load").len(), 1);
    db.upsert_entries(&[entry("llm:m.gguf", ModelKind::Llm, &path, 11)], 2)
        .expect("byte change");
    assert_eq!(
        db.load_provenance().expect("after byte change"),
        Vec::<crate::provenance::ProvenanceRecord>::new()
    );
}

/// A same-size in-place replacement moves the file's mtime even though
/// path/bytes/kind are identical; the stamp comparison must invalidate the
/// old verdict. (std has no mtime setter, so the rewrite itself moves it.)
#[test]
fn provenance_invalidated_on_same_size_mtime_change() {
    let tag = "prov-mtime";
    let dir = temp_dir(tag);
    let path = dir.join("m.gguf");
    std::fs::write(&path, b"aaa").expect("write v1");
    let path_str = path.to_string_lossy().into_owned();
    let db = Db::open(&temp_db(tag)).expect("open");
    db.upsert_entries(&[entry("llm:m.gguf", ModelKind::Llm, &path_str, 3)], 1)
        .expect("upsert");
    db.upsert_provenance(&[provenance("llm:m.gguf", 7)])
        .expect("provenance");
    assert_eq!(db.load_provenance().expect("load").len(), 1);
    std::thread::sleep(std::time::Duration::from_millis(5));
    std::fs::write(&path, b"bbb").expect("write v2");
    db.upsert_entries(&[entry("llm:m.gguf", ModelKind::Llm, &path_str, 3)], 2)
        .expect("same-size replacement");
    assert_eq!(
        db.load_provenance().expect("after same-size replacement"),
        Vec::<crate::provenance::ProvenanceRecord>::new()
    );
}

#[test]
fn provenance_invalidated_on_kind_reclassification() {
    let tag = "prov-kind";
    let path = real_file(tag, "m.gguf");
    let db = Db::open(&temp_db(tag)).expect("open");
    db.upsert_entries(&[entry("llm:m.gguf", ModelKind::Llm, &path, 10)], 1)
        .expect("upsert");
    db.upsert_provenance(&[provenance("llm:m.gguf", 7)])
        .expect("provenance");
    assert_eq!(db.load_provenance().expect("load").len(), 1);
    db.upsert_entries(&[entry("llm:m.gguf", ModelKind::TextEncoder, &path, 10)], 2)
        .expect("same-size reclassification");
    assert_eq!(
        db.load_provenance().expect("after reclassification"),
        Vec::<crate::provenance::ProvenanceRecord>::new()
    );
    assert_eq!(
        db.load_entries().expect("entries")[0].kind,
        ModelKind::TextEncoder
    );
}

#[test]
fn provenance_deleted_on_prune() {
    let tag = "prov-prune";
    let db = Db::open(&temp_db(tag)).expect("open");
    let gone = temp_dir(tag)
        .join("gone.gguf")
        .to_string_lossy()
        .into_owned();
    db.upsert_entries(&[entry("llm:gone.gguf", ModelKind::Llm, &gone, 1)], 1)
        .expect("upsert");
    db.upsert_provenance(&[provenance("llm:gone.gguf", 9)])
        .expect("provenance");
    assert_eq!(db.prune_missing_roots().expect("prune"), 1);
    assert_eq!(
        db.load_provenance().expect("after prune"),
        Vec::<crate::provenance::ProvenanceRecord>::new()
    );
}

#[test]
fn v3_schema_migrates_components_column_in_place() {
    let path = temp_db("v3-migrate");
    {
        let db = Db::open(&path).expect("open");
        db.upsert_entries(&[entry("llm:v3.gguf", ModelKind::Llm, "/v3.gguf", 7)], 9)
            .expect("seed");
        // Downgrade the row to the pre-components schema (drop the column).
        db.conn
            .execute_batch(
                "DROP TABLE entries; CREATE TABLE entries (
                     slug TEXT PRIMARY KEY, kind TEXT NOT NULL, category TEXT NOT NULL,
                     path TEXT NOT NULL, bytes INTEGER NOT NULL, size_ts INTEGER NOT NULL);
                 INSERT INTO entries VALUES ('llm:v3.gguf', 'llm', 'checkpoints', '/v3.gguf', 7, 9);
                 INSERT OR REPLACE INTO meta VALUES ('schema_version', 3);",
            )
            .expect("downgrade to v3");
    }
    let db = Db::open(&path).expect("reopen");
    let v: String = db
        .conn
        .query_row(
            "SELECT value FROM meta WHERE key = 'schema_version'",
            [],
            |r| r.get(0),
        )
        .expect("version row");
    assert_eq!(v, SCHEMA_VERSION.to_string());
    let loaded = db.load_entries().expect("load");
    assert_eq!(loaded.len(), 1);
    assert_eq!(loaded[0].slug, "llm:v3.gguf");
    assert!(loaded[0].components.is_empty(), "components are empty"); // absent column → empty vec
}

#[test]
fn old_schema_rebuild_has_no_provenance() {
    let path = temp_db("prov-old-schema");
    let db = Db::open(&path).expect("open");
    db.upsert_provenance(&[provenance("llm:old.gguf", 3)])
        .expect("provenance");
    assert_eq!(db.load_provenance().expect("load").len(), 1);
    db.conn
        .execute_batch(
            "DROP TABLE entries; INSERT OR REPLACE INTO meta VALUES ('schema_version', '0');",
        )
        .expect("downgrade");
    drop(db);
    let db = Db::open(&path).expect("reopen");
    assert_eq!(db.count(), 0);
    assert_eq!(
        db.load_provenance().expect("after rebuild"),
        Vec::<crate::provenance::ProvenanceRecord>::new()
    );
}
