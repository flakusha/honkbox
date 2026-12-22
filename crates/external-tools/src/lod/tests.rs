//! In-memory tests: every case owns only local [`LodSet`] data. No paths,
//! ports, globals, or ordering dependence.

use super::*;

fn hash_a() -> String {
    "a".repeat(64)
}

fn hash_b() -> String {
    "b".repeat(64)
}

fn slots() -> Vec<String> {
    vec!["body".to_owned(), "trim".to_owned()]
}

fn level(name: &str, triangles: u64, hash: String, decimation: Option<Decimation>) -> LodLevel {
    LodLevel {
        name: name.to_owned(),
        triangles,
        source_hash: hash,
        material_slots: slots(),
        decimation,
    }
}

#[allow(clippy::unnecessary_wraps)] // fixture mirrors the Option<Decimation> field
fn decimation(method: &str, ratio: f32) -> Option<Decimation> {
    Some(Decimation {
        method: method.to_owned(),
        ratio,
    })
}

fn three_levels() -> Vec<LodLevel> {
    vec![
        level("rock_LOD0.glb", 12_000, hash_a(), None),
        level(
            "rock_LOD1.glb",
            3_000,
            hash_a(),
            decimation("quadric", 0.25),
        ),
        level("rock_LOD2.glb", 750, hash_a(), None),
    ]
}

fn set(base: &str, levels: Vec<LodLevel>) -> LodSet {
    LodSet {
        version: LOD_MANIFEST_VERSION,
        base: base.to_owned(),
        levels,
    }
}

#[test]
fn level_names_round_trip() {
    assert_eq!(level_name("rock", 0), "rock_LOD0");
    assert_eq!(level_name("rock", 12), "rock_LOD12");
    assert_eq!(split_level_name("rock_LOD12"), Some(("rock", 12)));
    // A base that itself contains the separator splits at the last one.
    assert_eq!(split_level_name("rock_LOD_LOD2"), Some(("rock_LOD", 2)));
    for bad in ["", "rock", "rock_LOD", "rock_LOD1x", "_LOD3", "rock_LODx"] {
        assert_eq!(split_level_name(bad), None, "{bad} is not a level stem");
    }
    assert_eq!(split_file_name("rock_LOD2.glb"), Some(("rock", 2, "glb")));
    assert_eq!(split_file_name("rock_LOD2"), None, "no extension");
    assert_eq!(split_file_name("rock_LOD2."), None, "empty extension");
    // Canonical names reject padded level indices.
    assert_eq!(
        split_level_name("rock_LOD00"),
        None,
        "padded index is not canonical"
    );
    assert_eq!(
        split_file_name("rock_LOD01.glb"),
        None,
        "padded index is not canonical"
    );
}

#[test]
fn validate_orders_levels_and_digests_deterministically() {
    let mut shuffled = three_levels();
    shuffled.reverse();
    let first = validate(&set("rock", three_levels())).expect("ordered input validates");
    let second = validate(&set("rock", shuffled)).expect("shuffled input validates");
    assert_eq!(first.set.levels[0].name, "rock_LOD0.glb");
    assert_eq!(first.set.levels[2].name, "rock_LOD2.glb");
    assert_eq!(first.digest, second.digest, "digest ignores input order");
    assert_eq!(first.digest.len(), 64, "digest is hex sha256");
    // The canonical bytes are the ordered set serialized.
    let back: LodSet =
        serde_json::from_str(&canonical_json(&first.set)).expect("canonical bytes parse");
    assert_eq!(back, first.set);
}

#[test]
fn renamed_files_fail_with_a_named_error() {
    let mut levels = three_levels();
    levels[1].name = "rock_high.glb".to_owned();
    assert_eq!(validate(&set("rock", levels)).unwrap_err().code, "bad_name");
    let mut levels = three_levels();
    levels[2].name = "pebble_LOD2.glb".to_owned();
    assert_eq!(
        validate(&set("rock", levels)).unwrap_err().code,
        "mixed_base"
    );
    let mut levels = three_levels();
    levels[2].name = "rock_LOD2.gltf".to_owned();
    assert_eq!(
        validate(&set("rock", levels)).unwrap_err().code,
        "mixed_container"
    );
}

#[test]
fn non_canonical_level_names_are_rejected() {
    // Leading-zero index is not the canonical name for index 0.
    let mut levels = three_levels();
    levels[0].name = "rock_LOD00.glb".to_owned();
    let err = validate(&set("rock", levels)).unwrap_err();
    assert_eq!(err.code, "bad_name");
    assert_eq!(err.field, "rock_LOD00.glb");

    // Leading-zero index is not the canonical name for index 1.
    let mut levels = three_levels();
    levels[1].name = "rock_LOD01.glb".to_owned();
    let err = validate(&set("rock", levels)).unwrap_err();
    assert_eq!(err.code, "bad_name");
    assert_eq!(err.field, "rock_LOD01.glb");

    // Canonical names remain valid.
    validate(&set("rock", three_levels())).expect("canonical names validate");
}

#[test]
fn gaps_duplicates_and_empty_sets_are_rejected() {
    let mut levels = three_levels();
    levels.remove(1);
    assert_eq!(
        validate(&set("rock", levels)).unwrap_err().code,
        "level_gap"
    );
    let mut levels = three_levels();
    levels[2].name = "rock_LOD1.glb".to_owned();
    assert_eq!(
        validate(&set("rock", levels)).unwrap_err().code,
        "level_gap"
    );
    assert_eq!(
        validate(&set("rock", Vec::new())).unwrap_err().code,
        "empty_set"
    );
    let mut versioned = set("rock", three_levels());
    versioned.version = 2;
    assert_eq!(validate(&versioned).unwrap_err().code, "unknown_version");
}

#[test]
fn triangle_growth_is_rejected() {
    let mut levels = three_levels();
    levels[1].triangles = 12_001;
    let err = validate(&set("rock", levels)).unwrap_err();
    assert_eq!(err.code, "triangle_growth");
    assert_eq!(err.field, "rock_LOD1.glb");
    // Equal counts stay monotonic: a no-op decimation still validates.
    let mut levels = three_levels();
    levels[1].triangles = 12_000;
    validate(&set("rock", levels)).expect("non-increasing counts validate");
}

#[test]
fn slots_and_source_must_match() {
    let mut levels = three_levels();
    levels[2].material_slots = vec!["body".to_owned()];
    assert_eq!(
        validate(&set("rock", levels)).unwrap_err().code,
        "slot_mismatch"
    );
    let mut levels = three_levels();
    levels[1].source_hash = hash_b();
    assert_eq!(
        validate(&set("rock", levels)).unwrap_err().code,
        "source_mismatch"
    );
    let mut levels = three_levels();
    levels[0].source_hash = "not-a-hash".to_owned();
    assert_eq!(
        validate(&set("rock", levels)).unwrap_err().code,
        "bad_source_hash"
    );
}

#[test]
fn decimation_rules() {
    // LOD0 is the source: carrying decimation settings is redundant.
    let mut levels = three_levels();
    levels[0].decimation = decimation("none", 1.0);
    assert_eq!(
        validate(&set("rock", levels)).unwrap_err().code,
        "redundant_decimation"
    );
    // An artist-authored LOD with no decimation record is honest, not invalid.
    validate(&set("rock", three_levels())).expect("bare LOD1/Lod2 validate");
    for bad in [
        decimation("", 0.5),
        decimation("quadric", 0.0),
        decimation("quadric", 1.5),
        decimation("quadric", f32::NAN),
    ] {
        let mut levels = three_levels();
        levels[1].decimation = bad;
        assert_eq!(
            validate(&set("rock", levels)).unwrap_err().code,
            "bad_decimation"
        );
    }
}
