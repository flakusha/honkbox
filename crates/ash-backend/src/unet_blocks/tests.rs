use super::*;
use std::collections::BTreeSet;

const PLAN: &[PlanBlock] = &[
    PlanBlock {
        name: "a",
        shape: BlockShape::Fixed(6),
    },
    PlanBlock {
        name: "b",
        shape: BlockShape::Spatial {
            channels: 320,
            down: 2,
        },
    },
];

#[test]
fn shape_follows_channels_and_resolution() {
    assert_eq!(BlockShape::Fixed(1280).elements(8), 1280);
    assert_eq!(
        BlockShape::Spatial {
            channels: 320,
            down: 1
        }
        .elements(8),
        320 * 64
    );
    assert_eq!(PLAN[1].shape.elements(8), 320 * 16);
    assert_eq!(PLAN[1].shape.elements(64), 320 * 1024);
}

#[test]
fn cursor_names_outputs_from_the_plan() {
    let mut seen = Vec::new();
    {
        let mut tap = |name: &str, values: &[f32]| {
            seen.push((name.to_owned(), values.len()));
        };
        let mut cursor = BlockCursor::new(PLAN, &mut tap);
        cursor.record(&[0.0; 6]).expect("first block");
        cursor
            .record(&vec![0.0; 5120].into_boxed_slice())
            .expect("second block");
        cursor.finish().expect("plan complete");
    }
    assert_eq!(seen, [("a".to_owned(), 6), ("b".to_owned(), 5120)]);
}

#[test]
fn cursor_fails_closed_on_an_unfinished_or_overshot_plan() {
    let mut tap = |_: &str, _: &[f32]| {};
    let mut cursor = BlockCursor::new(PLAN, &mut tap);
    assert!(
        cursor
            .finish()
            .unwrap_err()
            .to_string()
            .contains("2 blocks but 0 were reported"),
        "an unreported plan must fail"
    );
    cursor.record(&[0.0]).expect("first");
    cursor.record(&[0.0]).expect("second");
    assert!(
        cursor
            .record(&[0.0])
            .unwrap_err()
            .to_string()
            .contains("block 2 reported past the end"),
        "an extra output must fail"
    );
}

#[test]
fn ladder_is_landed_in_order_and_unlanded_levels_have_no_plan() {
    assert_eq!(GrowthLevel::LADDER.len(), 3);
    assert!(GrowthLevel::LANDED.len() <= GrowthLevel::LADDER.len());
    for (landed, ladder) in GrowthLevel::LANDED.iter().zip(GrowthLevel::LADDER) {
        assert_eq!(landed, ladder, "LANDED must be a prefix of LADDER");
        assert!(!landed.blocks().is_empty());
    }
    for level in GrowthLevel::LADDER.iter().skip(GrowthLevel::LANDED.len()) {
        assert!(level.blocks().is_empty(), "{} has not landed", level.name());
    }
    let names: Vec<&str> = REDUCED_BLOCKS.iter().map(|block| block.name).collect();
    let unique: BTreeSet<&str> = names.iter().copied().collect();
    assert_eq!(unique.len(), names.len(), "plan block names must be unique");
    assert_eq!(names.first(), Some(&"time_embed"));
    assert_eq!(names.last(), Some(&"out.2"));
}
