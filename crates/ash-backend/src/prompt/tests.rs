use super::*;

#[test]
fn pads_and_truncates_eos() {
    assert_eq!(pad_ids(vec![1, 2, 3], 4, 9), vec![1, 2, 3, 9]);
    assert_eq!(pad_ids(vec![1, 2, 3], 2, 9), vec![1, 2]);
}
