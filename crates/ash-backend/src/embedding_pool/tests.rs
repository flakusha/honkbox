use super::{PoolMode, l2_normalize, pool_rows};

#[test]
fn embedding_pool_modes_match_hand_computed_vectors() {
    let rows = [0.0_f32, 0.0, 9.0, 9.0, 2.0, 4.0];
    let mask = [true, false, true];
    assert_eq!(
        pool_rows(&rows, 3, 2, &mask, PoolMode::Mean).expect("mean"),
        vec![1.0, 2.0]
    );
    assert_eq!(
        pool_rows(&rows, 3, 2, &mask, PoolMode::Cls).expect("cls"),
        vec![0.0, 0.0]
    );
    assert_eq!(
        pool_rows(&rows, 3, 2, &mask, PoolMode::Last).expect("last"),
        vec![2.0, 4.0]
    );
}

#[test]
#[allow(clippy::float_cmp)] // exact first-basis policy values
fn embedding_pool_l2_normalize_matches_reference_and_zero_policy() {
    let mut vector = [3.0_f32, 4.0];
    l2_normalize(&mut vector).expect("normalize");
    assert!(vector[0].abs() - 0.6 < 1e-6 && vector[1].abs() - 0.8 < 1e-6);

    let mut zero = [0.0_f32, 0.0];
    l2_normalize(&mut zero).expect("zero policy");
    assert_eq!(zero, [1.0, 0.0]);
}

#[test]
fn embedding_pool_rejects_bad_shapes_and_inputs() {
    assert!(pool_rows(&[1.0], 2, 2, &[true, true], PoolMode::Mean).is_err());
    assert!(pool_rows(&[1.0; 4], 2, 2, &[true], PoolMode::Mean).is_err());
    assert!(pool_rows(&[1.0; 4], 2, 2, &[false, false], PoolMode::Mean).is_err());
    assert!(l2_normalize(&mut []).is_err());
    assert!(l2_normalize(&mut [f32::NAN]).is_err());
}
