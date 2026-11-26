use super::*;
use crate::device::{DeviceType, tests::fake_info};

const ADD_ONLY: ModelSpec = ModelSpec {
    name: "add-only",
    ops: &[Op::ElementwiseAdd],
};
const FULL: ModelSpec = ModelSpec {
    name: "mixed",
    ops: &[Op::ElementwiseAdd, Op::MatMul],
};
const DECODER_OPS: ModelSpec = ModelSpec {
    name: "decoder",
    ops: &[Op::RmsNorm, Op::Rope, Op::SwiGlu, Op::QkNorm, Op::ShortConv],
};

#[test]
fn ops_declare_their_static_floor() {
    assert_eq!(Op::ElementwiseAdd.requirements().storage_range, 4);
    assert_eq!(Op::MatMul.requirements().storage_range, 12);
    assert_eq!(Op::Softmax.requirements().storage_range, 8);
}

#[test]
fn decoder_ops_declare_their_static_floor() {
    for &op in DECODER_OPS.ops {
        let requirements = op.requirements();
        assert!(requirements.storage_range >= 4, "{op:?} needs parameters");
        assert_eq!(requirements.workgroup_count, [1, 1, 1]);
    }
    let dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
    assert_eq!(DECODER_OPS.validate(&dev), Ok(()));
}

#[test]
fn model_spec_validates_every_op_against_the_device() {
    let dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
    assert_eq!(ADD_ONLY.validate(&dev), Ok(()));
    assert_eq!(FULL.validate(&dev), Ok(()));
}

#[test]
fn model_spec_reports_the_missing_capability() {
    let mut dev = fake_info(DeviceType::Cpu, 1 << 30, 1, true);
    dev.limits.max_storage_buffer_range = 4;
    assert_eq!(ADD_ONLY.validate(&dev), Ok(()));
    assert!(matches!(
        FULL.validate(&dev),
        Err(VkError::InsufficientCapacity {
            capability: "maxStorageBufferRange",
            required: 12,
            available: 4,
        })
    ));
}

#[test]
fn model_spec_rejects_a_device_without_a_compute_queue() {
    let dev = fake_info(DeviceType::Cpu, 1 << 30, 1, false);
    assert_eq!(ADD_ONLY.validate(&dev), Err(VkError::NoComputeQueue));
}
