use super::*;
use crate::checkpoint::{GgufTensor, decode_gguf_tensor};

fn q8_0_block(scale_bits: u16, quants: &[i8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(Q8_0_BLOCK_BYTES);
    bytes.extend_from_slice(&scale_bits.to_le_bytes());
    bytes.extend(quants.iter().map(|&quant| quant.cast_unsigned()));
    bytes
}

#[test]
fn dequant_q8_0_refuses_malformed_blocks_before_dispatch() {
    let bytes = q8_0_block(0x3800, &[1_i8; Q8_0_BLOCK_VALUES]);
    assert_eq!(validate(&bytes, Q8_0_BLOCK_VALUES).expect("valid"), 1);
    assert!(validate(&bytes, 31).is_err());
    assert!(validate(&bytes[..33], Q8_0_BLOCK_VALUES).is_err());
    assert!(validate(&bytes, 0).is_err());
    let nan = q8_0_block(0x7e00, &[1_i8; Q8_0_BLOCK_VALUES]);
    assert!(validate(&nan, Q8_0_BLOCK_VALUES).is_err());
}

#[test]
fn dequant_q8_0_kernel_matches_host_oracle() {
    let device = match VulkanDevice::headless() {
        Ok(device) => Arc::new(device),
        Err(VkError::Loader(_) | VkError::NoDevices | VkError::NoComputeQueue) => {
            eprintln!("skipping: no usable Vulkan environment");
            return;
        }
        Err(error) => panic!("vulkan api failed: {error:?}"),
    };
    let mut bytes = q8_0_block(0x3800, &[1_i8; Q8_0_BLOCK_VALUES]);
    bytes.extend(q8_0_block(0x4000, &[-1_i8; Q8_0_BLOCK_VALUES]));
    let tensor = GgufTensor {
        name: "q8_0.oracle".into(),
        dtype: 8,
        shape: vec![64],
        offset: 0,
        byte_len: bytes.len(),
    };
    let expected = decode_gguf_tensor(&bytes, &tensor).expect("host oracle");
    let actual = Q8Dequant::new(device)
        .expect("pipeline")
        .run(&bytes, 64)
        .expect("dispatch");
    assert_eq!(actual, expected);
}
