use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

const KERNEL: &str = "unet.input.kernel";
const BIAS: &str = "unet.input.bias";
const GAMMA: &str = "unet.norm.gamma";
const BETA: &str = "unet.norm.beta";

fn shape() -> UnetInputShape {
    UnetInputShape {
        batch: 1,
        in_c: 2,
        out_c: 3,
        in_h: 3,
        in_w: 3,
        kernel: 3,
        stride: 1,
        padding: 1,
        groups: 1,
    }
}

fn keys() -> UnetInputKeys<'static> {
    UnetInputKeys {
        kernel: KERNEL,
        bias: BIAS,
        gamma: GAMMA,
        beta: BETA,
    }
}

fn checkpoint(
    dtype: &str,
    kernel_shape: &str,
    bias_shape: &str,
    payload: &[u8],
) -> (std::path::PathBuf, CheckpointMap) {
    let width = if dtype == "F32" || dtype == "I32" {
        4
    } else {
        2
    };
    let kernel_bytes = 3 * 2 * 3 * 3 * width;
    let header = format!(
        concat!(
            "{{\"{k}\":{{\"dtype\":\"{d}\",\"shape\":{ks},\"data_offsets\":[0,{kb}]}},",
            "\"{b}\":{{\"dtype\":\"{d}\",\"shape\":{bs},\"data_offsets\":[{kb},{end}]}},",
            "\"{g}\":{{\"dtype\":\"{d}\",\"shape\":{bs},\"data_offsets\":[{end},{end2}]}},",
            "\"{e}\":{{\"dtype\":\"{d}\",\"shape\":{bs},\"data_offsets\":[{end2},{end3}]}}}}"
        ),
        k = KERNEL,
        b = BIAS,
        g = GAMMA,
        e = BETA,
        d = dtype,
        ks = kernel_shape,
        bs = bias_shape,
        kb = kernel_bytes,
        end = kernel_bytes + 3 * width,
        end2 = kernel_bytes + 6 * width,
        end3 = kernel_bytes + 9 * width,
    );
    let mut bytes = u64::try_from(header.len())
        .expect("header length")
        .to_le_bytes()
        .to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(payload);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let path = honkbox_residency::bucket_dir("ash-tests")
        .expect("tmp bucket")
        .join(format!(
            "honkbox-ash-unet-{}-{stamp}.safetensors",
            std::process::id()
        ));
    std::fs::write(&path, &bytes).expect("write checkpoint");
    let map = CheckpointMap::read(&path).expect("map");
    (path, map)
}

#[test]
fn loads_f32_tensors_with_declared_shapes() {
    let kernel: Vec<f32> = (0..54)
        .map(|i| f32::from(u8::try_from(i).expect("0..54")) * 0.01)
        .collect();
    let channels = [0.5_f32, -0.25, 0.75];
    let mut payload = Vec::new();
    for value in kernel
        .iter()
        .chain(channels.iter())
        .chain(channels.iter())
        .chain(channels.iter())
    {
        payload.extend_from_slice(&value.to_le_bytes());
    }
    let (path, map) = checkpoint("F32", "[3,2,3,3]", "[3]", &payload);
    let tensors = load_unet_input(&map, &path, &keys(), shape()).expect("load");
    assert_eq!(tensors.kernel, kernel);
    assert_eq!(tensors.bias, channels);
    assert_eq!(tensors.gamma, channels);
    assert_eq!(tensors.beta, channels);
    std::fs::remove_file(path).expect("cleanup");
}

// Every test value is an exact multiple of 0.25, so both 16-bit formats
// encode it losslessly and the f32 reference needs no rounding tolerance.
fn exact_values() -> (Vec<f32>, Vec<f32>) {
    let kernel = (0..54)
        .map(|i| f32::from(u8::try_from(i % 8).expect("0..8")) * 0.25 - 0.5)
        .collect();
    (kernel, vec![0.5_f32, -0.25, 0.75])
}

fn half_bits(value: f32) -> u16 {
    if value == 0.0 {
        return 0;
    }
    let bits = value.to_bits();
    let sign = u16::try_from(bits >> 31).expect("sign bit");
    let biased = i32::try_from((bits >> 23) & 0xff).expect("f32 exponent") - 127 + 15;
    let exponent = u16::try_from(biased).expect("test exponent");
    (sign << 15) | (exponent << 10) | u16::try_from((bits >> 13) & 0x3ff).expect("mantissa")
}

#[test]
fn decodes_half_precision_tensors() {
    let (kernel, channels) = exact_values();
    let mut payload = Vec::new();
    for value in kernel
        .iter()
        .chain(channels.iter())
        .chain(channels.iter())
        .chain(channels.iter())
    {
        payload.extend_from_slice(&half_bits(*value).to_le_bytes());
    }
    let (path, map) = checkpoint("F16", "[3,2,3,3]", "[3]", &payload);
    let tensors = load_unet_input(&map, &path, &keys(), shape()).expect("load");
    assert_eq!(tensors.kernel, kernel);
    assert_eq!(tensors.bias, channels);
    std::fs::remove_file(path).expect("cleanup");
}

#[test]
fn decodes_bf16_tensors() {
    let (kernel, channels) = exact_values();
    let mut payload = Vec::new();
    for value in kernel
        .iter()
        .chain(channels.iter())
        .chain(channels.iter())
        .chain(channels.iter())
    {
        let bits = u16::try_from(value.to_bits() >> 16).expect("bf16 bits");
        payload.extend_from_slice(&bits.to_le_bytes());
    }
    let (path, map) = checkpoint("BF16", "[3,2,3,3]", "[3]", &payload);
    let tensors = load_unet_input(&map, &path, &keys(), shape()).expect("load");
    assert_eq!(tensors.kernel, kernel);
    assert_eq!(tensors.bias, channels);
    std::fs::remove_file(path).expect("cleanup");
}

#[test]
fn rejects_missing_keys_wrong_shapes_and_bad_dtypes() {
    let payload = vec![0u8; 54 * 4 + 3 * 4 * 3];
    let (path, map) = checkpoint("F32", "[3,2,3,3]", "[3]", &payload);
    let missing = UnetInputKeys {
        kernel: "absent",
        ..keys()
    };
    assert!(load_unet_input(&map, &path, &missing, shape()).is_err());
    let wrong_shape = UnetInputShape {
        out_c: 4,
        ..shape()
    };
    assert!(load_unet_input(&map, &path, &keys(), wrong_shape).is_err());
    std::fs::remove_file(path).expect("cleanup");

    let (path, map) = checkpoint("I32", "[3,2,3,3]", "[3]", &payload);
    assert!(load_unet_input(&map, &path, &keys(), shape()).is_err());
    std::fs::remove_file(path).expect("cleanup");
}
