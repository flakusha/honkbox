use super::*;

#[test]
fn wav_roundtrip_identity() {
    let pcm: Vec<i16> = (0..1600)
        .map(|i| i16::try_from(i * 37 % 1000 - 500).unwrap_or(i16::MAX))
        .collect();
    let (rate, back) = decode_wav(&encode_wav(16_000, &pcm).expect("encode wav")).unwrap();
    assert_eq!(rate, 16_000);
    assert_eq!(back, pcm);
}

#[test]
fn wav_rejects_non_pcm16_and_garbage() {
    assert!(decode_wav(b"nope").is_err());
    assert!(decode_wav(&[0u8; 8]).is_err());
    // float (format 3) disguised as wav
    let mut wav = encode_wav(16_000, &[1, 2, 3]).expect("encode wav");
    wav[20] = 3;
    assert!(decode_wav(&wav).is_err());
    // stereo disguised as wav
    let mut wav = encode_wav(16_000, &[1, 2, 3]).expect("encode wav");
    wav[22] = 2;
    assert!(decode_wav(&wav).is_err());
}

/// The RIFF-size guard, exercised on fake byte lengths (R3-10): a payload
/// past the ceiling is refused — [`wav_data_len`] is `None` there — while
/// a payload just inside it still encodes. No large allocation happens:
/// the boundary lives in [`wav_data_len`], and `encode_wav` is proven on
/// the small-input Ok path plus the constant arithmetic.
#[test]
fn wav_refuses_payload_over_riff_ceiling() {
    // 2 GiB of samples: past the ceiling, refused without allocating.
    let samples_over: usize = (u32::MAX as usize) / 2 + 1;
    assert_eq!(wav_data_len(samples_over), None);
    // usize overflow of len*2 is also `None`, never a wrapped length.
    assert_eq!(wav_data_len(usize::MAX), None);
    // A sample count just inside the ceiling maps to its exact u32 bytes.
    let samples_under: usize = (WAV_MAX_PCM_BYTES - 2) / 2;
    assert_eq!(
        wav_data_len(samples_under),
        Some(u32::try_from(samples_under * 2).unwrap())
    );
    assert!(encode_wav(16_000, &[0_i16; 3]).is_ok());
    // Boundary arithmetic: RIFF size (36 + data_len) fits u32 at the
    // ceiling; the 100-byte headroom keeps the full RIFF size inside u32
    // and anything past it is refused above.
    let wav_max_bytes = u64::try_from(WAV_MAX_PCM_BYTES).unwrap_or(u64::MAX);
    assert!(u32::try_from(36u64 + wav_max_bytes).is_ok());
    assert!(u32::try_from(36u64 + wav_max_bytes + 4).is_ok());
}

/// FLAC STREAMINFO field reader (big-endian bit layout, no decoder dep).
/// Returns `(sample_rate, channels, bits_per_sample, total_samples)`.
fn flac_streaminfo(bytes: &[u8]) -> (u32, u32, u32, u64) {
    assert_eq!(&bytes[0..4], b"fLaC");
    assert_eq!(bytes[4] & 0x7F, 0); // STREAMINFO block type
    // 3-byte big-endian length at bytes 5..8; pad to u32 for the compare.
    let len = u32::from_be_bytes([0, bytes[5], bytes[6], bytes[7]]);
    assert_eq!(len, 34, "STREAMINFO is always 34 bytes");
    let body = u64::from_be_bytes(bytes[18..26].try_into().unwrap());
    let field = |shift: u32, mask: u64| {
        u32::try_from((body >> shift) & mask).expect("masked bitfield fits u32")
    };
    (
        field(44, 0xF_FFFF),
        field(41, 7) + 1,
        field(36, 31) + 1,
        body & 0xF_FFFF_FFFF,
    )
}

#[test]
fn flac_streaminfo_matches_input() {
    for rate in [8_000, 24_000] {
        let pcm: Vec<i16> = (0..5_000)
            .map(|i| i16::try_from(i * 37 % 2000 - 1000).expect("fits i16"))
            .collect();
        let bytes = encode_flac(rate, &pcm).unwrap();
        let total = u64::try_from(pcm.len()).expect("test vec fits u64");
        assert_eq!(flac_streaminfo(&bytes), (rate, 1, 16, total));
    }
}

#[test]
fn flac_rejects_empty_input() {
    assert!(matches!(encode_flac(24_000, &[]), Err(EncodeError::Empty)));
}

/// `OpusHead` field reader: returns `(channels, pre_skip, input_rate)`.
fn opus_head(bytes: &[u8]) -> (u8, u16, u32) {
    let at = bytes
        .windows(8)
        .position(|w| w == b"OpusHead")
        .expect("OpusHead present");
    (
        bytes[at + 9],
        u16::from_le_bytes(bytes[at + 10..at + 12].try_into().unwrap()),
        u32::from_le_bytes(bytes[at + 12..at + 16].try_into().unwrap()),
    )
}

fn speech_like(len: usize) -> Vec<i16> {
    (0..len)
        .map(|i| {
            i16::try_from(i32::try_from(i).expect("fits i32") * 53 % 3000 - 1500).expect("fits i16")
        })
        .collect()
}

#[test]
fn opus_head_matches_input_and_is_ogg() {
    let pcm = speech_like(4_800);
    let bytes = encode_opus(24_000, &pcm).unwrap();
    assert_eq!(&bytes[0..4], b"OggS");
    assert!(bytes.windows(8).any(|w| w == b"OpusTags"));
    let (channels, _pre_skip, rate) = opus_head(&bytes);
    assert_eq!((channels, rate), (1, 24_000));
}

#[test]
fn opus_roundtrip_preserves_sample_count() {
    let pcm = speech_like(4_800);
    let bytes = encode_opus(24_000, &pcm).unwrap();
    let mut reader = opus_pure::OggOpusReader::new(bytes.as_slice()).unwrap();
    let head = reader.head().clone();
    let mut decoder = head.decoder(24_000).unwrap();
    let mut trim = opus_pure::Trim::new(&head, 24_000, 1).unwrap();
    let mut block = vec![0.0f32; opus_pure::MAX_PACKET_SAMPLES];
    for packet in reader.packets() {
        let packet = packet.unwrap();
        let n = decoder
            .decode(&packet.data, opus_pure::MAX_PACKET_SAMPLES, &mut block)
            .unwrap();
        let kept = trim.keep(&packet, &block[..n]);
        assert!(kept.iter().all(|s| s.is_finite()));
    }
    let total = u64::try_from(pcm.len()).expect("test vec fits u64");
    assert_eq!(trim.samples_emitted(), total);
}

#[test]
fn opus_single_packet_stays_decodable() {
    // One frame at most: exercises the end-trim path when the pre-final
    // granule is still the writer's initial value.
    let pcm = speech_like(100);
    let bytes = encode_opus(24_000, &pcm).unwrap();
    let mut reader = opus_pure::OggOpusReader::new(bytes.as_slice()).unwrap();
    let head = reader.head().clone();
    let mut decoder = head.decoder(24_000).unwrap();
    let mut trim = opus_pure::Trim::new(&head, 24_000, 1).unwrap();
    let mut block = vec![0.0f32; opus_pure::MAX_PACKET_SAMPLES];
    for packet in reader.packets() {
        let packet = packet.unwrap();
        let n = decoder
            .decode(&packet.data, opus_pure::MAX_PACKET_SAMPLES, &mut block)
            .unwrap();
        let kept = trim.keep(&packet, &block[..n]);
        assert!(kept.iter().all(|s| s.is_finite()));
    }
    let total = u64::try_from(pcm.len()).expect("test vec fits u64");
    assert_eq!(trim.samples_emitted(), total);
}

#[test]
fn opus_rejects_empty_and_non_native_rates() {
    assert!(matches!(encode_opus(24_000, &[]), Err(EncodeError::Empty)));
    let pcm = vec![0i16; 480];
    assert!(matches!(
        encode_opus(44_100, &pcm),
        Err(EncodeError::Format(_))
    ));
}

/// Compile-probe honesty (TASK-audiocpp-stt-provider): the default
/// build does NOT compile the audio.cpp engine, so the capability probe
/// must read false — flipping `audio-cpp` into default features stops
/// being a silent advertisement change.
#[cfg(not(feature = "audio-cpp"))]
#[test]
// The assertion is definitionally constant under `cfg(not)` — that IS
// the contract being pinned (the default feature set excludes audio.cpp
// and the probe reads false), so the lint is intentionally allowed.
#[allow(clippy::assertions_on_constants)]
fn audiocpp_probe_is_off_without_the_feature() {
    assert!(!AUDIOCPP_COMPILED);
}

fn tone(len: usize, rate: f32, freq: f32) -> Vec<f32> {
    let step = 2.0 * std::f32::consts::PI * freq / rate;
    let mut phase = 0.0f32;
    (0..len)
        .map(|_| {
            let sample = phase.sin();
            phase += step;
            sample
        })
        .collect()
}

fn peak(samples: &[f32]) -> f32 {
    samples.iter().copied().map(f32::abs).fold(0.0, f32::max)
}

#[test]
fn resample_8k_to_16k_preserves_tone_length_and_finiteness() {
    let input = tone(400, 8_000.0, 1_000.0);
    let out = resample_f32(&input, 8_000, 16_000);
    assert_eq!(out.len(), input.len() * 2);
    assert!(out.iter().all(|s| s.is_finite()));
    let core = &out[128..out.len() - 128];
    let amplitude = peak(core);
    assert!((0.85..=1.05).contains(&amplitude));
}

#[test]
fn resample_44k1_to_16k_attenuates_near_nyquist_tone() {
    let in_band = tone(2_205, 44_100.0, 1_000.0);
    let high = tone(2_205, 44_100.0, 7_000.0);
    let low_out = resample_f32(&in_band, 44_100, 16_000);
    let high_out = resample_f32(&high, 44_100, 16_000);
    assert_eq!(low_out.len(), 800);
    assert_eq!(high_out.len(), low_out.len());
    assert!(low_out.iter().chain(&high_out).all(|s| s.is_finite()));
    let low_peak = peak(&low_out[64..low_out.len() - 64]);
    let high_peak = peak(&high_out[64..high_out.len() - 64]);
    assert!((0.85..=1.05).contains(&low_peak));
    assert!(high_peak < low_peak * 0.25, "{high_peak} vs {low_peak}");
}

#[test]
fn resample_equal_rate_is_identity() {
    let input = [0.0, 0.5, -0.5, 1.0];
    assert_eq!(resample_f32(&input, 16_000, 16_000), input.to_vec());
}

#[test]
fn resample_zero_and_empty_inputs_are_identity() {
    assert_eq!(resample_f32(&[], 8_000, 16_000), Vec::<f32>::new());
    let input = [0.25, -0.75];
    assert_eq!(resample_f32(&input, 0, 16_000), input.to_vec());
    assert_eq!(resample_f32(&input, 8_000, 0), input.to_vec());
}

#[test]
fn resample_adversarial_inputs_stay_finite_and_bounded() {
    let single = [1.0];
    let dc = [1.0; 64];
    let alternating: Vec<f32> = (0usize..64)
        .map(|i| if i.is_multiple_of(2) { 1.0 } else { -1.0 })
        .collect();
    let cases = [
        (&single[..], 44_100, 16_000),
        (&dc[..], 44_100, 16_000),
        (&alternating[..], 8_000, 16_000),
    ];
    for (input, from, to) in cases {
        let out = resample_f32(input, from, to);
        let expected = usize::try_from(
            u64::try_from(input.len()).unwrap_or(u64::MAX) * u64::from(to) / u64::from(from),
        )
        .unwrap_or(usize::MAX)
        .max(1);
        assert_eq!(out.len(), expected);
        assert!(out.iter().all(|s| s.is_finite()));
        assert!(peak(&out) <= 1.1, "overshoot: {}", peak(&out));
    }
}

#[test]
fn vad_frame_decision_validates_bounds_and_threshold() {
    let speech = VadFrameDecision {
        seq: 1,
        offset_ms: 0,
        duration_ms: 32,
        speech_prob: 0.75,
    };
    assert!(speech.validate().is_ok());
    assert!(speech.is_speech(VAD_SPEECH_THRESHOLD));
    assert!(!speech.is_speech(0.8));

    for bad in [
        VadFrameDecision {
            duration_ms: 0,
            ..speech
        },
        VadFrameDecision {
            speech_prob: f32::NAN,
            ..speech
        },
        VadFrameDecision {
            speech_prob: -0.01,
            ..speech
        },
        VadFrameDecision {
            speech_prob: 1.01,
            ..speech
        },
    ] {
        assert!(bad.validate().is_err(), "{bad:?} should fail validation");
    }
}
