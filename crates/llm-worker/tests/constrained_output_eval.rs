//! Constrained-output eval with checked-in goldens
//! (TASK-llm-constrained-output-eval): a fixed prompt set forced through
//! `json_schema`, hashed as canonical parsed JSON against
//! `fixtures/constrained_output_goldens.json` on the CPU stub, a
//! sampler-extremes grammar-validity proof, and an opt-in real-backend
//! path. No GPU, no checkpoint download, no network in any test.

use honkbox_llm_worker::{ChatMessage, ChatRequest, LlamaCppLlm, LlmOptions, LlmPipeline, StubLlm};
use serde_json::{Value, json};

/// The checked-in prompt set + goldens (compile-time, no path games).
const GOLDENS: &str = include_str!("fixtures/constrained_output_goldens.json");

/// A pure-std SHA-256 (no new dev-dependencies). Verified against
/// `sha256sum` for the golden vectors in this fixture.
mod sha256 {
    #![allow(clippy::many_single_char_names)] // FIPS 180-4 state names (a..h)
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    /// SHA-256 digest of `data`, as lowercase hex.
    #[must_use]
    pub fn hex(data: &[u8]) -> String {
        let mut state: [u32; 8] = [
            0x6a09_e667,
            0xbb67_ae85,
            0x3c6e_f372,
            0xa54f_f53a,
            0x510e_527f,
            0x9b05_688c,
            0x1f83_d9ab,
            0x5be0_cd19,
        ];
        let bit_len = u64::try_from(data.len())
            .unwrap_or(u64::MAX)
            .wrapping_mul(8);
        let mut padded = data.to_vec();
        padded.push(0x80);
        while padded.len() % 64 != 56 {
            padded.push(0);
        }
        padded.extend_from_slice(&bit_len.to_be_bytes());

        for (chunk, _) in padded.as_chunks::<64>() {
            let mut w = [0_u32; 64];
            for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
                w[i] = u32::from_be_bytes(*word);
            }
            for i in 16..64 {
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16]
                    .wrapping_add(s0)
                    .wrapping_add(w[i - 7])
                    .wrapping_add(s1);
            }
            let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (
                state[0], state[1], state[2], state[3], state[4], state[5], state[6], state[7],
            );
            for (i, &k) in K.iter().enumerate() {
                let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = (e & f) ^ (!e & g);
                let t1 = h
                    .wrapping_add(s1)
                    .wrapping_add(ch)
                    .wrapping_add(k)
                    .wrapping_add(w[i]);
                let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) ^ (a & c) ^ (b & c);
                let t2 = s0.wrapping_add(maj);
                h = g;
                g = f;
                f = e;
                e = d.wrapping_add(t1);
                d = c;
                c = b;
                b = a;
                a = t1.wrapping_add(t2);
            }
            for (slot, round) in std::iter::zip(&mut state, [a, b, c, d, e, f, g, h]) {
                *slot = slot.wrapping_add(round);
            }
        }
        let mut hex = String::with_capacity(64);
        for word in state {
            for byte in word.to_be_bytes() {
                use std::fmt::Write as _;
                let _ = write!(hex, "{byte:02x}");
            }
        }
        hex
    }
}

/// The prompt set as `(id, prompt, schema)` triples, straight from the
/// golden fixture.
fn prompt_set(fixture: &Value) -> Vec<(String, String, String)> {
    fixture["prompt_set"]
        .as_array()
        .expect("prompt_set array")
        .iter()
        .map(|entry| {
            (
                entry["id"].as_str().expect("prompt id").to_owned(),
                entry["prompt"].as_str().expect("prompt text").to_owned(),
                entry["schema"].to_string(),
            )
        })
        .collect()
}

/// One eval request: the fixed prompt, `json_schema` forcing, temperature 0.
fn eval_request(prompt: &str, schema: &str) -> ChatRequest {
    ChatRequest {
        model: "eval".to_owned(),
        messages: vec![ChatMessage {
            content: prompt.to_owned(),
            ..ChatMessage::default()
        }],
        temperature: Some(0.0),
        json_schema: Some(schema.to_owned()),
        ..ChatRequest::default()
    }
}

/// Canonical parsed JSON: re-serialize through `serde_json` so key order
/// and whitespace normalize (sorted keys, compact separators).
fn canonical(reply: &str) -> Value {
    serde_json::from_str(reply).expect("stub reply parses as JSON")
}

#[test]
fn eval_goldens_match_on_stub() {
    let fixture: Value = serde_json::from_str(GOLDENS).expect("goldens fixture parses");
    let stub = StubLlm::default();
    for (id, prompt, schema) in prompt_set(&fixture) {
        let resp = stub
            .complete(&eval_request(&prompt, &schema))
            .unwrap_or_else(|e| panic!("{id}: stub eval failed: {e}"));
        let parsed = canonical(&resp.text);
        let golden = &fixture["goldens"][&id];
        assert!(
            !golden.is_null(),
            "{id}: no golden entry for this prompt id"
        );
        let expected_json = golden["canonical_json"].as_str().expect("canonical_json");
        assert_eq!(
            parsed.to_string(),
            expected_json,
            "{id}: canonical JSON diverged from the checked-in golden"
        );
        let expected_hash = golden["sha256"].as_str().expect("sha256");
        let actual_hash = sha256::hex(parsed.to_string().as_bytes());
        assert_eq!(
            actual_hash, expected_hash,
            "{id}: SHA-256 of canonical JSON diverged (golden {expected_hash}, actual \
             {actual_hash}); if the stub contract changed intentionally, re-lock the goldens"
        );
    }
}

/// Sampler extremes crossed with `json_schema`: grammar conversion must
/// stay non-empty and valid, and the stub reply must stay schema-shaped.
#[test]
fn sampler_extremes_keep_grammar_valid_and_output_schema_conformant() {
    let fixture: Value = serde_json::from_str(GOLDENS).expect("goldens fixture parses");
    type Extreme = (&'static str, Option<f32>, Option<f32>, Option<i32>);
    let extremes: Vec<Extreme> = vec![
        ("temp 0.0", Some(0.0), None, None),
        ("temp 2.0", Some(2.0), None, None),
        ("top_p 0.01", None, Some(0.01), None),
        ("top_p 1.0", None, Some(1.0), None),
        ("top_k 1", None, None, Some(1)),
        ("top_k 200", None, None, Some(200)),
        ("combined extremes", Some(2.0), Some(0.01), Some(200)),
    ];
    let stub = StubLlm::default();
    for (id, prompt, schema) in prompt_set(&fixture) {
        let grammar = honkbox_llm_worker::json_schema_to_grammar(&schema, false)
            .unwrap_or_else(|e| panic!("{id}: schema not convertible: {e:?}"));
        assert!(
            grammar.contains("root") && !grammar.is_empty(),
            "{id}: GBNF grammar degenerated under conversion"
        );
        for (label, temperature, top_p, top_k) in &extremes {
            let mut req = eval_request(&prompt, &schema);
            req.temperature = *temperature;
            req.sampler.top_p = *top_p;
            req.sampler.top_k = *top_k;
            let resp = stub
                .complete(&req)
                .unwrap_or_else(|e| panic!("{id} @ {label}: eval failed: {e}"));
            let parsed = canonical(&resp.text);
            assert!(
                parsed.is_object(),
                "{id} @ {label}: reply is not a JSON object: {}",
                resp.text
            );
            // Independent oracle: every declared property is present with
            // the stub filler its declared JSON type demands.
            if let Some(properties) = schema_parse(&schema, "properties") {
                for (key, prop) in properties {
                    let expected = match prop.get("type").and_then(Value::as_str) {
                        Some("boolean") => json!(true),
                        Some("number" | "integer") => json!(0),
                        Some("null") => Value::Null,
                        _ => json!("stub"),
                    };
                    assert_eq!(
                        parsed.get(key.as_str()),
                        Some(&expected),
                        "{id} @ {label}: property `{key}` broke schema shape"
                    );
                }
            }
        }
    }
}

/// Parse `schema` (a JSON string) and read `field`.
fn schema_parse(schema: &str, field: &str) -> Option<serde_json::Map<String, Value>> {
    let value: Value = serde_json::from_str(schema).ok()?;
    value.get(field)?.as_object().cloned()
}

/// Opt-in real-backend eval (`#[ignore]`): set `HONKBOX_EVAL_LLM_MODEL` to
/// a local GGUF and run `cargo test --locked -p honkbox-llm-worker --
/// --ignored`. Validates the same prompt set against the schema-shape
/// oracle on real constrained generation; goldens stay stub-only (real
/// samples are not deterministic). Absent env var = honest skip, never a
/// fabricated pass.
#[test]
#[ignore = "requires a local GGUF via HONKBOX_EVAL_LLM_MODEL (real backend eval)"]
fn real_backend_eval_matches_schema_contract() {
    let Ok(model) = std::env::var("HONKBOX_EVAL_LLM_MODEL") else {
        println!("skip: HONKBOX_EVAL_LLM_MODEL not set; real-backend eval not run");
        return;
    };
    let fixture: Value = serde_json::from_str(GOLDENS).expect("goldens fixture parses");
    let llm = LlamaCppLlm::load(
        std::path::Path::new(&model),
        &LlmOptions {
            n_gpu_layers: 0,
            ..LlmOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("real backend load failed for {model}: {e}"));
    assert!(
        llm.backend_id().starts_with("llama-cpp-"),
        "unexpected backend id {}",
        llm.backend_id()
    );
    for (id, prompt, schema) in prompt_set(&fixture) {
        let resp = llm
            .complete(&eval_request(&prompt, &schema))
            .unwrap_or_else(|e| panic!("{id}: real backend eval failed: {e}"));
        let parsed = canonical(&resp.text);
        assert!(
            parsed.is_object(),
            "{id}: real constrained reply is not a JSON object: {}",
            resp.text
        );
        if let Some(properties) = schema_parse(&schema, "properties") {
            for key in properties.keys() {
                assert!(
                    parsed.get(key.as_str()).is_some(),
                    "{id}: grammar-forced reply missing property `{key}`: {}",
                    resp.text
                );
            }
        }
        println!("{id}: ok ({} tokens)", resp.tokens);
    }
}
