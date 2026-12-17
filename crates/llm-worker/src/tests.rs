use super::*;
use std::path::Path;

fn req() -> ChatRequest {
    ChatRequest {
        model: "stub".to_string(),
        messages: vec![ChatMessage {
            role: Role::User,
            content: "hello".to_string(),
            ..ChatMessage::default()
        }],
        max_tokens: None,
        temperature: None,
        seed: None,
        grammar: None,
        json_schema: None,
        json_object: false,
        tools_json: None,
        tool_choice_none: false,
        sampler: SamplerParams::default(),
        spec_decoding: None,
        prefix_kv_identity: None,
    }
}

const TOOLS_JSON: &str = r#"[{"type":"function","function":{"name":"lookup_weather","description":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]"#;

/// Tiered `MoE` offload (TASK-llm-moe-tier-offload): with the tier knobs
/// configured, a stub request completes without failure and the expert
/// ledger's placement lands in the cache hit/miss metric-grid vocabulary.
/// Stub-only: no GPU, no checkpoint, no download.
#[test]
fn moe_tier_configured_stub_completes_and_places_in_metrics() {
    let opts = LlmOptions {
        moe_tier: moe_tier::MoeTierSettings {
            cpu_hot_experts: 4,
            disk_spill: true,
        },
        ..LlmOptions::default()
    };
    assert!(opts.moe_tier.is_configured());
    let stub = StubLlm::default();
    let resp = stub.complete(&req()).expect("stub completes with tiers on");
    assert_eq!(resp.backend_id, "stub-llm");

    // The tier plan keyed by the kv_cache_bytes estimator family: the plan
    // fits the budget and partitions tiers in order.
    let per_token = kv_cache_bytes_per_token(8, 1, KvQuant::F16);
    let kv = kv_cache_bytes(4, 8, 1, KvQuant::F16);
    let plan = moe_tier::plan_tiers(2, 4, true, 8, 256, Some(kv), Some(kv + 2 * 256))
        .expect("plan fits the budget");
    assert_eq!(plan.gpu_experts, 2);
    assert_eq!(plan.tier_of(2), moe_tier::ExpertTier::CpuHot);
    assert_eq!(plan.tier_of(7), moe_tier::ExpertTier::Disk);
    assert_eq!(per_token, 32); // estimator family unchanged

    let ledger = moe_tier::ExpertLedger::new();
    for expert in 0..8u32 {
        ledger.admit(
            moe_tier::ExpertKey {
                model: "stub".to_owned(),
                layer: 0,
                expert,
            },
            plan.tier_of(expert),
            256,
            Some(2 * 256),
        );
    }
    assert_eq!(ledger.misses(), 8);
    assert_eq!(ledger.hits(), 0);
    assert_eq!(ledger.placements(moe_tier::ExpertTier::CpuHot), 4);
    let body = ledger.prometheus();
    assert!(
        body.contains(r#"honkbox_cache_placements{tier="moe_tier_cpu_hot"} 4"#),
        "{body}"
    );
    assert!(
        body.contains(r#"honkbox_cache_misses_total{kind="moe_tier"} 8"#),
        "{body}"
    );
}

/// The KV cache's byte math: one token costs the K and the V cache per
/// layer, and `Q8_0` halves it.
/// The KV spill seam: the same over-budget prompt fails under the default
/// `Refuse` policy (byte-identical to the historical "fills `n_ctx`" error)
/// and is accepted under the opt-in lossy `DropOldest` mode, which
/// permanently drops the oldest prompt tokens; the default option value
/// IS `Refuse`.
#[test]
fn kv_spill_seam_refuse_default_drop_oldest_opt_in() {
    let per_token = kv_cache_bytes_per_token(8, 1, KvQuant::F16); // 32
    // Default is Refuse: identical named failure to the plain path.
    assert_eq!(LlmOptions::default().kv_spill, KvSpill::Refuse);
    let refused = plan_prompt_kv(LlmOptions::default().kv_spill, 600, 512, per_token, 0);
    assert!(refused.is_err(), "over-budget prompt refused by default");
    let message = refused.expect_err("refused");
    assert!(message.contains("fills n_ctx"), "{message}");
    // Under the ceiling both policies are a no-op.
    for spill in [KvSpill::Refuse, KvSpill::DropOldest] {
        assert_eq!(plan_prompt_kv(spill, 100, 512, per_token, 0), Ok(None));
    }
    // Opt-in drop-oldest: 600 tokens against a 512 window permanently
    // drops the oldest 88 tokens; only the newest window is attended.
    let plan = plan_prompt_kv(KvSpill::DropOldest, 600, 512, per_token, 0)
        .expect("drop_oldest accepts over budget")
        .expect("plan present");
    assert_eq!(plan.tokens_spilled, 88);
    assert_eq!(plan.pages, 1);
    assert_eq!(plan.spill_bytes, 88 * per_token);
}

#[test]
fn kv_cache_bytes_scale_with_quant() {
    // 8-wide embedding, 1 layer: F16 -> 8 * 2 (K+V) * 2 bytes = 32.
    assert_eq!(kv_cache_bytes_per_token(8, 1, KvQuant::F16), 32);
    assert_eq!(kv_cache_bytes_per_token(8, 1, KvQuant::Q8_0), 16);
    // The 4-bit types round the true 0.625 bytes/element UP: sizing is
    // conservative (the VRAM clamp may over-estimate, never under).
    assert_eq!(kv_cache_bytes_per_token(8, 1, KvQuant::Q4_0), 16);
    assert_eq!(kv_cache_bytes_per_token(8, 1, KvQuant::Iq4Nl), 16);
    assert_eq!(kv_cache_bytes_per_token(8, 1, KvQuant::Bf16), 32);
    assert_eq!(kv_cache_bytes(100, 8, 1, KvQuant::F16), 3200);
}

/// The Moe expert-cache policy: an explicit config wins (0 = off), the
/// auto arm uses the ledger's spare VRAM, missing figures disable.
#[test]
fn moe_cache_policy_prefers_config_then_spare_vram() {
    const MIB: u64 = 1024 * 1024;
    // Explicit config wins verbatim; 0 means disabled.
    assert_eq!(
        moe_cache_bytes(Some(256), Some(1 << 30), Some(0)),
        Some(256 * MIB)
    );
    assert_eq!(moe_cache_bytes(Some(0), Some(1 << 30), Some(0)), None);
    // Auto arm: capacity minus planned VRAM.
    assert_eq!(
        moe_cache_bytes(None, Some(10 * MIB), Some(3 * MIB)),
        Some(7 * MIB)
    );
    // Fully-planned VRAM leaves no spare; an over-planned ledger saturates.
    assert_eq!(moe_cache_bytes(None, Some(3 * MIB), Some(3 * MIB)), None);
    assert_eq!(moe_cache_bytes(None, Some(MIB), Some(9 * MIB)), None);
    // Any missing figure means no derivation, never a guess.
    assert_eq!(moe_cache_bytes(None, None, Some(0)), None);
    assert_eq!(moe_cache_bytes(None, Some(1 << 30), None), None);
    assert_eq!(moe_cache_bytes(None, None, None), None);
}

/// The Moe knobs default to upstream behavior (unconfigured), and
/// `is_configured` reports exactly explicit intent.
#[test]
fn moe_cache_settings_default_unconfigured() {
    let defaults = LlmOptions::default();
    assert!(!defaults.moe_cache.is_configured());
    assert_eq!(defaults.moe_cache, MoeCacheSettings::default());
    let explicit = MoeCacheSettings {
        bytes: Some(1),
        cpu_share: None,
    };
    assert!(explicit.is_configured());
    let share_only = MoeCacheSettings {
        bytes: None,
        cpu_share: Some(0.5),
    };
    assert!(share_only.is_configured());
}

/// The context size IS the cache budget: the clamp keeps the cache
/// inside the operator's ceiling and never returns 0.
#[test]
fn clamp_n_ctx_respects_the_budget() {
    // No ceiling -> the context size is unchanged.
    assert_eq!(clamp_n_ctx(8192, None, 4096, 32, KvQuant::F16), 8192);
    // 4096 * 32 layers * 2 (K+V) * 2 bytes = 524288 bytes per token, so
    // a 1 MiB ceiling buys exactly two tokens.
    assert_eq!(clamp_n_ctx(8192, Some(1 << 20), 4096, 32, KvQuant::F16), 2);
    // `Q8_0` halves the bytes per token: twice the tokens fit.
    assert_eq!(clamp_n_ctx(8192, Some(1 << 20), 4096, 32, KvQuant::Q8_0), 4);
    assert_eq!(clamp_n_ctx(8192, Some(1 << 20), 4096, 32, KvQuant::Q4_0), 4);
    assert_eq!(
        clamp_n_ctx(8192, Some(1 << 20), 4096, 32, KvQuant::Iq4Nl),
        4
    );
    // A ceiling too small for one token still keeps one token (a
    // zero-sized context would fail every request instead).
    assert_eq!(clamp_n_ctx(8192, Some(1), 4096, 32, KvQuant::F16), 1);
    // The clamp never grows the context.
    assert_eq!(clamp_n_ctx(1, Some(1 << 30), 4096, 32, KvQuant::F16), 1);
}

#[test]
fn stub_tools_call_first_tool_with_schema_arguments() {
    let llm = StubLlm::default();
    let mut req = req();
    req.tools_json = Some(TOOLS_JSON.to_owned());
    let resp = llm.complete(&req).unwrap();
    assert_eq!(resp.tool_calls.len(), 1);
    assert_eq!(resp.tool_calls[0].name, "lookup_weather");
    assert_eq!(resp.tool_calls[0].arguments, r#"{"city":"stub"}"#);
    assert_eq!(resp.text, "");
    // Streaming mirrors the parsed calls (route frames the fragments).
    let streamed = llm.complete_stream(&req, &mut |_| {}).unwrap();
    assert_eq!(streamed.tool_calls, resp.tool_calls);
}

#[test]
fn stub_tool_choice_none_suppresses_calls() {
    let llm = StubLlm::default();
    let mut req = req();
    req.tools_json = Some(TOOLS_JSON.to_owned());
    req.tool_choice_none = true;
    let resp = llm.complete(&req).unwrap();
    assert_eq!(resp.tool_calls, [] as [ToolCallOut; 0]);
    assert!(resp.text.contains("hello"));
}

#[test]
fn stub_json_object_yields_parseable_content() {
    let llm = StubLlm::default();
    let mut object_req = req();
    object_req.json_object = true;
    let resp = llm.complete(&object_req).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&resp.text).unwrap();
    assert_eq!(parsed["reply"], "stub reply to: hello");
    // Raw grammar behaves the same on the stub (deterministic JSON).
    let mut grammar_req = req();
    grammar_req.grammar = Some("root ::= \"{}\"".to_owned());
    let grammar_resp = llm.complete(&grammar_req).unwrap();
    serde_json::from_str::<serde_json::Value>(&grammar_resp.text).unwrap();
}

#[test]
fn stub_tool_role_round_trip_is_plain_text() {
    let llm = StubLlm::default();
    let mut req = req();
    req.messages = vec![
        ChatMessage {
            role: Role::User,
            content: "weather?".to_string(),
            ..ChatMessage::default()
        },
        ChatMessage {
            role: Role::Assistant,
            content: String::new(),
            tool_call_id: None,
            tool_calls: vec![ToolCallSpec {
                id: "call_1".to_owned(),
                name: "lookup_weather".to_owned(),
                arguments: r#"{"city":"Reykjavik"}"#.to_owned(),
            }],
            ..ChatMessage::default()
        },
        ChatMessage {
            role: Role::Tool,
            content: "4C, raining".to_string(),
            tool_call_id: Some("call_1".to_owned()),
            ..ChatMessage::default()
        },
    ];
    let resp = llm.complete(&req).unwrap();
    assert_eq!(resp.tool_calls, [] as [ToolCallOut; 0]);
    assert!(resp.text.contains("4C, raining"));
}

#[test]
fn stub_round_trip() {
    let llm = StubLlm::default();
    assert_eq!(llm.backend_id(), "stub-llm");
    let resp = llm.complete(&req()).unwrap();
    assert_eq!(resp.backend_id, "stub-llm");
    assert!(resp.text.contains("hello"));

    let mut pieces = Vec::new();
    let streamed = llm
        .complete_stream(&req(), &mut |s: &str| pieces.push(s.to_string()))
        .unwrap();
    assert_eq!(streamed.text, resp.text);
    assert_eq!(streamed.text, pieces.concat());
}

#[test]
fn abort_stops_stub_stream_and_returns_partial() {
    let llm = StubLlm::default();
    let mut pieces = Vec::new();
    // Abort before the run captures its generation: contract says this
    // may be missed, so abort mid-stream via the sink callback instead.
    let llm2 = std::sync::Arc::new(StubLlm::default());
    let llm3 = std::sync::Arc::clone(&llm2);
    let streamed = llm2
        .complete_stream(&req(), &mut |s: &str| {
            pieces.push(s.to_string());
            // Cancel after the first piece: the loop must stop at the
            // next checkpoint and return the partial text as `Ok`.
            llm3.abort();
        })
        .unwrap();
    assert_eq!(pieces.len(), 1, "stream stopped right after the abort");
    assert_eq!(streamed.text, pieces.concat());
    assert_eq!(streamed.tokens, 1);
    // `complete` is unaffected by a stale abort from a finished run.
    let fresh = llm.complete(&req()).unwrap();
    assert!(fresh.text.contains("hello"));
}

#[test]
fn abort_with_no_generation_is_noop() {
    let llm = StubLlm::default();
    llm.abort();
    llm.abort();
    let resp = llm.complete_stream(&req(), &mut |_| {}).unwrap();
    assert!(resp.text.contains("hello"));
}

#[test]
fn load_missing_file_errors() {
    let err = LlamaCppLlm::load(Path::new("/nonexistent/model.gguf"), &LlmOptions::default())
        .unwrap_err();
    assert!(matches!(err, LlmError::Load(_)));
}

#[test]
fn load_missing_mmproj_errors_before_backend_init() {
    // The projector existence check is fail-fast (before backend init and
    // model load), so the error names the mmproj even though the "model"
    // file is also garbage — the misconfiguration is the operator's to
    // fix, never a silent text-only start.
    let base = honkbox_residency::bucket_dir("llm-worker-tests")
        .expect("tmp bucket")
        .join(format!("honkbox-llm-mmproj-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();
    let model = base.join("model.gguf");
    std::fs::write(&model, b"not a gguf").unwrap();
    let opts = LlmOptions {
        mmproj_path: Some(base.join("missing-mmproj.gguf")),
        ..LlmOptions::default()
    };
    let err = LlamaCppLlm::load(&model, &opts).unwrap_err();
    std::fs::remove_dir_all(&base).unwrap();
    let LlmError::Load(message) = err else {
        panic!("expected Load error, got {err:?}");
    };
    assert!(message.contains("mmproj file not found"), "{message}");
}

#[test]
fn stub_accepts_image_attachments_as_emulated_text() {
    // The stub emulates vision requests: image attachments ride along,
    // the reply stays the canned text (no vision inference happens).
    let llm = StubLlm::default();
    let mut req = req();
    req.messages[0].images = vec![ChatImage::new(vec![1, 2, 3])];
    let resp = llm.complete(&req).unwrap();
    assert!(resp.text.contains("hello"));
    // Debug never prints pixel bytes.
    assert_eq!(
        format!("{:?}", ChatImage::new(vec![9; 700_000])),
        "ChatImage(700000 bytes)"
    );
    assert_eq!(ChatImage::new(Vec::new()).len(), 0);
    assert_eq!(ChatImage::new(vec![1, 2]).len(), 2);
}

#[test]
fn stub_seed_is_deterministic() {
    // The stub has no sampler, but the seed-honored contract holds at the
    // worker API level: two same-seed runs are byte-identical in text and
    // token counts, with or without a seed supplied.
    let llm = StubLlm::default();
    let mut seeded = req();
    seeded.seed = Some(42);
    let a = llm.complete(&seeded).unwrap();
    let b = llm.complete(&seeded).unwrap();
    assert_eq!(a.text, b.text);
    assert_eq!(a.tokens, b.tokens);
    assert_eq!(a.prompt_tokens, b.prompt_tokens);
    let unseeded = llm.complete(&req()).unwrap();
    assert_eq!(unseeded.text, a.text);
    assert_eq!(unseeded.tokens, a.tokens);
}

#[test]
fn stub_stream_reports_prompt_tokens_in_final_event() {
    // Stream contract: pieces go through the sink, and the final
    // `ChatResponse` carries `prompt_tokens` (0 for the stub).
    let llm = StubLlm::default();
    let resp = llm.complete_stream(&req(), &mut |_| {}).unwrap();
    assert_eq!(resp.prompt_tokens, 0);
    assert!(resp.tokens > 0);
}

#[test]
fn kv_quant_labels_round_trip() {
    for quant in KvQuant::ALL {
        assert_eq!(KvQuant::parse(quant.label()), Some(quant));
    }
    assert_eq!(KvQuant::parse("f16"), Some(KvQuant::F16));
    assert_eq!(KvQuant::parse("iq4_nl"), Some(KvQuant::Iq4Nl));
    assert_eq!(KvQuant::parse("q6_k"), None);
    // F16 stays the default (TASK-llm-kv-type-widening: no default change
    // before measurement).
    assert_eq!(KvQuant::default(), KvQuant::F16);
}

#[test]
fn stub_logits_topk_returns_named_unsupported_error() {
    let stub = StubLlm::default();
    let pipe: &dyn LlmPipeline = &stub;
    let err = pipe
        .logits_topk("hello", 8, 1)
        .expect_err("stub must not fake logits");
    let LlmError::Unsupported(message) = &err else {
        panic!("expected LlmError::Unsupported, got {err:?}");
    };
    assert!(message.contains("logits_topk"), "{message}");
    assert!(message.contains("stub-llm"), "{message}");
}

#[test]
fn stub_json_schema_reply_conforms_to_schema() {
    const SCHEMA: &str = r#"{"type":"object","properties":{"city":{"type":"string"},"temp":{"type":"number"}},"required":["city","temp"]}"#;
    let llm = StubLlm::default();
    let mut request = req();
    request.json_schema = Some(SCHEMA.to_owned());
    let reply = llm.complete(&request).expect("schema reply");
    let value: serde_json::Value = serde_json::from_str(&reply.text).expect("schema-shaped JSON");
    assert!(value["city"].is_string());
    assert!(value["temp"].is_number());
}

#[test]
fn stub_unknown_tool_is_named_refusal_not_first_tool() {
    let llm = StubLlm::default();
    let mut request = req();
    request.tools_json = Some(TOOLS_JSON.to_owned());
    request.messages.push(ChatMessage {
        role: Role::Assistant,
        tool_calls: vec![ToolCallSpec {
            id: "c1".to_owned(),
            name: "missing_tool".to_owned(),
            arguments: "{}".to_owned(),
        }],
        ..ChatMessage::default()
    });
    let error = llm
        .complete(&request)
        .expect_err("unknown tool must be refused");
    assert!(
        matches!(&error, LlmError::InvalidRequest(message) if message.contains("missing_tool"))
    );
    let mut pieces = Vec::new();
    let stream_error = llm
        .complete_stream(&request, &mut |piece| pieces.push(piece.to_owned()))
        .expect_err("stream must refuse too");
    assert_eq!(pieces, Vec::<String>::new());
    assert!(format!("{stream_error}").contains("missing_tool"));
}

#[test]
fn stub_unmappable_schema_is_named_error() {
    let llm = StubLlm::default();
    let mut request = req();
    request.json_schema = Some("not-json".to_owned());
    let error = llm
        .complete(&request)
        .expect_err("unmappable schema must be refused");
    assert!(matches!(&error, LlmError::InvalidRequest(message) if message.contains("json_schema")));
}

#[test]
fn stub_text_only_phase_timings_reconcile_with_wall_time() {
    let llm = StubLlm::default();
    let resp = llm.complete(&req()).expect("stub text reply");
    assert!(
        resp.prefill_ms.saturating_add(resp.decode_ms) <= resp.millis,
        "phase sum {} + {} exceeded wall millis {}",
        resp.prefill_ms,
        resp.decode_ms,
        resp.millis
    );
    assert!(resp.sampler_ms <= resp.decode_ms);
    assert_eq!(resp.projector_ms, None);
    assert_eq!(resp.drafted, 0);
    assert_eq!(resp.accepted, 0);

    let stream = llm
        .complete_stream(&req(), &mut |_| {})
        .expect("stub stream reply");
    assert!(stream.prefill_ms.saturating_add(stream.decode_ms) <= stream.millis);
    assert!(stream.sampler_ms <= stream.decode_ms);
    assert_eq!(stream.projector_ms, None);
    assert_eq!(stream.drafted, 0);
    assert_eq!(stream.accepted, 0);
}

#[test]
fn stub_vision_request_reports_nonzero_projector_ms() {
    let llm = StubLlm::default();
    let mut request = req();
    request.messages[0]
        .images
        .push(ChatImage::new(vec![1, 2, 3, 4]));
    let resp = llm.complete(&request).expect("stub vision reply");
    let projector_ms = resp
        .projector_ms
        .expect("vision request must report projector_ms");
    assert!(projector_ms > 0);
    assert!(projector_ms <= resp.prefill_ms);
    assert!(resp.prefill_ms.saturating_add(resp.decode_ms) <= resp.millis);
    assert!(resp.sampler_ms <= resp.decode_ms);
    assert_eq!(resp.drafted, 0);
    assert_eq!(resp.accepted, 0);
}

#[test]
fn speculative_hook_verification_counts_drafted_and_accepted() {
    fn noop(_: &speculative::DraftOutcome) {}

    let config = speculative::SpeculativeConfig {
        table: speculative::NgramConfig {
            n: 2,
            max_history: 16,
        },
        k: 2,
    };
    let mut hook = speculative::SpeculativeHook::new(config, noop).expect("hook");
    for token in [10u32, 20, 30, 40, 10, 20] {
        hook.observe(token);
    }
    let outcome = hook.verify(&[30, 99]).expect("verify window");
    assert_eq!(outcome.drafted.len(), 2);
    assert_eq!(outcome.accepted.len(), 1);
    assert!(outcome.accepted.len() <= outcome.drafted.len());
}

/// The tokenize seam never runs a sampler or touches KV: the stub's ids are
/// byte ids and the oversize guard mirrors the real backend's `n_ctx` refusal.
#[test]
fn stub_tokenize_seam_is_deterministic_and_guarded() {
    let llm = StubLlm::default();
    let request = TokenizeRequest {
        model: "stub".to_owned(),
        prompt: Some("a b".to_owned()),
        messages: Vec::new(),
    };
    let first = llm.tokenize(&request).expect("tokenize");
    let second = llm.tokenize(&request).expect("tokenize again");
    assert_eq!(first, second);
    assert_eq!(first.tokens, vec![97, 32, 98]);
    assert_eq!(first.count, 3);

    let empty = TokenizeRequest {
        prompt: Some(String::new()),
        ..request.clone()
    };
    assert!(matches!(
        llm.tokenize(&empty),
        Err(LlmError::InvalidRequest(_))
    ));
    let both = TokenizeRequest {
        prompt: Some("a".to_owned()),
        messages: vec![ChatMessage::default()],
        ..request.clone()
    };
    assert!(matches!(
        llm.tokenize(&both),
        Err(LlmError::InvalidRequest(_))
    ));
    let oversize = TokenizeRequest {
        prompt: Some("x".repeat(STUB_TOKENIZE_LIMIT as usize + 1)),
        ..request
    };
    assert!(matches!(llm.tokenize(&oversize), Err(LlmError::Context(_))));
}
