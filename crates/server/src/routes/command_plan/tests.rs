//! Planner unit tests over fixture catalogs: the scenario path (no scenario
//! is registered in production until an executor lands) and the ordering
//! rules, without a server or a process-global store.

use std::sync::LazyLock;

use honkbox_api_types::{
    BlockPortType, BlockRef, BlockValue, BlockVerification, BlockVerificationState, CommandPlan,
    CommandPlanReasonCode, CommandPlanRequest, CommandPlanSource, PortDescriptor,
    ScenarioDescriptor,
};
use salvo::http::StatusCode;
use serde_json::{Value, json};

use super::catalog::Catalog;
use super::facts::{PlanFacts, PlanStore};
use super::{Rejection, plan_with};

const PIN: &str = "abababababababababababababababababababababababababababababababab";

fn port(name: &str, port_type: BlockPortType, required: bool) -> PortDescriptor {
    PortDescriptor {
        name: name.to_owned(),
        port_type,
        required,
        default: None,
        max_items: None,
        media: None,
    }
}

static SCENARIOS: LazyLock<Vec<ScenarioDescriptor>> = LazyLock::new(|| {
    vec![ScenarioDescriptor {
        id: "image.refine".to_owned(),
        version: "1".to_owned(),
        sha256: PIN.to_owned(),
        title: "Refine".to_owned(),
        description: "fixture scenario".to_owned(),
        blocks: vec![
            BlockRef {
                id: "image.generate".to_owned(),
                version: "1".to_owned(),
            },
            BlockRef {
                id: "image.resize".to_owned(),
                version: "1".to_owned(),
            },
        ],
        slots: vec![
            port("prompt", BlockPortType::Text, true),
            PortDescriptor {
                default: Some(BlockValue::Text {
                    value: "1024x1024".to_owned(),
                }),
                ..port("size", BlockPortType::Text, false)
            },
        ],
        outputs: vec![port("artifacts", BlockPortType::ArtifactList, true)],
        resource_envelope: "sd.gpu.v1".to_owned(),
        verification: BlockVerification {
            state: BlockVerificationState::Registered,
            evidence: Vec::new(),
        },
        availability: None,
    }]
});

struct FakeStore;

impl PlanStore for FakeStore {
    fn artifact_media(&self, _id: &str) -> Option<&'static str> {
        Some("image/png")
    }

    fn model_known(&self, model: &str) -> bool {
        model == "known-model"
    }
}

fn facts() -> PlanFacts {
    PlanFacts {
        sd_backend: "stub".to_owned(),
        output_formats: vec!["png".to_owned(), "jpeg".to_owned(), "webp".to_owned()],
        gpu_slots: 1,
        gpu_busy: 0,
        artifacts_available: true,
    }
}

fn parse(body: Value) -> CommandPlanRequest {
    serde_json::from_value(body).expect("request parses")
}

fn plan(request: &CommandPlanRequest) -> Result<CommandPlan, Rejection> {
    let catalog = Catalog::new(&crate::routes::command_blocks::BLOCKS, &SCENARIOS);
    plan_with(request, &catalog, &FakeStore, &facts())
}

#[allow(clippy::needless_pass_by_value)]
fn scenario_body(inputs: Value) -> Value {
    json!({
        "schema": "honkbox.command.v1",
        "scenario": {"id": "image.refine", "version": "1"},
        "inputs": inputs,
    })
}

#[allow(clippy::needless_pass_by_value)]
fn step_value(value: Value) -> Value {
    json!({"kind": "value", "value": value})
}

#[allow(clippy::needless_pass_by_value)]
fn resize(id: &str, image: Value) -> Value {
    json!({
        "id": id,
        "block": "image.resize",
        "version": "1",
        "inputs": {
            "image": image,
            "width": {"kind": "value", "value": {"kind": "u64", "value": 8}},
            "height": {"kind": "value", "value": {"kind": "u64", "value": 8}},
        },
    })
}

/// A `first -> ... -> last` resize chain authored in the given order.
fn chain(ids: &[String]) -> Value {
    let literal =
        json!({"kind": "value", "value": {"kind": "artifact", "artifact_id": "0".repeat(64)}});
    let steps: Vec<Value> = ids
        .iter()
        .enumerate()
        .map(|(index, id)| {
            let image = if index == 0 {
                literal.clone()
            } else {
                json!({"kind": "ref", "step": ids[index - 1], "port": "artifacts", "index": 0})
            };
            resize(id, image)
        })
        .collect();
    json!({
        "schema": "honkbox.command.v1",
        "steps": steps,
        "outputs": {"out": {"step": ids[ids.len() - 1], "port": "artifacts", "index": 0}},
    })
}

fn stage_ids(plan: &CommandPlan) -> Vec<&str> {
    plan.stages
        .iter()
        .map(|stage| stage.step.as_str())
        .collect()
}

#[allow(clippy::needless_pass_by_value)]
fn generate(inputs: Value) -> Value {
    json!({
        "schema": "honkbox.command.v1",
        "steps": [{"id": "g", "block": "image.generate", "version": "1", "inputs": inputs}],
        "outputs": {"out": {"step": "g", "port": "artifacts", "index": 0}},
    })
}

fn assert_rejected(body: Value, status: StatusCode, code: &str) {
    let error = plan(&parse(body)).expect_err("rejected");
    assert_eq!((error.0, error.2), (status, code), "{}", error.1);
}

#[test]
fn scenario_plan_is_stable_across_slot_order() {
    let prompt = json!({"kind": "text", "value": "a cube"});
    let size = json!({"kind": "text", "value": "512x512"});
    let first = plan(&parse(scenario_body(
        json!({"prompt": prompt, "size": size}),
    )))
    .expect("scenario plans");
    let second = plan(&parse(scenario_body(
        json!({"size": size, "prompt": prompt}),
    )))
    .expect("scenario plans");
    assert_eq!(first, second);
    assert_eq!(stage_ids(&first), ["s00", "s01"]);
    assert_eq!(first.stages[1].depends_on, ["s00"]);
    assert_eq!(first.stages[0].backend, "stub");
    assert_eq!(first.stages[1].backend, "cpu");
    assert_eq!(
        first.scenario.as_ref().map(|s| s.sha256.as_str()),
        Some(PIN)
    );
    let sources: Vec<CommandPlanSource> = first.inputs.iter().map(|input| input.source).collect();
    assert_eq!(
        sources,
        [CommandPlanSource::Value, CommandPlanSource::Value]
    );
    assert_eq!(first.outputs[0].name, "artifacts");
    assert!(first.outputs[0].slot.is_none());
    let codes: Vec<CommandPlanReasonCode> = first.reasons.iter().map(|r| r.code).collect();
    assert!(codes.contains(&CommandPlanReasonCode::ScenarioExpanded));
    assert!(!codes.contains(&CommandPlanReasonCode::DefaultsMaterialized));
}

#[test]
fn scenario_omitted_optional_slot_takes_the_default() {
    let prompt = json!({"kind": "text", "value": "a cube"});
    let plan = plan(&parse(scenario_body(json!({"prompt": prompt})))).expect("scenario plans");
    assert_eq!(plan.inputs[1].port, "size");
    assert_eq!(plan.inputs[1].source, CommandPlanSource::Default);
    assert!(
        plan.reasons
            .iter()
            .any(|reason| reason.code == CommandPlanReasonCode::DefaultsMaterialized)
    );
}

#[test]
fn scenario_rejections_are_named() {
    let bad = scenario_body;
    assert_rejected(
        json!({"schema": "honkbox.command.v1", "scenario": {"id": "image.refine", "version": "2"}, "inputs": {}}),
        StatusCode::NOT_FOUND,
        "unknown_scenario_version",
    );
    assert_rejected(
        json!({"schema": "honkbox.command.v1", "scenario": {"id": "image.refine", "version": "1", "sha256": "0".repeat(64)}, "inputs": {}}),
        StatusCode::CONFLICT,
        "command_scenario_digest_mismatch",
    );
    assert_rejected(
        bad(
            json!({"prompt": {"kind": "text", "value": "a cube"}, "nope": {"kind": "text", "value": "x"}}),
        ),
        StatusCode::BAD_REQUEST,
        "unknown_slot",
    );
    assert_rejected(
        bad(json!({})),
        StatusCode::BAD_REQUEST,
        "command_required_input_missing",
    );
    assert_rejected(
        bad(json!({"prompt": {"kind": "u64", "value": 1}})),
        StatusCode::BAD_REQUEST,
        "command_input_type_mismatch",
    );
}

#[test]
fn dag_order_is_topological_and_authoring_order_free() {
    let ids = |order: [&str; 3]| order.iter().map(|id| (*id).to_owned()).collect::<Vec<_>>();
    let body = chain(&ids(["a", "b", "c"]));
    let forward = plan(&parse(body.clone())).expect("forward plans");
    let mut shuffled_body = body;
    shuffled_body["steps"]
        .as_array_mut()
        .expect("steps")
        .reverse();
    let shuffled = plan(&parse(shuffled_body)).expect("shuffled plans");
    assert_eq!(forward, shuffled);
    assert_eq!(stage_ids(&forward), ["a", "b", "c"]);
    assert_eq!(forward.stages[0].order, 0);
    assert_eq!(forward.stages[2].depends_on, ["b"]);
    assert_eq!(forward.blocks.len(), 1);
    assert_eq!(forward.outputs[0].name, "out");
    assert_eq!(
        forward.outputs[0]
            .slot
            .as_ref()
            .map(|slot| slot.step.as_str()),
        Some("c")
    );
    assert!(
        forward
            .reasons
            .iter()
            .any(|reason| reason.code == CommandPlanReasonCode::DefaultsMaterialized)
    );
    assert!(
        forward.stages[0].inputs.iter().any(
            |input| input.port == "output_format" && input.source == CommandPlanSource::Default
        )
    );
}

#[test]
fn dag_ties_break_by_step_id() {
    let literal =
        json!({"kind": "value", "value": {"kind": "artifact", "artifact_id": "0".repeat(64)}});
    let upstream = json!({"kind": "ref", "step": "src", "port": "artifacts", "index": 0});
    let body = json!({
        "schema": "honkbox.command.v1",
        "steps": [resize("z", upstream.clone()), resize("src", literal), resize("a", upstream)],
        "outputs": {
            "za": {"step": "z", "port": "artifacts", "index": 0},
            "aa": {"step": "a", "port": "artifacts", "index": 0},
        },
    });
    let plan = plan(&parse(body)).expect("fan-out plans");
    assert_eq!(stage_ids(&plan), ["src", "a", "z"]);
    let names: Vec<&str> = plan
        .outputs
        .iter()
        .map(|output| output.name.as_str())
        .collect();
    assert_eq!(names, ["aa", "za"]);
}

#[test]
fn dag_cycles_depth_and_dead_steps_are_named_rejections() {
    let ids = |n: usize| (0..n).map(|i| format!("n{i:02}")).collect::<Vec<_>>();
    let mut cycle = chain(&ids(3));
    cycle["steps"][0]["inputs"]["image"] =
        json!({"kind": "ref", "step": "n02", "port": "artifacts", "index": 0});
    assert_rejected(cycle, StatusCode::BAD_REQUEST, "command_cycle");
    assert_rejected(
        chain(&ids(17)),
        StatusCode::BAD_REQUEST,
        "command_plan_bounds",
    );
    let mut dead = chain(&ids(3));
    dead["outputs"]["out"]["step"] = json!("n01");
    assert_rejected(dead, StatusCode::BAD_REQUEST, "command_unused_step");
}

#[test]
fn dag_literals_are_checked_against_the_facts() {
    let prompt = json!({"kind": "text", "value": "a cube"});
    let with = |extra: Value| {
        let mut inputs = json!({});
        if let Some(extra) = extra.as_object() {
            for (key, value) in extra {
                inputs[key] = step_value(value.clone());
            }
        }
        inputs["prompt"] = step_value(prompt.clone());
        inputs
    };
    assert_rejected(
        generate(with(json!({"steps": {"kind": "u64", "value": 101}}))),
        StatusCode::BAD_REQUEST,
        "command_limit_exceeded",
    );
    assert_rejected(
        generate(with(
            json!({"cfg_scale": {"kind": "number", "value": 99.0}}),
        )),
        StatusCode::BAD_REQUEST,
        "command_limit_exceeded",
    );
    assert_rejected(
        generate(with(
            json!({"size": {"kind": "text", "value": "4096x1024"}}),
        )),
        StatusCode::BAD_REQUEST,
        "command_limit_exceeded",
    );
    assert_rejected(
        generate(with(
            json!({"output_format": {"kind": "enum", "value": "gif"}}),
        )),
        StatusCode::BAD_REQUEST,
        "unsupported_enum_value",
    );
    assert_rejected(
        generate(with(
            json!({"model": {"kind": "model", "slug": "missing-model"}}),
        )),
        StatusCode::NOT_FOUND,
        "unknown_model",
    );
    let ok = plan(&parse(generate(with(json!({
        "model": {"kind": "model", "slug": "known-model"},
        "steps": {"kind": "u64", "value": 20},
    })))))
    .expect("within limits");
    assert_eq!(ok.stages[0].backend, "stub");
    assert_eq!(ok.stages[0].resource_kind, "sd");
}

#[test]
fn feasibility_and_requirements_follow_the_facts() {
    let catalog = Catalog::new(&crate::routes::command_blocks::BLOCKS, &SCENARIOS);
    let mut zero_slots = facts();
    zero_slots.gpu_slots = 0;
    let gpu = parse(generate(json!({
        "prompt": step_value(json!({"kind": "text", "value": "a cube"})),
    })));
    let error = plan_with(&gpu, &catalog, &FakeStore, &zero_slots).expect_err("infeasible");
    assert_eq!(
        (error.0, error.2),
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "command_resource_infeasible"
        )
    );
    let cpu = parse(chain(&["a".to_owned(), "b".to_owned()]));
    plan_with(&cpu, &catalog, &FakeStore, &zero_slots).expect("cpu stages need no gpu slot");
    let mut no_store = facts();
    no_store.artifacts_available = false;
    let error = plan_with(&cpu, &catalog, &FakeStore, &no_store).expect_err("no store");
    assert_eq!(
        (error.0, error.2),
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "artifact_store_unavailable"
        )
    );
    let mut external = generate(json!({
        "prompt": step_value(json!({"kind": "text", "value": "a cube"})),
    }));
    external["policy"] = json!({"allow_external": true});
    assert_rejected(
        external,
        StatusCode::NOT_IMPLEMENTED,
        "external_stages_unsupported",
    );
}
