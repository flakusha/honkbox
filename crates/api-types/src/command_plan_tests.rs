//! Wire-contract tests for the `POST /v1/commands/plan` DTOs: closed
//! vocabularies, policy defaults, round-trips, and the generated shapes the
//! client depends on.

use serde_json::{Value, json};
use ts_rs::TS;
use utoipa::{PartialSchema, ToSchema};

use super::{
    COMMAND_PLAN_SCHEMA, CommandOptimization, CommandPlanBoundInput, CommandPlanInput,
    CommandPlanPolicy, CommandPlanRequest, CommandPlanScenario, CommandPriority,
};

fn base() -> Value {
    json!({
        "schema": "honkbox.command.v1",
        "steps": [
            {
                "id": "gen",
                "block": "image.generate",
                "version": "1",
                "inputs": {"prompt": {"kind": "value", "value": {"kind": "text", "value": "a cube"}}},
            },
            {
                "id": "cut",
                "block": "image.resize",
                "version": "1",
                "inputs": {
                    "image": {"kind": "ref", "step": "gen", "port": "artifacts", "index": 0},
                    "width": {"kind": "value", "value": {"kind": "u64", "value": 512}},
                },
            },
        ],
        "outputs": {"out": {"step": "cut", "port": "artifacts", "index": 0}},
    })
}

fn parse(value: Value) -> Result<CommandPlanRequest, serde_json::Error> {
    serde_json::from_value(value)
}

/// Every edit must be a rejection: the request is closed to unknown fields
/// and open vocabularies at every level.
type Edit = (&'static str, fn(&mut Value));

fn edits() -> Vec<Edit> {
    vec![
        ("unknown field", |value| value["extra"] = json!(1)),
        ("open optimization", |value| {
            value["policy"]["optimization"] = json!("best_effort");
        }),
        ("open priority", |value| {
            value["policy"]["priority"] = json!("urgent");
        }),
        ("open input kind", |value| {
            value["steps"][1]["inputs"]["image"] = json!({"kind": "pipe", "step": "gen"});
        }),
        ("unknown value kind", |value| {
            value["steps"][0]["inputs"]["prompt"]["value"] = json!({"kind": "json", "value": {}});
        }),
        ("malformed artifact id", |value| {
            value["steps"][1]["inputs"]["image"] =
                json!({"kind": "value", "value": {"kind": "artifact", "artifact_id": "abc"}});
        }),
        ("extra ref field", |value| {
            value["steps"][1]["inputs"]["image"]["extra"] = json!(1);
        }),
        ("negative count", |value| {
            value["steps"][1]["inputs"]["width"]["value"]["value"] = json!(-1);
        }),
    ]
}

#[test]
fn command_plan_request_is_closed() {
    parse(base()).expect("valid request parses");
    for (label, edit) in edits() {
        let mut value = base();
        edit(&mut value);
        let snapshot = value.clone();
        assert!(parse(value).is_err(), "{label}: {snapshot}");
    }
}

#[test]
fn command_plan_policy_defaults_and_round_trip() {
    let request = parse(base()).expect("request");
    assert_eq!(request.policy, CommandPlanPolicy::default());
    assert_eq!(request.policy.optimization, CommandOptimization::Exact);
    assert_eq!(request.policy.priority, CommandPriority::Background);
    assert_eq!(request.policy.max_wall_secs, 120);
    assert!(!request.policy.allow_external);
    let explicit = parse(json!({
        "schema": COMMAND_PLAN_SCHEMA,
        "scenario": {"id": "image.refine", "version": "1"},
        "inputs": {"prompt": {"kind": "text", "value": "a cube"}},
        "policy": {"allow_external": true, "priority": "interactive", "max_wall_secs": 60},
    }))
    .expect("scenario request");
    assert_eq!(
        explicit.scenario,
        Some(CommandPlanScenario {
            id: "image.refine".to_owned(),
            version: "1".to_owned(),
            sha256: None,
        })
    );
    assert!(explicit.policy.allow_external);
    assert_eq!(explicit.policy.priority, CommandPriority::Interactive);
    assert_eq!(explicit.policy.max_wall_secs, 60);
    // Omitted optionals stay omitted, so a round-trip is byte-stable.
    let wire = serde_json::to_value(&request).expect("serialize");
    assert_eq!(wire["scenario"], Value::Null);
    assert_eq!(wire["steps"][0]["sha256"], Value::Null);
    assert_eq!(wire["steps"][1]["inputs"]["image"]["index"], 0);
    assert_eq!(parse(wire).expect("reparses"), request);
}

#[test]
fn command_plan_omitted_fields_are_optional_in_ts() {
    let config = ts_rs::Config::new();
    let scenario = CommandPlanScenario::decl(&config);
    assert!(
        scenario.contains("sha256?: string | null"),
        "sha256 must be optional in TS: {scenario}"
    );
    let request = CommandPlanRequest::decl(&config);
    assert!(
        request.contains("scenario?: CommandPlanScenario | null"),
        "scenario must be optional in TS: {request}"
    );
    assert!(
        request.contains("inputs?: { [key in string]: BlockValue }"),
        "inputs must be a string-keyed map in TS: {request}"
    );
    let bound = CommandPlanBoundInput::decl(&config);
    assert!(
        bound.contains("from?: CommandPlanSlot | null"),
        "from must be optional in TS: {bound}"
    );
}

#[test]
fn command_plan_openapi_schemas_typed_unions() {
    let request = serde_json::to_value(<CommandPlanRequest as PartialSchema>::schema())
        .expect("request schema serializes");
    assert_eq!(request["type"], "object");
    assert_eq!(request["properties"]["schema"]["type"], "string");
    assert_eq!(
        request["properties"]["policy"]["$ref"],
        "#/components/schemas/CommandPlanPolicy"
    );
    let input = serde_json::to_value(<CommandPlanInput as PartialSchema>::schema())
        .expect("input schema serializes");
    assert_eq!(<CommandPlanInput as ToSchema>::name(), "CommandPlanInput");
    assert!(
        input["oneOf"][0]["properties"]["value"].is_object()
            && input["oneOf"][1]["properties"]["step"].is_object(),
        "{input}"
    );
}
