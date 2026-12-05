#![allow(clippy::float_cmp)]
//! `POST /v1/systemone`: typed choice/score/noul decisions with zero
//! generated text.
//!
//! Pure route over the stub pipeline: canned deterministic answers while the
//! static pipeline is the stub and no swap manager owns chat. Every other
//! deployment is the named 501 — a non-decision model, a decision model on
//! a build with no decision inference path, a swap-managed server, or image
//! input without a projector. Both 501 and 400 are terminal for clients (no
//! retry on the same model). No generative fallback lives here — callers
//! fall back, never this endpoint.

use std::collections::BTreeMap;

use honkbox_api_types::{
    DECISION_MODEL_ARCHITECTURE, ModelCatalogEntry, ModelMetadata, SYSTEMONE_MAX_OPTIONS,
    SystemOneAnswer, SystemOneQuestion, SystemOneRequest, SystemOneResponse, SystemOneState,
    SystemOneUsage,
};
use salvo::http::StatusCode;
use salvo::prelude::Response;

use super::AppConfig;
use super::openai_constraints::json_response;

/// Named 501: this deployment cannot serve decisions (see module docs).
const DECISION_UNSUPPORTED: &str = "decision_unsupported";
/// Named 400: the systemone request itself is malformed.
const INVALID_REQUEST: &str = "systemone_invalid_request";

/// `true` exactly when the route answers: the static pipeline is the stub
/// and no swap manager owns chat. `features.decisions` mirrors this
/// predicate, so the flag never promises answers the route 501s.
pub(crate) fn systemone_serves_stub(config: &AppConfig) -> bool {
    config.llm.backend_id() == "stub-llm" && config.swap.is_none()
}

/// `true` when the catalog entry is a decision-model checkpoint (GGUF
/// `general.architecture` is the llama.cpp decision family).
fn is_decision_entry(entry: &ModelCatalogEntry) -> bool {
    matches!(&entry.metadata, Some(ModelMetadata::Gguf(meta))
        if meta.architecture.as_deref() == Some(DECISION_MODEL_ARCHITECTURE))
}

/// Request-shape gate: at least one question, non-empty instructions, and
/// `2..=255` options per choice/score map (the 255 laya-style ceiling).
fn validate_questions(questions: &BTreeMap<String, SystemOneQuestion>) -> Result<(), String> {
    if questions.is_empty() {
        return Err("at least one question is required".to_owned());
    }
    for (id, question) in questions {
        let (kind, instructions, options) = match question {
            SystemOneQuestion::Choice {
                instructions,
                criteria,
            } => ("choice", instructions, Some(criteria)),
            SystemOneQuestion::Score {
                instructions,
                levels,
            } => ("score", instructions, Some(levels)),
            SystemOneQuestion::Noul { instructions } => ("noul", instructions, None),
        };
        if instructions.trim().is_empty() {
            return Err(format!("question {id:?}: instructions must not be empty"));
        }
        if let Some(options) = options
            && !(2..=SYSTEMONE_MAX_OPTIONS).contains(&options.len())
        {
            return Err(format!(
                "question {id:?}: {kind} needs 2..={} options, got {}",
                SYSTEMONE_MAX_OPTIONS,
                options.len()
            ));
        }
    }
    Ok(())
}

/// Whether any state message carries image parts (projector territory).
fn state_has_image(state: &SystemOneState) -> bool {
    match state {
        SystemOneState::Messages(messages) => {
            messages.iter().any(|message| message.content.has_image)
        }
        SystemOneState::Text(_) | SystemOneState::Object(_) => false,
    }
}

/// Canned stub answers: choice → sorted-first option at 1.0 (rest 0.0);
/// score → sorted-first (lowest) level; noul → never abstains. Confidence
/// is always 1.0, `output_tokens` is always 0 — the stub runs no tokenizer
/// and no projection, so the answers are canonical, never measured.
fn stub_answers(
    questions: &BTreeMap<String, SystemOneQuestion>,
) -> BTreeMap<String, SystemOneAnswer> {
    questions
        .iter()
        .map(|(id, question)| {
            let answer = match question {
                SystemOneQuestion::Choice { criteria, .. } => {
                    let choice = criteria.keys().next().cloned().unwrap_or_default();
                    let probabilities = criteria
                        .keys()
                        .map(|key| (key.clone(), f64::from(key == &choice)))
                        .collect();
                    SystemOneAnswer::Choice {
                        choice,
                        probabilities,
                        confidence: 1.0,
                    }
                }
                SystemOneQuestion::Score { levels, .. } => {
                    let score = levels.keys().next().cloned().unwrap_or_default();
                    SystemOneAnswer::Score {
                        score,
                        confidence: 1.0,
                    }
                }
                SystemOneQuestion::Noul { .. } => SystemOneAnswer::Noul {
                    abstain: false,
                    confidence: 1.0,
                },
            };
            (id.clone(), answer)
        })
        .collect()
}

/// `POST /v1/systemone`: typed decisions, zero generated text.
#[utoipa::path(
    post,
    path = "/v1/systemone",
    request_body = SystemOneRequest,
    responses(
        (status = 200, description = "Typed decisions, zero generated text", body = SystemOneResponse),
        (status = 400, description = "Invalid request (shape, unknown model, video/unknown parts)"),
        (status = 501, description = "Decisions unavailable for this model or deployment")
    )
)]
pub(crate) async fn post_systemone(
    config: AppConfig,
    req: SystemOneRequest,
) -> Result<Response, (StatusCode, String)> {
    validate_questions(&req.questions).map_err(|message| {
        (
            StatusCode::BAD_REQUEST,
            format!("{INVALID_REQUEST}: {message}"),
        )
    })?;
    let catalog = config.catalog_snapshot();
    super::validate_model(req.model.as_deref(), config.llm_model.as_deref(), &catalog)
        .map_err(|message| (StatusCode::BAD_REQUEST, message))?;
    // Aliases resolve to their owning slug (chat parity); unknown values
    // already failed above, so the fallback is the startup model or the raw
    // value when neither exists (zero-config stub servers keep working).
    let slug = req
        .model
        .as_deref()
        .and_then(|model| super::resolve_model_slug(model, &catalog).map(str::to_owned))
        .or_else(|| req.model.clone())
        .or_else(|| config.llm_model.clone());
    let entry = slug
        .as_deref()
        .and_then(|slug| super::resolve_model_entry(slug, &catalog));
    if !systemone_serves_stub(&config) {
        let cause = match entry {
            Some(entry) if is_decision_entry(entry) => format!(
                "decision model {:?} is registered but this build has no decision inference path",
                entry.id
            ),
            Some(entry) => format!(
                "model {:?} is not a decision model (GGUF general.architecture != {DECISION_MODEL_ARCHITECTURE:?})",
                entry.id
            ),
            None => "no stub pipeline serves decisions in this deployment".to_owned(),
        };
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            format!("{DECISION_UNSUPPORTED}: {cause}"),
        ));
    }
    if state_has_image(&req.state) {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            format!(
                "{DECISION_UNSUPPORTED}: image input needs an mmproj projector; the stub serves text only"
            ),
        ));
    }
    // Stub parity with chat's capability gate: a catalogued non-decision
    // model is refused by name; the raw startup-configured model (no entry)
    // passes — the operator declared it by hand.
    if let Some(entry) = entry
        && !is_decision_entry(entry)
    {
        return Err((
            StatusCode::NOT_IMPLEMENTED,
            format!(
                "{DECISION_UNSUPPORTED}: model {:?} is not a decision model (GGUF general.architecture != {DECISION_MODEL_ARCHITECTURE:?})",
                entry.id
            ),
        ));
    }
    Ok(json_response(
        StatusCode::OK,
        SystemOneResponse {
            answers: stub_answers(&req.questions),
            usage: SystemOneUsage {
                input_tokens: 0,
                output_tokens: 0,
            },
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choice_two() -> BTreeMap<String, SystemOneQuestion> {
        BTreeMap::from([(
            "q1".to_owned(),
            SystemOneQuestion::Choice {
                instructions: "pick".to_owned(),
                criteria: BTreeMap::from([
                    ("b".to_owned(), "second".to_owned()),
                    ("a".to_owned(), "first".to_owned()),
                ]),
            },
        )])
    }

    #[test]
    fn empty_questions_are_invalid() {
        assert!(validate_questions(&BTreeMap::new()).is_err());
    }

    #[test]
    fn single_option_choice_is_invalid() {
        let questions = BTreeMap::from([(
            "q1".to_owned(),
            SystemOneQuestion::Choice {
                instructions: "pick".to_owned(),
                criteria: BTreeMap::from([("only".to_owned(), "one".to_owned())]),
            },
        )]);
        assert!(validate_questions(&questions).is_err());
    }

    #[test]
    fn over_cap_options_are_invalid() {
        let criteria: BTreeMap<String, String> = (0..=SYSTEMONE_MAX_OPTIONS)
            .map(|n| (format!("opt{n:03}"), "criterion".to_owned()))
            .collect();
        assert_eq!(criteria.len(), SYSTEMONE_MAX_OPTIONS + 1);
        let questions = BTreeMap::from([(
            "q1".to_owned(),
            SystemOneQuestion::Choice {
                instructions: "pick".to_owned(),
                criteria,
            },
        )]);
        assert!(validate_questions(&questions).is_err());
    }

    #[test]
    fn empty_instructions_are_invalid() {
        let questions = BTreeMap::from([(
            "q1".to_owned(),
            SystemOneQuestion::Noul {
                instructions: "   ".to_owned(),
            },
        )]);
        assert!(validate_questions(&questions).is_err());
    }

    #[test]
    fn valid_questions_pass() {
        let mut questions = choice_two();
        questions.insert(
            "q2".to_owned(),
            SystemOneQuestion::Score {
                instructions: "rate".to_owned(),
                levels: BTreeMap::from([
                    ("0".to_owned(), "bad".to_owned()),
                    ("10".to_owned(), "good".to_owned()),
                ]),
            },
        );
        questions.insert(
            "q3".to_owned(),
            SystemOneQuestion::Noul {
                instructions: "decline when unsure".to_owned(),
            },
        );
        assert!(validate_questions(&questions).is_ok());
    }

    #[test]
    fn stub_choice_picks_sorted_first_at_one() {
        let answers = stub_answers(&choice_two());
        let SystemOneAnswer::Choice {
            choice,
            probabilities,
            confidence,
        } = &answers["q1"]
        else {
            panic!("expected a choice answer");
        };
        assert_eq!(choice, "a");
        assert_eq!(*confidence, 1.0);
        assert_eq!(probabilities["a"], 1.0);
        assert_eq!(probabilities["b"], 0.0);
        assert!(
            (probabilities.values().sum::<f64>() - 1.0).abs() < f64::EPSILON,
            "distribution must sum to 1"
        );
    }

    #[test]
    fn stub_score_picks_lowest_level() {
        let questions = BTreeMap::from([(
            "q1".to_owned(),
            SystemOneQuestion::Score {
                instructions: "rate".to_owned(),
                levels: BTreeMap::from([
                    ("10".to_owned(), "good".to_owned()),
                    ("0".to_owned(), "bad".to_owned()),
                ]),
            },
        )]);
        let answers = stub_answers(&questions);
        let SystemOneAnswer::Score { score, confidence } = &answers["q1"] else {
            panic!("expected a score answer");
        };
        assert_eq!(score, "0");
        assert_eq!(*confidence, 1.0);
    }

    #[test]
    fn stub_noul_never_abstains() {
        let questions = BTreeMap::from([(
            "q1".to_owned(),
            SystemOneQuestion::Noul {
                instructions: "decline when unsure".to_owned(),
            },
        )]);
        let answers = stub_answers(&questions);
        let SystemOneAnswer::Noul {
            abstain,
            confidence,
        } = &answers["q1"]
        else {
            panic!("expected a noul answer");
        };
        assert!(!abstain);
        assert_eq!(*confidence, 1.0);
    }
}
