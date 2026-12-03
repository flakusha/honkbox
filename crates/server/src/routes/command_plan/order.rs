//! Deterministic execution order: Kahn's algorithm over the reference
//! edges, ties broken by step id, so authoring order never reaches a plan.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

use honkbox_api_types::COMMAND_PLAN_MAX_DEPTH;

use super::Rejection;
use super::resolve::{Binding, ResolvedStep};
use super::validate::{bad, bounds};

/// Steps in execution order, with each step's upstream ids.
pub(super) struct Ordered<'a> {
    pub(super) steps: Vec<&'a ResolvedStep<'a>>,
    pub(super) deps: BTreeMap<&'a str, BTreeSet<&'a str>>,
}

/// Order the steps. A cycle, or a chain deeper than the command depth bound,
/// is a named 400.
pub(super) fn order<'a>(steps: &'a [ResolvedStep<'a>]) -> Result<Ordered<'a>, Rejection> {
    let deps: BTreeMap<&'a str, BTreeSet<&'a str>> = steps
        .iter()
        .map(|step| {
            let upstream = step
                .inputs
                .values()
                .filter_map(|binding| match binding {
                    Binding::Ref { step, .. } => Some(*step),
                    _ => None,
                })
                .collect();
            (step.id, upstream)
        })
        .collect();
    let mut waiting: BTreeMap<&str, usize> = steps
        .iter()
        .map(|step| (step.id, deps[step.id].len()))
        .collect();
    let mut ready: BinaryHeap<Reverse<&str>> = steps
        .iter()
        .filter(|step| deps[step.id].is_empty())
        .map(|step| Reverse(step.id))
        .collect();
    let mut ordered = Vec::with_capacity(steps.len());
    let mut depth: BTreeMap<&str, usize> = BTreeMap::new();
    while let Some(Reverse(id)) = ready.pop() {
        let step = steps
            .iter()
            .find(|step| step.id == id)
            .expect("every ready id is a resolved step");
        let chain = deps[id].iter().map(|from| depth[from]).max().unwrap_or(0) + 1;
        if chain > COMMAND_PLAN_MAX_DEPTH {
            return Err(bounds(format!(
                "the dependency chain through {id:?} is deeper than {COMMAND_PLAN_MAX_DEPTH} edges"
            )));
        }
        depth.insert(id, chain);
        ordered.push(step);
        for other in steps {
            if deps[other.id].contains(id) {
                let remaining = waiting.get_mut(other.id).expect("resolved step");
                *remaining -= 1;
                if *remaining == 0 {
                    ready.push(Reverse(other.id));
                }
            }
        }
    }
    if ordered.len() != steps.len() {
        return Err(bad(
            "command_cycle",
            "the step graph contains a cycle".to_owned(),
        ));
    }
    Ok(Ordered {
        steps: ordered,
        deps,
    })
}
