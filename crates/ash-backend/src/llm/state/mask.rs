//! Additive causal, sliding-window and packed-segment attention masks.

use super::plan::{KvPlan, checked_mul, error, nonzero, u32_shape};
use honkbox_llm_worker::LlmError;
use std::ops::Range;

/// Absolute position within one packed segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenPosition {
    /// Packed segment identifier. Equal identifiers share causal visibility.
    pub segment: u32,
    /// Zero-based position inside the segment, including any plan offset.
    pub position: u64,
}

/// Visibility applied to one query/key position matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskMode {
    /// All earlier keys in the same segment.
    Causal,
    /// Earlier keys in the same segment within `window` tokens.
    Sliding {
        /// Non-zero inclusive lookback distance (`query - key < window`).
        window: usize,
    },
    /// Block-diagonal packed visibility with an optional sliding window.
    Packed {
        /// `None` permits the whole segment; `Some` bounds lookback.
        window: Option<usize>,
    },
}

/// Row-major additive mask plus the positions that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct AdditiveMask {
    /// `0.0` allows a key; `-INFINITY` blocks it.
    pub values: Vec<f32>,
    /// Query positions in row order.
    pub queries: Vec<TokenPosition>,
    /// Retained key positions in column order.
    pub keys: Vec<TokenPosition>,
}

/// Largest `f32` element count materialized by one mask row block (4 MiB).
///
/// Attention consumes the causal/window mask one bounded block of query rows
/// at a time, so peak mask memory is this budget instead of `queries * keys`.
pub const MASK_BLOCK_ELEMENTS: usize = 1 << 20;

/// Query rows per mask block for a `key_rows`-wide mask.
///
/// At least one row is always admitted so a single row wider than the budget
/// still makes progress.
#[must_use]
pub fn mask_block_rows(key_rows: usize) -> usize {
    (MASK_BLOCK_ELEMENTS / key_rows.max(1)).max(1)
}

/// Build and validate a mask before attention dispatch.
pub fn build_mask(
    plan: &KvPlan,
    queries: &[TokenPosition],
    keys: &[TokenPosition],
    mode: MaskMode,
) -> Result<AdditiveMask, LlmError> {
    let values = build_mask_rows(plan, queries, keys, mode, 0..queries.len())?;
    Ok(AdditiveMask {
        values,
        queries: queries.to_vec(),
        keys: keys.to_vec(),
    })
}

/// Build only query rows `rows` of the additive mask.
///
/// Attention iterates [`mask_block_rows`] blocks instead of materializing the
/// full `queries.len() * keys.len()` matrix.
pub fn build_mask_rows(
    plan: &KvPlan,
    queries: &[TokenPosition],
    keys: &[TokenPosition],
    mode: MaskMode,
    rows: Range<usize>,
) -> Result<Vec<f32>, LlmError> {
    nonzero(queries.len(), "mask", &plan.name, "query rows")?;
    u32_shape(queries.len(), "mask", &plan.name, "query rows")?;
    u32_shape(keys.len(), "mask", &plan.name, "key rows")?;
    if rows.start >= rows.end || rows.end > queries.len() {
        return Err(error(
            "mask",
            &plan.name,
            "rows",
            "must be a non-empty range within query rows",
        ));
    }
    let window = match mode {
        MaskMode::Causal => None,
        MaskMode::Sliding { window } => Some(window),
        MaskMode::Packed { window } => window,
    };
    if let Some(window) = window {
        nonzero(window, "mask", &plan.name, "window")?;
        u32_shape(window, "mask", &plan.name, "window")?;
        if window > plan.context_capacity {
            return Err(error(
                "mask",
                &plan.name,
                "window",
                "must not exceed context_capacity",
            ));
        }
    }
    let elements = checked_mul(
        rows.end - rows.start,
        keys.len(),
        "mask",
        &plan.name,
        "elements",
    )?;
    u32_shape(elements, "mask", &plan.name, "elements")?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(elements)
        .map_err(|_| error("mask", &plan.name, "values", "allocation failed"))?;
    for (row, query) in queries[rows.clone()].iter().enumerate() {
        let mut visible = false;
        for key in keys {
            let same_segment = query.segment == key.segment;
            let causal = same_segment && query.position >= key.position;
            let in_window = window.is_none_or(|window| {
                query.position.saturating_sub(key.position)
                    < u64::try_from(window).expect("u32 window")
            });
            if causal && in_window {
                values.push(0.0);
                visible = true;
            } else {
                values.push(f32::NEG_INFINITY);
            }
        }
        if !visible {
            return Err(error(
                "mask",
                &plan.name,
                &format!("query row {}", rows.start + row),
                "has no visible key (segment/position/window malformed or all masked)",
            ));
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    fn plan(context_capacity: usize) -> KvPlan {
        KvPlan {
            name: "kv".into(),
            query_heads: 2,
            kv_heads: 1,
            head_dim: 2,
            value_dim: 2,
            context_capacity,
            sliding_window: None,
            element_bytes: 4,
        }
    }

    fn positions(count: usize, segment: u32) -> Vec<TokenPosition> {
        (0..count)
            .map(|position| TokenPosition {
                segment,
                position: u64::try_from(position).expect("small"),
            })
            .collect()
    }

    const MODES: [MaskMode; 4] = [
        MaskMode::Causal,
        MaskMode::Sliding { window: 3 },
        MaskMode::Packed { window: None },
        MaskMode::Packed { window: Some(2) },
    ];

    fn check_blocks(plan: &KvPlan, queries: &[TokenPosition], keys: &[TokenPosition]) {
        for mode in MODES {
            let full = build_mask(plan, queries, keys, mode).expect("full").values;
            for start in 0..queries.len() {
                for len in 1..=3.min(queries.len() - start) {
                    let rows = build_mask_rows(plan, queries, keys, mode, start..start + len)
                        .expect("rows");
                    assert_eq!(
                        rows,
                        full[start * keys.len()..(start + len) * keys.len()],
                        "mode {mode:?} rows {start}..{}",
                        start + len
                    );
                }
            }
        }
    }

    #[test]
    fn mask_rows_match_full_materialization() {
        check_blocks(&plan(64), &positions(11, 0), &positions(11, 0));
    }

    #[test]
    fn mask_rows_match_full_materialization_packed() {
        let queries = [
            TokenPosition {
                segment: 0,
                position: 0,
            },
            TokenPosition {
                segment: 0,
                position: 1,
            },
            TokenPosition {
                segment: 1,
                position: 0,
            },
            TokenPosition {
                segment: 1,
                position: 1,
            },
            TokenPosition {
                segment: 1,
                position: 2,
            },
        ];
        let keys = [
            TokenPosition {
                segment: 0,
                position: 0,
            },
            TokenPosition {
                segment: 0,
                position: 1,
            },
            TokenPosition {
                segment: 1,
                position: 0,
            },
            TokenPosition {
                segment: 1,
                position: 1,
            },
        ];
        check_blocks(&plan(128), &queries, &keys);
    }

    #[test]
    fn mask_is_causal_and_windowed() {
        let positions = positions(3, 0);
        let causal = build_mask(&plan(8), &positions, &positions, MaskMode::Causal)
            .expect("causal")
            .values;
        assert_eq!(&causal[..3], &[0.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        assert!(causal[6..9].iter().all(|value| *value == 0.0));
        assert_ne!(
            causal[1], causal[3],
            "causality is asymmetric across a row pair"
        );
        let windowed = build_mask(
            &plan(8),
            &positions,
            &positions,
            MaskMode::Sliding { window: 2 },
        )
        .expect("windowed")
        .values;
        // Row 2 admits keys 1 and 2 (distance < 2) but not key 0.
        assert_eq!(&windowed[6..9], &[f32::NEG_INFINITY, 0.0, 0.0]);
    }

    #[test]
    fn mask_rows_rejects_out_of_range() {
        let queries = positions(2, 0);
        let keys = positions(2, 0);
        assert!(build_mask_rows(&plan(8), &queries, &keys, MaskMode::Causal, 1..3).is_err());
        assert!(build_mask_rows(&plan(8), &queries, &keys, MaskMode::Causal, 1..1).is_err());
    }

    #[test]
    fn large_mask_block_stays_bounded() {
        const CONTEXT: usize = 131_072;
        let plan = plan(CONTEXT);
        let queries = positions(CONTEXT, 0);
        let keys = positions(CONTEXT, 0);
        let rows = mask_block_rows(keys.len());
        let values =
            build_mask_rows(&plan, &queries, &keys, MaskMode::Causal, 0..rows).expect("block");
        assert_eq!(values.len(), rows * keys.len());
        let bytes = values.len() * size_of::<f32>();
        let context_squared = CONTEXT * CONTEXT * size_of::<f32>();
        assert!(bytes <= MASK_BLOCK_ELEMENTS * size_of::<f32>());
        assert!(
            bytes * 1000 < context_squared,
            "block {bytes} B must stay far below context^2 {context_squared} B"
        );
        let tail = build_mask_rows(
            &plan,
            &queries,
            &keys,
            MaskMode::Causal,
            CONTEXT - 3..CONTEXT,
        )
        .expect("tail block");
        assert_eq!(tail.len(), 3 * keys.len());
    }
}
