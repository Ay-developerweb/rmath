//! Predicates and filtering subsystem: mask producers (`isnan`, `gt_mask`, …)
//! and mask consumers (`filter_by_mask`, `filter_where`, `where_`, …).

mod filter;
mod predicates;

pub use filter::{fast_filter_bool_mask, fast_filter_f64_mask};
pub use predicates::*;
