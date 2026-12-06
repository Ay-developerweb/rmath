pub mod array;
pub mod array_bool;

pub use array::{Array, ArrayStorage, INLINE_MAX, INLINE_MAX_F32, PAR_THRESHOLD};
pub use array_bool::{ArrayBool, ArrayBoolIter};
