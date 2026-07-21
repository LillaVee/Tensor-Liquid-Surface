//! Atomizer Rust lab library (A1). Exact-rewrite port of livewire_atomizer.

pub mod atomize;
pub mod atomize_markup;
pub mod atomize_python;
pub mod atomize_token_stream;
pub mod bind;
pub mod coverage;
pub mod fingerprint;
pub mod move_lower;
pub mod new_nodes;
pub mod option_c_emit;
pub mod paths;
pub mod pour;
pub mod score;

pub use atomize::{atomize, supported_languages};
pub use bind::resolve_bind;
pub use coverage::CoverageCtx;
pub use paths::{AtomizerPaths, PathsError};
pub use pour::pour_atomize_result;
