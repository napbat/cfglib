//! Integration tests: a code-quality tool consuming cfglib's CFG analyses
//! (loop depths, block splitting) over a toy three-address statement
//! language with named locals.
//!
//! Every analysis is judged by hand-labeled fixtures or by a brute-force
//! reference written in the test: definition-level dominance.

#[path = "../common/rng.rs"]
pub mod rng;

mod nesting;
mod splitting;
mod stmt;
