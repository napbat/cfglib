//! The integration tests of the crate facade, in one test binary.
//!
//! Each module pins one public area the way a consumer calls it, and judges
//! the library against a reference written in the test (a brute-force
//! definition, an interpreter run before and after a transform, a round-trip
//! law). One binary links the crate one time instead of one time for each
//! area. A test that needs its own process (a counting global allocator, a
//! `#![no_std]` crate root) stays a separate target in `tests/`.

#[path = "../common/rng.rs"]
pub mod rng;

/// The package's golden-file comparison, shared with the unit tests.
#[path = "../../src/test_util/golden.rs"]
mod golden;

pub mod address_cfg;
pub mod cfg_analyses;
pub mod cfg_diff;
pub mod code_intelligence_graph;
pub mod coldness_classes;
pub mod control_tree;
pub mod dataflow_solvers;
pub mod dominator_queries;
pub mod dot_attribute_values;
pub mod edge_aware_flow;
pub mod effects;
pub mod exception_models;
pub mod exception_regions;
pub mod fanout_tables;
pub mod graph_algorithms;
pub mod graph_store;
pub mod graph_traversal;
pub mod keyed_graph;
pub mod loops_and_reducibility;
pub mod mlil_contract;
pub mod open_search;
pub mod per_worker_scratch;
pub mod region_preserving_transforms;
pub mod rtl_contract;
pub mod scc_numbering;
pub mod scope_documents;
pub mod serde_round_trip;
pub mod source_cfg;
pub mod text_dot;
pub mod text_parse_limits;
pub mod tombstones;
pub mod transform_pipeline;
pub mod verify_views;
