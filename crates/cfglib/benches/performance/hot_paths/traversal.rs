use cfglib::{
    BlockId, Cfg, Direction, EdgeId, Graph, NodeId, breadth_first, breadth_first_edges,
    depth_first_preorder,
};

use super::NODE_COUNT;
use crate::analysis_oracles::{
    assert_edge_traversal, reference_cfg_breadth_first, reference_cfg_preorder,
};
use crate::harness::{BenchmarkSuite, benchmark_case};
use crate::structural_oracles::assert_dense_permutation;

fn register_cfg_walks(suite: &mut BenchmarkSuite<'_>, cfg: &Cfg<u32>) {
    benchmark_case!(
        suite,
        "cfg_depth_first_preorder",
        || depth_first_preorder(cfg, cfg.entry(), Direction::Forward),
        |result: &Vec<BlockId>| {
            assert_dense_permutation(result, NODE_COUNT);
            assert_eq!(*result, reference_cfg_preorder(cfg));
        }
    );
    benchmark_case!(
        suite,
        "cfg_breadth_first",
        || breadth_first(cfg, cfg.entry(), Direction::Forward),
        |result: &Vec<BlockId>| {
            assert_dense_permutation(result, NODE_COUNT);
            assert_eq!(*result, reference_cfg_breadth_first(cfg));
        }
    );
}

fn register_graph_walks(suite: &mut BenchmarkSuite<'_>, graph: &Graph<(), ()>) {
    benchmark_case!(
        suite,
        "directed_breadth_first_edges",
        || breadth_first_edges(graph, NodeId::from_raw(0), Direction::Forward),
        |result: &Vec<EdgeId>| assert_edge_traversal(result, graph)
    );
}

pub(super) fn register(suite: &mut BenchmarkSuite<'_>, cfg: &Cfg<u32>, graph: &Graph<(), ()>) {
    register_cfg_walks(suite, cfg);
    register_graph_walks(suite, graph);
}
