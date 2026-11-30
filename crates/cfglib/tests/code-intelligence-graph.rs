//! Integration tests: code intelligence graph.

use cfglib::{
    DenseId, Direction, DominatorTree, Graph, GraphView, Rooted, SccDecomposition, SccNumbering,
    breadth_first, topological_sort,
};

#[derive(Debug, Clone, PartialEq, Eq)]
enum FlowNode {
    Definition {
        symbol: String,
        path: String,
        start: u32,
    },
    CallResult {
        path: String,
        start: u32,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FlowKind {
    Assign,
    Call,
    Return,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FlowEdge {
    kind: FlowKind,
    path: String,
    line: u32,
}

#[test]
fn symtree_like_value_flow_uses_generic_storage_and_reverse_queries() {
    let mut graph = Graph::new();
    let seed = graph.add_node(FlowNode::Definition {
        symbol: "seed".into(),
        path: "src/main.rs".into(),
        start: 7,
    });
    let parameter = graph.add_node(FlowNode::Definition {
        symbol: "value".into(),
        path: "src/helper.rs".into(),
        start: 18,
    });
    let call_result = graph.add_node(FlowNode::CallResult {
        path: "src/main.rs".into(),
        start: 42,
    });
    let output = graph.add_node(FlowNode::Definition {
        symbol: "output".into(),
        path: "src/main.rs".into(),
        start: 55,
    });

    graph.add_edge(
        seed,
        parameter,
        FlowEdge {
            kind: FlowKind::Call,
            path: "src/main.rs".into(),
            line: 4,
        },
    );
    graph.add_edge(
        parameter,
        call_result,
        FlowEdge {
            kind: FlowKind::Return,
            path: "src/helper.rs".into(),
            line: 3,
        },
    );
    let assignment = graph.add_edge(
        call_result,
        output,
        FlowEdge {
            kind: FlowKind::Assign,
            path: "src/main.rs".into(),
            line: 4,
        },
    );

    assert_eq!(
        breadth_first(&graph, seed, Direction::Forward),
        vec![seed, parameter, call_result, output]
    );
    assert_eq!(
        breadth_first(&graph, output, Direction::Backward),
        vec![output, call_result, parameter, seed]
    );
    assert_eq!(graph.edge(assignment).payload().kind, FlowKind::Assign);
    assert_eq!(graph.edge(assignment).payload().path, "src/main.rs");
    assert_eq!(graph.edge(assignment).payload().line, 4);
    assert_eq!(topological_sort(&graph).unwrap().len(), 4);
}

struct ExistingEdge {
    source: u32,
    target: u32,
}

struct ExistingGraph {
    edges: Vec<ExistingEdge>,
    outgoing: Vec<Vec<u32>>,
    incoming: Vec<Vec<u32>>,
}

impl GraphView for ExistingGraph {
    type NodeId = u32;

    fn node_bound(&self) -> usize {
        self.outgoing.len()
    }

    fn node_ids(&self) -> impl Iterator<Item = Self::NodeId> + '_ {
        (0..self.outgoing.len()).map(DenseId::from_index)
    }

    fn successors(&self, node: Self::NodeId) -> impl Iterator<Item = Self::NodeId> + '_ {
        self.outgoing[DenseId::index(node)]
            .iter()
            .map(|edge| self.edges[DenseId::index(*edge)].target)
    }

    fn predecessors(&self, node: Self::NodeId) -> impl Iterator<Item = Self::NodeId> + '_ {
        self.incoming[DenseId::index(node)]
            .iter()
            .map(|edge| self.edges[DenseId::index(*edge)].source)
    }
}

#[test]
fn existing_consumer_graph_can_adopt_algorithms_without_storage_migration() {
    let graph = ExistingGraph {
        edges: vec![
            ExistingEdge {
                source: 0,
                target: 1,
            },
            ExistingEdge {
                source: 0,
                target: 2,
            },
            ExistingEdge {
                source: 1,
                target: 3,
            },
            ExistingEdge {
                source: 2,
                target: 3,
            },
        ],
        outgoing: vec![vec![0, 1], vec![2], vec![3], vec![]],
        incoming: vec![vec![], vec![0], vec![1], vec![2, 3]],
    };

    let root = 0_u32;
    let merge = 3_u32;
    let dominators = DominatorTree::compute(&Rooted::new(&graph, root));
    assert_eq!(dominators.idom(merge), Some(root));
    assert!(SccDecomposition::compute(&graph, SccNumbering::LeavesFirst).is_dag(&graph));
    assert_eq!(
        breadth_first(&graph, root, Direction::Forward),
        vec![root, 1, 2, merge]
    );
    assert_eq!(
        breadth_first(&graph, merge, Direction::Backward),
        vec![merge, 1, 2, root]
    );
}

#[test]
fn widened_algorithms_run_on_rooted_consumer_views() {
    use cfglib::{
        GraphMetrics, LoopForest, PostDominatorTree, Rooted, control_dependence_graph,
        detect_patterns, verify_view,
    };

    // A value-flow graph with a diamond and a cycle, in consumer storage.
    let mut graph = Graph::new();
    let seed = graph.add_node("seed");
    let left = graph.add_node("left");
    let right = graph.add_node("right");
    let merge = graph.add_node("merge");
    let feedback = graph.add_node("feedback");
    graph.add_edge(seed, left, ());
    graph.add_edge(seed, right, ());
    graph.add_edge(left, merge, ());
    graph.add_edge(right, merge, ());
    graph.add_edge(merge, feedback, ());
    graph.add_edge(feedback, merge, ());

    let rooted = Rooted::new(&graph, seed);
    assert!(verify_view(&rooted).is_ok());

    let metrics = GraphMetrics::compute(&rooted);
    assert_eq!(metrics.node_count, 5);
    assert_eq!(metrics.edge_count, 6);
    assert_eq!(metrics.reachable_node_count, 5);
    // One loop that contains no other is depth 1; depth 0 means no loops.
    assert_eq!(metrics.max_nesting_depth, 1);

    let dominators = DominatorTree::compute(&rooted);
    let loops = LoopForest::compute(&rooted, &dominators);
    assert_eq!(loops.loop_count(), 1);
    let lp = loops.loop_of_header(merge).expect("merge heads the loop");
    assert!(loops.contains(lp, feedback));

    let patterns = detect_patterns(&graph);
    assert!(patterns.iter().any(|p| matches!(
        p,
        cfglib::Pattern::Diamond { entry, merge: m, .. } if *entry == seed && *m == merge
    )));

    // The cycle has no exit, so the post-dominator tree cuts it at the latch.
    // Control dependence then covers the whole consumer view: the diamond's
    // branch controls both arms, and the latch controls the loop.
    let post_dominators = PostDominatorTree::compute(&rooted);
    assert_eq!(post_dominators.cut_roots(), [feedback]);
    let cdg = control_dependence_graph(&graph, &post_dominators);
    assert_eq!(cdg.node_count(), graph.node_count());
    let mut dependences: Vec<_> = cdg
        .edges()
        .map(|edge| (*cdg.node(edge.source()), *cdg.node(edge.target())))
        .collect();
    dependences.sort_unstable();
    let mut expected = [
        (seed, left),
        (seed, right),
        (feedback, merge),
        (feedback, feedback),
    ];
    expected.sort_unstable();
    assert_eq!(dependences, expected);
}
