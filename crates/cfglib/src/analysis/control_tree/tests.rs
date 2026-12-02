//! The structure decisions of the control-tree structurer.
//!
//! These cases are the oracle ported from the structurer that built an
//! instruction-carrying tree: the same graphs, the same expected shapes. The
//! only changes are the tree vocabulary and the cases that document how exit-free
//! regions differ (`exit_free`).

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

use super::{
    BlockSpan, CatchHandler, ControlBody, ControlNode, ControlNodeId, ControlRun, ControlTree,
    LoopKind, StructuringReport,
};
use crate::block::BlockId;
use crate::builder::CfgBuilder;
use crate::cfg::Cfg;
use crate::display::DisplayInstr;
use crate::edge::{Edge, EdgeKind};
use crate::flow::{Flow, FlowEffect};
use crate::test_util::{MockInst, ff};

mod arms_beside_an_exit;
mod corpus_shapes;
mod dead_code;
mod dead_handlers;
mod dead_loops;
mod diverging_arms;
mod exhaustive;
mod exit_free;
mod invariants;
mod literature_shapes;
mod loop_body_merges;
mod lost_transfers;
mod many_blocks;
mod non_compact;
mod reducible;
mod regions;
mod rejoining_arms;
mod semantics;
mod small_stack;
mod spl;
mod stack_depth;
mod switches;
mod traversal;
mod treating_empty;
mod try_bodies;

/// `id` and every node below it, in preorder.
fn subtree(tree: &ControlTree, id: ControlNodeId) -> Vec<ControlNodeId> {
    let mut nodes = vec![id];
    for body in tree.child_bodies(id) {
        for &child in tree.body(body) {
            nodes.extend(subtree(tree, child));
        }
    }
    nodes
}

/// Every node below the statements of `body`, in preorder.
fn body_subtree(tree: &ControlTree, body: ControlBody) -> Vec<ControlNodeId> {
    tree.body(body)
        .iter()
        .flat_map(|&child| subtree(tree, child))
        .collect()
}

/// Whether any node of the tree matches `predicate`.
fn has_node_kind(tree: &ControlTree, predicate: impl Fn(&ControlNode) -> bool) -> bool {
    tree.preorder().any(|id| predicate(tree.node(id)))
}

fn leaf_block(node: &ControlNode) -> Option<BlockId> {
    match node {
        ControlNode::Block(span) | ControlNode::Return(span) => Some(span.block()),
        _ => None,
    }
}

/// Whether a `Block` or `Return` leaf names `block` anywhere in the tree.
fn contains_block(tree: &ControlTree, block: BlockId) -> bool {
    has_node_kind(tree, |node| leaf_block(node) == Some(block))
}

/// Whether a `Block` or `Return` leaf names `block` below `body`.
fn body_contains_block(tree: &ControlTree, body: ControlBody, block: BlockId) -> bool {
    body_subtree(tree, body)
        .into_iter()
        .any(|id| leaf_block(tree.node(id)) == Some(block))
}

/// The first try region of the tree, in preorder.
fn find_try_catch(
    tree: &ControlTree,
) -> Option<(ControlBody, ControlRun<CatchHandler>, ControlBody)> {
    tree.preorder().find_map(|id| match *tree.node(id) {
        ControlNode::TryCatch {
            try_body,
            handlers,
            finally_body,
        } => Some((try_body, handlers, finally_body)),
        _ => None,
    })
}

fn find_try_handlers(tree: &ControlTree) -> Option<Vec<CatchHandler>> {
    find_try_catch(tree).map(|(_, handlers, _)| tree.handlers(handlers).to_vec())
}

/// Every loop of the tree, in preorder.
fn find_loops(tree: &ControlTree) -> Vec<(BlockId, LoopKind, ControlBody)> {
    tree.preorder()
        .filter_map(|id| match *tree.node(id) {
            ControlNode::Loop { header, kind, body } => Some((header, kind, body)),
            _ => None,
        })
        .collect()
}

/// The pseudocode of `tree`, printing each instruction by its mnemonic.
fn pseudocode<I: DisplayInstr, E>(cfg: &Cfg<I, E>, tree: &ControlTree) -> alloc::string::String {
    tree.to_pseudocode(|sink, point| {
        cfg.block(point.block).instructions()[point.inst_idx].write_mnemonic(sink)
    })
    .expect("writing pseudocode to a String cannot fail")
}

#[test]
fn exit_on_true_while_loop_is_classified_pre_tested() {
    // entry → init → header{cond}; --true--> exit; --false--> body;
    // body --Jump--> header. The taken branch leaves the loop.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let init = cfg.new_block();
    let header = cfg.new_block();
    let body = cfg.new_block();
    let exit = cfg.new_block();
    cfg.block_mut(cfg.entry()).push(ff("entry"));
    cfg.block_mut(init).push(ff("init"));
    cfg.block_mut(header).push(ff("condition"));
    cfg.block_mut(body).push(ff("body_inst"));
    cfg.block_mut(exit)
        .push(MockInst(FlowEffect::Flow(Flow::Return), "after_loop"));
    cfg.add_edge(cfg.entry(), init, EdgeKind::Fallthrough);
    cfg.add_edge(init, header, EdgeKind::Fallthrough);
    cfg.add_edge(header, exit, EdgeKind::ConditionalTrue);
    cfg.add_edge(header, body, EdgeKind::ConditionalFalse);
    cfg.add_edge(body, header, EdgeKind::Jump);

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    let loops = find_loops(&tree);
    assert_eq!(loops.len(), 1, "{tree:?}");
    let (_, kind, loop_body) = loops[0];
    let LoopKind::While { exit_on_true, .. } = kind else {
        panic!("expected a pre-tested loop, got {kind:?}");
    };
    assert!(exit_on_true, "the true edge leaves the loop: {tree:?}");
    assert!(body_contains_block(&tree, loop_body, body));
    assert!(!body_contains_block(&tree, loop_body, exit), "{tree:?}");
    assert!(report.is_fully_structured(), "{report:?}");
}

#[test]
fn multi_block_condition_chain_is_classified_pre_tested() {
    // Per-instruction blocks, the shape bytecode frontends produce:
    // header[t = i] → [u = n] → cond{t < u}; --false--> exit; --true-->
    // body → latch --Jump--> header.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let header = cfg.new_block();
    let compare_right = cfg.new_block();
    let condition = cfg.new_block();
    let body = cfg.new_block();
    let latch = cfg.new_block();
    let exit = cfg.new_block();
    cfg.block_mut(cfg.entry()).push(ff("entry"));
    cfg.block_mut(header).push(ff("load_left"));
    cfg.block_mut(compare_right).push(ff("load_right"));
    cfg.block_mut(condition).push(ff("compare"));
    cfg.block_mut(body).push(ff("body_inst"));
    cfg.block_mut(latch).push(ff("increment"));
    cfg.block_mut(exit)
        .push(MockInst(FlowEffect::Flow(Flow::Return), "after_loop"));
    cfg.add_edge(cfg.entry(), header, EdgeKind::Fallthrough);
    cfg.add_edge(header, compare_right, EdgeKind::Fallthrough);
    cfg.add_edge(compare_right, condition, EdgeKind::Fallthrough);
    cfg.add_edge(condition, exit, EdgeKind::ConditionalTrue);
    cfg.add_edge(condition, body, EdgeKind::ConditionalFalse);
    cfg.add_edge(body, latch, EdgeKind::Fallthrough);
    cfg.add_edge(latch, header, EdgeKind::Jump);

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    let loops = find_loops(&tree);
    assert_eq!(loops.len(), 1, "{tree:?}");
    let (found_header, kind, loop_body) = loops[0];
    assert_eq!(found_header, header);
    let LoopKind::While {
        condition: chain,
        exit_on_true,
    } = kind
    else {
        panic!("expected a chained pre-tested loop, got {kind:?}");
    };
    assert!(exit_on_true, "{tree:?}");
    let chain = tree.spans(chain);
    let blocks: Vec<BlockId> = chain.iter().map(|span| span.block()).collect();
    assert_eq!(blocks, [header, compare_right, condition], "{tree:?}");
    let mut names = Vec::new();
    for span in chain {
        assert_eq!(span.len(), 1);
        names.extend(span.instructions(&cfg).iter().map(|inst| inst.1));
    }
    assert_eq!(names, ["load_left", "load_right", "compare"], "{tree:?}");
    assert!(body_contains_block(&tree, loop_body, body));
    assert!(body_contains_block(&tree, loop_body, latch));
    assert!(!body_contains_block(&tree, loop_body, exit), "{tree:?}");
    assert!(
        contains_block(&tree, exit),
        "the continuation follows the loop: {tree:?}"
    );
    assert!(report.is_fully_structured(), "{report:?}");
}

#[test]
fn compute_recovers_a_payload_bearing_loop_from_ordinary_jump_edges() {
    let mut cfg = Cfg::<MockInst, &'static str>::with_edge_payload();
    let header = cfg.new_block();
    let body = cfg.new_block();
    let exit = cfg.new_block();
    cfg.block_mut(header).push(ff("condition"));
    cfg.block_mut(body).push(ff("body"));
    cfg.block_mut(exit)
        .push(MockInst(FlowEffect::Flow(Flow::Return), "return"));
    cfg.add_edge(
        cfg.entry(),
        header,
        Edge::new(EdgeKind::Fallthrough).with_payload("entry"),
    );
    cfg.add_edge(
        header,
        body,
        Edge::new(EdgeKind::ConditionalTrue).with_payload("true"),
    );
    cfg.add_edge(
        header,
        exit,
        Edge::new(EdgeKind::ConditionalFalse).with_payload("false"),
    );
    cfg.add_edge(
        body,
        header,
        Edge::new(EdgeKind::Jump).with_payload("native goto"),
    );

    let tree = ControlTree::compute(&cfg);
    assert!(
        has_node_kind(&tree, |node| matches!(node, ControlNode::Loop { .. })),
        "dominance must recover a loop without rewriting its native jump edge: {tree:?}"
    );
    assert!(
        !has_node_kind(&tree, |node| matches!(
            node,
            ControlNode::Label { .. } | ControlNode::Goto { .. }
        )),
        "the natural loop should not degrade to labels and gotos: {tree:?}"
    );
}

/// One program that `CfgBuilder` builds from structured flow effects, and
/// what its pseudocode and tree must show.
struct LiftRow {
    id: &'static str,
    insts: Vec<MockInst>,
    /// Each entry is a set of alternatives; the pseudocode holds one of each.
    present: &'static [&'static [&'static str]],
    absent: &'static [&'static str],
    /// A node kind the tree must hold, if any.
    node: Option<fn(&ControlNode) -> bool>,
    /// Whether the report must be empty.
    clean_report: bool,
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "a table test keeps all its rows in one table"
)]
fn builder_programs_lift_to_their_structure() {
    const LOOP: &[&str] = &["loop {", "while {", "do {"];
    let ret = || MockInst(FlowEffect::Flow(Flow::Return), "ret");
    let rows = [
        LiftRow {
            id: "linear",
            insts: vec![ff("a"), ff("b"), ff("c"), ret()],
            present: &[&["a"], &["ret"]],
            absent: &["if", "loop"],
            node: None,
            clean_report: false,
        },
        LiftRow {
            id: "if_no_else",
            insts: vec![
                ff("a"),
                MockInst(FlowEffect::ConditionalOpen, "if"),
                ff("b"),
                MockInst(FlowEffect::ConditionalClose, "endif"),
                ff("c"),
                ret(),
            ],
            present: &[&["if ("], &["b"], &["c"]],
            absent: &[],
            node: None,
            clean_report: false,
        },
        LiftRow {
            id: "if_then",
            insts: vec![
                ff("a"),
                MockInst(FlowEffect::ConditionalOpen, "if"),
                ff("b"),
                MockInst(FlowEffect::ConditionalClose, "endif"),
                ret(),
            ],
            present: &[],
            absent: &[],
            node: Some(|n| matches!(n, ControlNode::IfThenElse { .. })),
            clean_report: true,
        },
        LiftRow {
            id: "if_else",
            insts: vec![
                ff("a"),
                MockInst(FlowEffect::ConditionalOpen, "if"),
                ff("then_inst"),
                MockInst(FlowEffect::ConditionalAlternate, "else"),
                ff("else_inst"),
                MockInst(FlowEffect::ConditionalClose, "endif"),
                ff("merge"),
                ret(),
            ],
            present: &[&["if ("], &["then_inst"], &["else_inst", "} else {"]],
            absent: &[],
            node: None,
            clean_report: false,
        },
        LiftRow {
            id: "simple_loop",
            insts: vec![
                MockInst(FlowEffect::LoopOpen, "loop"),
                ff("body"),
                MockInst(FlowEffect::LoopClose, "endloop"),
                ret(),
            ],
            present: &[&["body"], LOOP],
            absent: &[],
            node: Some(|n| matches!(n, ControlNode::Loop { .. })),
            clean_report: false,
        },
        LiftRow {
            id: "loop_with_break",
            insts: vec![
                MockInst(FlowEffect::LoopOpen, "loop"),
                ff("a"),
                MockInst(FlowEffect::ConditionalBreak, "breakc"),
                ff("b"),
                MockInst(FlowEffect::LoopClose, "endloop"),
                ret(),
            ],
            present: &[&["a"], &["ret"]],
            absent: &[],
            node: None,
            clean_report: false,
        },
        LiftRow {
            id: "switch",
            insts: vec![
                MockInst(FlowEffect::SwitchOpen, "switch"),
                ff("dispatch"),
                MockInst(FlowEffect::SwitchCase, "case0"),
                ff("arm0"),
                MockInst(FlowEffect::SwitchCase, "case1"),
                ff("arm1"),
                MockInst(FlowEffect::SwitchClose, "endswitch"),
                ff("after"),
                ret(),
            ],
            present: &[&["switch ("], &["case {"], &["arm0"], &["arm1"], &["after"]],
            absent: &[],
            node: Some(|n| matches!(n, ControlNode::Switch { .. })),
            clean_report: false,
        },
        LiftRow {
            id: "if_in_loop",
            insts: vec![
                MockInst(FlowEffect::LoopOpen, "loop"),
                MockInst(FlowEffect::ConditionalOpen, "if"),
                ff("then"),
                MockInst(FlowEffect::ConditionalAlternate, "else"),
                ff("else_body"),
                MockInst(FlowEffect::ConditionalClose, "endif"),
                MockInst(FlowEffect::LoopClose, "endloop"),
                ret(),
            ],
            present: &[&["if ("], &["then"]],
            absent: &[],
            node: None,
            clean_report: false,
        },
        LiftRow {
            id: "loop_in_if",
            insts: vec![
                MockInst(FlowEffect::ConditionalOpen, "if"),
                MockInst(FlowEffect::LoopOpen, "loop"),
                ff("body"),
                MockInst(FlowEffect::ConditionalBreak, "breakc"),
                MockInst(FlowEffect::LoopClose, "endloop"),
                MockInst(FlowEffect::ConditionalClose, "endif"),
                ret(),
            ],
            present: &[&["if (", "loop {", "while {", "do {"]],
            absent: &[],
            node: None,
            clean_report: false,
        },
    ];
    for row in rows {
        let id = row.id;
        let cfg = CfgBuilder::build(row.insts).unwrap();
        let tree = ControlTree::compute(&cfg);
        let p = pseudocode(&cfg, &tree);
        for any in row.present {
            assert!(
                any.iter().any(|text| p.contains(text)),
                "row {id}: one of {any:?} expected: {p}"
            );
        }
        for text in row.absent {
            assert!(!p.contains(text), "row {id}: no {text} expected: {p}");
        }
        if let Some(node) = row.node {
            assert!(has_node_kind(&tree, node), "row {id}: {tree:?}");
        }
        if row.clean_report {
            assert_eq!(*tree.report(), StructuringReport::default(), "row {id}");
        }
    }
}

#[test]
fn lift_jump_edge_into_an_owned_target_continues_inline() {
    let mut cfg: Cfg<MockInst> = Cfg::new();
    // entry(0) --Jump--> target(1): the jump is the target's only entry
    // and no region claims it, so the walk continues there directly.
    let target = cfg.new_block();
    cfg.block_mut(cfg.entry())
        .instructions_mut()
        .push(ff("src"));
    cfg.block_mut(target).instructions_mut().push(ff("dst"));

    cfg.add_edge(cfg.entry(), target, EdgeKind::Jump);

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    assert!(
        !has_node_kind(&tree, |n| matches!(n, ControlNode::Goto { .. })),
        "should continue inline: {tree:?}"
    );
    assert!(report.is_fully_structured(), "{report:?}");
}

#[test]
fn lift_jump_into_a_claimed_target_enters_its_try() {
    let mut cfg: Cfg<MockInst> = Cfg::new();
    // entry(0) --Jump--> target(1), and an exception region protects the
    // target. A jump is flow like a fallthrough: it enters the region at its
    // anchor, so the region is a try in place, not a goto to swept code.
    let target = cfg.new_block();
    let pad = cfg.new_block();
    cfg.block_mut(cfg.entry())
        .instructions_mut()
        .push(ff("src"));
    cfg.block_mut(target).instructions_mut().push(ff("dst"));
    cfg.block_mut(pad).instructions_mut().push(ff("pad"));

    cfg.add_edge(cfg.entry(), target, EdgeKind::Jump);
    cfg.add_region(crate::Region {
        protected_blocks: [target].into_iter().collect(),
        handlers: vec![crate::Handler {
            entry: pad,
            body: crate::HandlerBody::known([pad]),
            kind: crate::HandlerKind::CatchAll,
        }],
        parent: None,
    })
    .unwrap();

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    assert!(
        has_node_kind(&tree, |n| matches!(n, ControlNode::TryCatch { .. })),
        "should contain the try: {tree:?}"
    );
    let pseudo = pseudocode(&cfg, &tree);
    assert!(!pseudo.contains("goto"), "{pseudo}");
    assert!(report.is_fully_structured(), "{report:?}");
}

#[test]
fn lift_jump_to_the_merge_converges_silently() {
    // The jump lands exactly on the conditional's merge: it is the arm
    // ending, not goto residue.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let normal = cfg.new_block(); // 1
    let target = cfg.new_block(); // 2
    let end = cfg.new_block(); // 3
    let jumper = cfg.new_block(); // 4
    cfg.block_mut(cfg.entry())
        .instructions_mut()
        .push(ff("entry"));
    cfg.block_mut(normal).instructions_mut().push(ff("normal"));
    cfg.block_mut(target).instructions_mut().push(ff("dst"));
    cfg.block_mut(end).instructions_mut().push(ff("end"));
    cfg.block_mut(jumper).instructions_mut().push(ff("jumper"));

    cfg.add_edge(cfg.entry(), normal, EdgeKind::ConditionalTrue);
    cfg.add_edge(cfg.entry(), jumper, EdgeKind::ConditionalFalse);
    cfg.add_edge(normal, target, EdgeKind::Fallthrough);
    cfg.add_edge(jumper, target, EdgeKind::Jump);
    cfg.add_edge(target, end, EdgeKind::Fallthrough);

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    assert!(
        report.is_fully_structured(),
        "the join jump is structural: {report:?}"
    );
    assert!(
        !has_node_kind(&tree, |n| matches!(n, ControlNode::Label { .. })),
        "no label is needed: {tree:?}"
    );
}

#[test]
fn lift_jump_into_a_sibling_arm_breaks_out_of_a_labeled_block() {
    // The jump crosses into a sibling arm's interior, short of the merge
    // that both tails reach. The target is a merge node of the entry, so it
    // follows a labeled block that the jump and the sibling arm break out
    // of, and no goto is left. (When both tails return instead, the arms
    // rejoin at the jump target beside the arm that returns:
    // `arms_beside_an_exit`.)
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let jumper = cfg.new_block(); // 1
    let normal = cfg.new_block(); // 2
    let target = cfg.new_block(); // 3
    let other = cfg.new_block(); // 4
    let end = cfg.new_block(); // 5
    cfg.block_mut(cfg.entry())
        .instructions_mut()
        .push(ff("entry"));
    cfg.block_mut(jumper).instructions_mut().push(ff("jumper"));
    cfg.block_mut(normal).instructions_mut().push(ff("normal"));
    cfg.block_mut(target).instructions_mut().push(ff("dst"));
    cfg.block_mut(other).instructions_mut().push(ff("other"));
    cfg.block_mut(end).instructions_mut().push(ff("end"));

    cfg.add_edge(cfg.entry(), jumper, EdgeKind::ConditionalTrue);
    cfg.add_edge(cfg.entry(), normal, EdgeKind::ConditionalFalse);
    cfg.add_edge(jumper, target, EdgeKind::Jump);
    cfg.add_edge(normal, target, EdgeKind::ConditionalTrue);
    cfg.add_edge(normal, other, EdgeKind::ConditionalFalse);
    cfg.add_edge(target, end, EdgeKind::Fallthrough);
    cfg.add_edge(other, end, EdgeKind::Fallthrough);

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    assert!(report.is_fully_structured(), "{report:?}");
    assert!(
        has_node_kind(&tree, |n| matches!(
            n,
            ControlNode::Labeled { exit, .. } if *exit == target
        )),
        "should contain the labeled block: {tree:?}"
    );
    assert_eq!(
        pseudocode(&cfg, &tree),
        "\
.bb5: {
    .bb3: {
        if (entry) {
            jumper
            break .bb3;
        } else {
            if (normal) {
                break .bb3;
            } else {
                other
            }
        }
        break .bb5;
    }
    dst
}
end
"
    );
}

#[test]
fn tree_does_not_borrow_or_clone_the_instruction_type() {
    #[derive(Debug)]
    struct NotClone(u32);

    let mut cfg = Cfg::<NotClone>::new();
    cfg.block_mut(cfg.entry()).push(NotClone(7));
    let entry = cfg.entry();

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    let ControlNode::Return(span) = *tree.node(tree.root()) else {
        panic!("a terminal entry block lifts as a return");
    };
    assert_eq!(span, BlockSpan::new(entry, 0, 1));
    let source = &cfg.block(entry).instructions()[0];
    let read = &span.instructions(&cfg)[0];
    assert!(core::ptr::eq(read, source));
    assert_eq!(read.0, 7);
    assert_eq!(*report, StructuringReport::default());
    // The tree is independent of the graph it was computed from.
    drop(cfg);
    assert_eq!(tree.node_count(), 1);
}
