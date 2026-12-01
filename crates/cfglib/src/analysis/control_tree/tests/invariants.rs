//! The invariants every control tree keeps, whatever the graph.

extern crate alloc;
use alloc::collections::BTreeSet;
use alloc::vec::Vec;

use crate::block::BlockId;
use crate::cfg::Cfg;
use crate::edge::EdgeId;
use crate::{
    ControlDescent, ControlNode, ControlNodeId, ControlTree, ControlVisitor, LoopKind,
    StructuringReport,
};

/// The blocks whose instructions a tree must hold: the blocks the entry
/// reaches, and the blocks the handlers own — handler entries, filter
/// funclets, and the blocks of known handler extents. Sorted.
///
/// A protected block the entry cannot reach is dead code and is not owned.
pub(super) fn owned_blocks<I, E>(cfg: &Cfg<I, E>) -> Vec<BlockId> {
    let mut owned = reach(cfg, Vec::new());
    owned.extend(handler_owned(cfg));
    owned.sort_unstable();
    owned.dedup();
    owned
}

/// The blocks a tree may hold beyond the owned ones: everything the owned
/// blocks reach over edges of every kind, which a walk can inline;
/// everything the goto targets of `report` reach, which the sweep emits so
/// that the label resolves; and the code a region continues at, since the
/// walk resumes there even when only a dead protected block leads to it.
/// Sorted.
fn allowed_blocks<I, E>(cfg: &Cfg<I, E>, report: &StructuringReport) -> Vec<BlockId> {
    let mut roots = handler_owned(cfg);
    roots.extend(report.gotos.iter().map(|goto| goto.target));
    for (_, region) in cfg.regions() {
        let inside: BTreeSet<BlockId> = region
            .protected_blocks
            .iter()
            .copied()
            .chain(
                region
                    .handlers
                    .iter()
                    .flat_map(|handler| handler.body.blocks().into_iter().flatten().copied()),
            )
            .chain(region.handlers.iter().map(|handler| handler.entry))
            .collect();
        for &block in &inside {
            roots.extend(
                cfg.outgoing(block)
                    .map(|edge| cfg.edge(edge))
                    .filter(|edge| !edge.kind().is_exceptional())
                    .map(|edge| edge.target())
                    .filter(|target| !inside.contains(target)),
            );
        }
    }
    reach(cfg, roots)
}

/// What the entry and `roots` reach over edges of every kind. Sorted.
pub(super) fn reach<I, E>(cfg: &Cfg<I, E>, mut stack: Vec<BlockId>) -> Vec<BlockId> {
    stack.push(cfg.entry());
    let mut reached = alloc::vec![false; cfg.block_bound()];
    while let Some(block) = stack.pop() {
        if !core::mem::replace(&mut reached[block.index()], true) {
            stack.extend(cfg.successors(block));
        }
    }
    cfg.block_ids()
        .filter(|block| reached[block.index()])
        .collect()
}

/// The handler entries, filter funclets, and known extent blocks.
fn handler_owned<I, E>(cfg: &Cfg<I, E>) -> Vec<BlockId> {
    cfg.handlers()
        .flat_map(|(_, handler)| handler.blocks())
        .collect()
}

/// The block sets a handler owns: its entry with its known extent, and its
/// filter funclet by itself.
pub(super) fn handler_sets<I, E>(cfg: &Cfg<I, E>) -> Vec<BTreeSet<BlockId>> {
    let mut sets = Vec::new();
    for (_, handler) in cfg.handlers() {
        let mut owned: BTreeSet<BlockId> = [handler.entry].into_iter().collect();
        owned.extend(handler.body.blocks().into_iter().flatten().copied());
        sets.push(owned);
        if let crate::HandlerKind::Filter { filter_block } = handler.kind {
            sets.push([filter_block].into_iter().collect());
        }
    }
    sets
}

/// Remove every ordinary edge that enters a handler's blocks from outside
/// them, so a pad is reached only by an exception edge or by its own extent.
///
/// A pad that ordinary flow also reaches is not a well-formed handler: the
/// same block would be both a loop's latch and a handler's entry.
pub(super) fn isolate_handlers<I, E>(cfg: &mut Cfg<I, E>) {
    for owned in handler_sets(cfg) {
        let offending: Vec<EdgeId> = owned
            .iter()
            .flat_map(|&block| cfg.incoming(block))
            .filter(|&edge| {
                let edge = cfg.edge(edge);
                !edge.kind().is_exceptional() && !owned.contains(&edge.source())
            })
            .collect();
        for edge in offending {
            cfg.remove_edge(edge);
        }
    }
}

/// A compact description of a graph for a failure message: its edges and
/// regions.
pub(super) fn describe<I, E>(cfg: &Cfg<I, E>) -> alloc::string::String {
    use core::fmt::Write as _;
    let mut text = alloc::string::String::new();
    for block in cfg.block_ids() {
        for edge in cfg.outgoing(block) {
            let edge = cfg.edge(edge);
            let _ = write!(
                text,
                "{}->{} {:?}; ",
                block.index(),
                edge.target().index(),
                edge.kind()
            );
        }
    }
    for (_, region) in cfg.regions() {
        let _ = write!(text, "region guarding {:?}: ", region.protected_blocks);
        for handler in &region.handlers {
            let _ = write!(
                text,
                "{:?} {:?} {:?}; ",
                handler.kind,
                handler.entry.index(),
                handler.body
            );
        }
    }
    text
}

/// The tree as pseudocode with each instruction named by its block, for a
/// failure message.
pub(super) fn render(tree: &ControlTree) -> alloc::string::String {
    tree.to_pseudocode(|sink, point| write!(sink, "b{}.{}", point.block.index(), point.inst_idx))
        .unwrap_or_default()
}

/// Records the nodes a walk enters, and checks that every `leave` closes the
/// innermost open node.
#[derive(Default)]
struct Balance {
    open: Vec<ControlNodeId>,
    entered: Vec<ControlNodeId>,
}

impl ControlVisitor for Balance {
    fn enter(&mut self, _: &ControlTree, node: ControlNodeId) -> ControlDescent {
        self.open.push(node);
        self.entered.push(node);
        ControlDescent::Into
    }

    fn leave(&mut self, _: &ControlTree, node: ControlNodeId) {
        assert_eq!(
            self.open.pop(),
            Some(node),
            "leave closes the innermost node"
        );
    }
}

/// The arena holds a tree: every node is reachable from the root exactly
/// once, each child has a lower handle than its parent, the root has the
/// highest, and a walk enters and leaves every node in step with the
/// preorder.
fn assert_arena_is_a_tree(tree: &ControlTree, context: &str) {
    let preorder: Vec<ControlNodeId> = tree.preorder().collect();
    let mut reached: Vec<usize> = preorder.iter().map(|id| id.index()).collect();
    reached.sort_unstable();
    assert_eq!(
        reached,
        (0..tree.node_count()).collect::<Vec<_>>(),
        "a node is unreachable or reached twice in {context}\n{}",
        render(tree)
    );
    assert_eq!(
        tree.root().index() + 1,
        tree.node_count(),
        "the root holds the highest handle in {context}"
    );
    for id in tree.node_ids() {
        for body in tree.child_bodies(id) {
            for &child in tree.body(body) {
                assert!(
                    child.index() < id.index(),
                    "child {child} of {id} is allocated after its parent in {context}\n{}",
                    render(tree)
                );
            }
        }
    }
    let mut balance = Balance::default();
    tree.walk(&mut balance);
    assert!(
        balance.open.is_empty(),
        "a walk left a node open in {context}"
    );
    assert_eq!(balance.entered, preorder, "walk order in {context}");
}

/// The pseudocode names every instruction, in the order the walk visits them:
/// a branch or dispatch prints the instructions that compute its condition
/// ahead of it and its own test in the header.
fn assert_display_follows_walk<I, E>(cfg: &Cfg<I, E>, tree: &ControlTree, context: &str) {
    let mut walked = Vec::new();
    tree.for_each_instruction(cfg, |point, _| walked.push((point.block, point.inst_idx)));
    let mut printed = Vec::new();
    tree.to_pseudocode(|sink, point| {
        printed.push((point.block, point.inst_idx));
        sink.write_str("i")
    })
    .expect("printing to a string cannot fail");
    assert_eq!(
        printed,
        walked,
        "the pseudocode and the walk disagree in {context}\n{}",
        render(tree)
    );
}

/// What a node opens for the transfers inside it.
#[derive(Clone, Copy)]
enum Scope {
    /// A loop with this header.
    Loop(BlockId),
    /// A labeled block that ends at this block.
    Labeled(BlockId),
    /// Neither.
    Other,
}

/// Checks that every `break` and `continue` leaves something that encloses
/// it: a `continue` a loop, a `break` a loop or a labeled block, the
/// innermost one when it names none.
struct Scopes<'a> {
    open: Vec<Scope>,
    context: &'a str,
}

impl ControlVisitor for Scopes<'_> {
    fn enter(&mut self, tree: &ControlTree, node: ControlNodeId) -> ControlDescent {
        let leaves = |label: Option<BlockId>, labeled: bool| {
            self.open.iter().any(|scope| match (*scope, label) {
                (Scope::Loop(_), None) => true,
                (Scope::Loop(header), Some(name)) => header == name,
                (Scope::Labeled(exit), Some(name)) => labeled && exit == name,
                _ => false,
            })
        };
        let scope = match *tree.node(node) {
            ControlNode::Break { label } => {
                assert!(
                    leaves(label, true),
                    "break {label:?} outside what it leaves in {}\n{}",
                    self.context,
                    render(tree)
                );
                Scope::Other
            }
            ControlNode::Continue { label } => {
                assert!(
                    leaves(label, false),
                    "continue {label:?} outside its loop in {}\n{}",
                    self.context,
                    render(tree)
                );
                Scope::Other
            }
            ControlNode::Loop { header, .. } => Scope::Loop(header),
            ControlNode::Labeled { exit, .. } => Scope::Labeled(exit),
            _ => Scope::Other,
        };
        self.open.push(scope);
        ControlDescent::Into
    }

    fn leave(&mut self, _: &ControlTree, _: ControlNodeId) {
        self.open.pop();
    }
}

/// Every transfer leaves something that encloses it (see [`Scopes`]), and
/// every labeled block holds a statement.
fn assert_transfers_leave_what_encloses_them(tree: &ControlTree, context: &str) {
    tree.walk(&mut Scopes {
        open: Vec::new(),
        context,
    });
    for id in tree.preorder() {
        if let ControlNode::Labeled { exit, body } = *tree.node(id) {
            assert!(
                !body.is_empty(),
                "empty labeled block of {exit} in {context}\n{}",
                render(tree)
            );
        }
    }
}

/// Check the invariants of one graph's tree and report.
///
/// - The arena is a tree (see [`assert_arena_is_a_tree`]).
/// - No instruction appears twice, and the instructions of every owned block
///   appear.
/// - No instruction appears that neither an owned block nor a goto reaches:
///   dead code stays dead.
/// - The gotos in the tree are exactly the reported ones.
/// - Every goto target has one label or is reported as a dangling label, never
///   both, and no block is labeled twice.
/// - Every swept block carries its label.
/// - Every `break` and `continue` leaves a loop or labeled block around it,
///   and no labeled block is empty.
/// - The tree executes the instructions in the order the graph does.
pub(super) fn check<I, E>(
    cfg: &Cfg<I, E>,
    tree: &ControlTree,
    report: &StructuringReport,
    context: &str,
) {
    assert_arena_is_a_tree(tree, context);
    assert_display_follows_walk(cfg, tree, context);
    assert_instructions_appear_once_and_only_when_allowed(cfg, tree, report, context);
    let reported = assert_gotos_match_report(tree, report, context);
    let labels = assert_labels_resolve_gotos(tree, report, &reported, context);
    assert_dangling_labels_are_justified(cfg, tree, report, &reported, context);
    for block in &report.swept_blocks {
        assert!(labels.contains(block), "swept {block} in {context}");
    }
    assert_transfers_leave_what_encloses_them(tree, context);
    assert_unstructured_regions_have_no_handler_arm(tree, report, context);
    super::semantics::assert_runs_alike(cfg, tree, report, context);
    super::semantics::assert_raisers_are_covered(cfg, tree, context);
    super::semantics::assert_try_bodies_keep_to_their_region(cfg, tree, context);
    assert_fully_structured_tree_holds_no_goto(tree, report, context);
}

/// No instruction appears twice, the instructions of every owned block
/// appear, and no instruction appears that neither an owned block nor a goto
/// reaches: dead code stays dead.
fn assert_instructions_appear_once_and_only_when_allowed<I, E>(
    cfg: &Cfg<I, E>,
    tree: &ControlTree,
    report: &StructuringReport,
    context: &str,
) {
    let instructions = |blocks: Vec<BlockId>| -> Vec<(BlockId, usize)> {
        blocks
            .into_iter()
            .flat_map(|block| {
                (0..cfg.block(block).instructions().len()).map(move |index| (block, index))
            })
            .collect()
    };
    let mut seen = Vec::new();
    tree.for_each_instruction(cfg, |point, _| seen.push((point.block, point.inst_idx)));
    seen.sort_unstable();
    let mut once = seen.clone();
    once.dedup();
    assert_eq!(
        once,
        seen,
        "an instruction twice in {context}\n{}\n{report:?}",
        render(tree)
    );
    for instruction in instructions(owned_blocks(cfg)) {
        assert!(
            once.contains(&instruction),
            "instruction {instruction:?} lost in {context}\n{}\n{report:?}",
            render(tree)
        );
    }
    let allowed = instructions(allowed_blocks(cfg, report));
    for instruction in &once {
        assert!(
            allowed.contains(instruction),
            "dead instruction {instruction:?} emitted in {context}\n{}\n{report:?}",
            render(tree)
        );
    }
}

/// The gotos in the tree are exactly the reported ones. Returns the sorted
/// goto targets.
fn assert_gotos_match_report(
    tree: &ControlTree,
    report: &StructuringReport,
    context: &str,
) -> Vec<BlockId> {
    let mut gotos: Vec<BlockId> = tree
        .preorder()
        .filter_map(|id| match *tree.node(id) {
            ControlNode::Goto { target } => Some(target),
            _ => None,
        })
        .collect();
    gotos.sort_unstable();
    let mut reported: Vec<BlockId> = report.gotos.iter().map(|goto| goto.target).collect();
    reported.sort_unstable();
    assert_eq!(gotos, reported, "gotos of {context}");
    reported
}

/// Every goto target (`reported`) has one label or is reported as a dangling
/// label, never both, and no block is labeled twice. Returns the sorted labels.
fn assert_labels_resolve_gotos(
    tree: &ControlTree,
    report: &StructuringReport,
    reported: &[BlockId],
    context: &str,
) -> Vec<BlockId> {
    let mut labels: Vec<BlockId> = tree
        .preorder()
        .filter_map(|id| match *tree.node(id) {
            ControlNode::Label { block, .. } => Some(block),
            _ => None,
        })
        .collect();
    labels.sort_unstable();
    let count = labels.len();
    labels.dedup();
    assert_eq!(
        labels.len(),
        count,
        "a block labeled twice in {context}\n{}\n{report:?}",
        render(tree)
    );
    for target in reported {
        assert!(
            labels.contains(target) != report.unresolved_labels.contains(target),
            "label of goto {target} in {context}"
        );
    }
    labels
}

/// Every dangling label belongs to a goto (`reported`), and the block it
/// names holds no instructions or is held only as a loop's test.
fn assert_dangling_labels_are_justified<I, E>(
    cfg: &Cfg<I, E>,
    tree: &ControlTree,
    report: &StructuringReport,
    reported: &[BlockId],
    context: &str,
) {
    // A goto to a block with instructions finds its label unless the tree
    // holds that block only as a loop's test. No node stands for an empty
    // block or for a test, so the report lists such a target and the consumer
    // falls back.
    let mut tests: Vec<BlockId> = Vec::new();
    for id in tree.preorder() {
        if let ControlNode::Loop { kind, .. } = *tree.node(id) {
            match kind {
                LoopKind::Endless => {}
                LoopKind::While { condition, .. } => {
                    tests.extend(tree.spans(condition).iter().map(|span| span.block()));
                }
                LoopKind::DoWhile { latch, .. } => tests.push(latch.block()),
            }
        }
    }
    for block in &report.unresolved_labels {
        assert!(
            reported.contains(block),
            "dangling label {block} without a goto in {context}"
        );
        assert!(
            cfg.block(*block).instructions().is_empty() || tests.contains(block),
            "goto to block {block} with instructions dangles in {context}\n{}\n{report:?}",
            render(tree)
        );
    }
}

/// A region the report calls unstructured has no handler arm in the tree.
fn assert_unstructured_regions_have_no_handler_arm(
    tree: &ControlTree,
    report: &StructuringReport,
    context: &str,
) {
    for id in tree.preorder() {
        if let ControlNode::TryCatch { handlers, .. } = *tree.node(id) {
            for handler in tree.handlers(handlers) {
                assert!(
                    !report
                        .unstructured_regions
                        .contains(&handler.handler.region()),
                    "region {} is structured and reported unstructured in {context}\n{}",
                    handler.handler.region(),
                    render(tree)
                );
            }
        }
    }
}

/// A fully structured tree holds no goto.
fn assert_fully_structured_tree_holds_no_goto(
    tree: &ControlTree,
    report: &StructuringReport,
    context: &str,
) {
    assert!(
        !report.is_fully_structured()
            || tree
                .preorder()
                .all(|id| !matches!(tree.node(id), ControlNode::Goto { .. })),
        "a fully structured tree holds a goto in {context}\n{}",
        render(tree)
    );
}
