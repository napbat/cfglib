//! What the report says when flow cannot be structured: irreducible cycles,
//! loops entered from the side, and transfers that leave a structural bound.

use cfglib::{ControlNode, DominatorTree, EdgeKind, GotoReason, LoopForest, is_reducible};

use crate::control_tree::builders::{Flow, irreducible_pair, pseudocode};
use crate::control_tree::oracles::{structure_and_check, structure_and_check_dangling};
use crate::control_tree::tree_shape::{
    assert_children_precede_parents, goto_targets_in_tree, label_blocks_in_tree, nodes_where,
};
use crate::golden::assert_golden;

fn reasons(report: &cfglib::StructuringReport) -> Vec<GotoReason> {
    report.gotos.iter().map(|goto| goto.reason).collect()
}

#[test]
fn irreducible_cycle_has_no_loop_and_every_goto_revisits_a_block() {
    let (flow, a, b) = irreducible_pair();
    let dominators = DominatorTree::compute(&flow.cfg);
    assert!(
        !is_reducible(&flow.cfg, &dominators),
        "the fixture is irreducible"
    );
    assert!(
        LoopForest::compute(&flow.cfg, &dominators).is_empty(),
        "neither block dominates the other, so there is no natural loop"
    );

    let tree = structure_and_check(&flow.cfg);
    let report = tree.report();

    assert!(!report.is_fully_structured());
    assert!(
        nodes_where(&tree, |node| matches!(node, ControlNode::Loop { .. })).is_empty(),
        "{tree:?}"
    );
    // `b` is a merge node of the entry, entered from `start` and `A`, so it
    // follows the branch in a labeled block; the edge back from `b` into
    // `A` is the one transfer with no structured form.
    assert_eq!(reasons(report), [GotoReason::RevisitedTarget]);
    assert_eq!(goto_targets_in_tree(&tree), [a]);
    assert_eq!(label_blocks_in_tree(&tree), [a]);
    assert!(
        !nodes_where(
            &tree,
            |node| matches!(node, ControlNode::Labeled { exit, .. } if *exit == b)
        )
        .is_empty(),
        "{tree:?}"
    );
    assert_eq!(report.unresolved_labels, []);
    assert_golden(
        "control-tree/irreducible-cycle.pseudo",
        &pseudocode(&flow.cfg, &tree),
    );
}

#[test]
fn loop_entered_in_its_body_is_irreducible_and_reported_as_gotos() {
    // start enters the loop at its header `h` or, from the side, at the body
    // block `x`: the cycle h -> x -> h has two entries. `x` is the merge node
    // of both entries and follows the branch; its edge back into `h` is the
    // goto.
    let mut flow = Flow::starting_with("start");
    let h = flow.stmt("i < n");
    let x = flow.stmt("work()");
    let exit = flow.stmt("return");
    flow.branch(flow.entry(), h, x);
    flow.branch(h, x, exit);
    flow.jump(x, h);
    let dominators = DominatorTree::compute(&flow.cfg);
    assert!(!is_reducible(&flow.cfg, &dominators));

    let tree = structure_and_check(&flow.cfg);
    let report = tree.report();

    assert!(!report.is_fully_structured());
    assert_eq!(
        nodes_where(&tree, |node| matches!(node, ControlNode::Loop { .. })),
        []
    );
    assert_eq!(reasons(report), [GotoReason::RevisitedTarget]);
    assert_eq!(
        report.gotos[0].target, h,
        "the way back into the cycle is the goto"
    );
    assert_eq!(label_blocks_in_tree(&tree), [h]);
    assert_golden(
        "control-tree/multi-entry-loop.pseudo",
        &pseudocode(&flow.cfg, &tree),
    );
}

#[test]
fn jump_out_of_a_loop_to_a_shared_tail_breaks_out_of_a_labeled_block() {
    // while i < n { if bad(i) { cleanup(); goto fail } i += 1 }; done(); fail: return
    // The tail is a merge node of the loop: it follows the loop and its
    // follow, and the jump out of the loop breaks out of the labeled block
    // before it.
    let mut flow = Flow::starting_with("i = 0");
    let header = flow.stmt("i < n");
    let bad = flow.stmt("bad(i)");
    let step = flow.stmt("i += 1");
    let after = flow.stmt("done()");
    let cleanup = flow.stmt("cleanup()");
    let tail = flow.stmt("return");
    flow.fall(flow.entry(), header);
    flow.branch(header, bad, after);
    flow.branch(bad, cleanup, step);
    flow.jump(step, header);
    flow.fall(after, tail);
    flow.jump(cleanup, tail);

    let tree = structure_and_check(&flow.cfg);
    let report = tree.report();

    assert!(report.is_fully_structured(), "{report:?}");
    assert_eq!(
        nodes_where(
            &tree,
            |node| matches!(node, ControlNode::Labeled { exit, .. } if *exit == tail)
        )
        .len(),
        1
    );
    assert_golden(
        "control-tree/jump-to-shared-tail.pseudo",
        &pseudocode(&flow.cfg, &tree),
    );
}

#[test]
fn conditional_exits_to_a_shared_block_break_out_of_the_loop() {
    // Two loop-body tests both exit to `fail`, which is not the loop's
    // follow: `fail` is a merge node of the loop, so it follows the loop and
    // the follow in a labeled block that both exits break out of.
    let mut flow = Flow::starting_with("i = 0");
    let header = flow.stmt("i < n");
    let first = flow.stmt("bad_a(i)");
    let second = flow.stmt("bad_b(i)");
    let step = flow.stmt("i += 1");
    let after = flow.stmt("return 0");
    let fail = flow.stmt("return -1");
    flow.fall(flow.entry(), header);
    flow.branch(header, first, after);
    flow.branch(first, fail, second);
    flow.branch(second, fail, step);
    flow.jump(step, header);

    let tree = structure_and_check(&flow.cfg);
    let report = tree.report();

    assert!(report.is_fully_structured(), "{report:?}");
    assert_eq!(report.swept_blocks, []);
    assert_eq!(
        nodes_where(
            &tree,
            |node| matches!(node, ControlNode::Break { label: Some(exit) } if *exit == fail)
        )
        .len(),
        2
    );
    assert_golden(
        "control-tree/loop-exit-to-shared-block.pseudo",
        &pseudocode(&flow.cfg, &tree),
    );
}

#[test]
fn jump_to_exclusively_owned_code_continues_in_sequence_without_a_goto() {
    let mut flow = Flow::starting_with("a()");
    let next = flow.stmt("b()");
    let last = flow.stmt("return");
    flow.jump(flow.entry(), next);
    flow.jump(next, last);

    let tree = structure_and_check(&flow.cfg);
    let report = tree.report();

    assert!(report.is_fully_structured(), "{report:?}");
    assert_eq!(pseudocode(&flow.cfg, &tree), "a()\nb()\nreturn\n");
}

#[test]
fn goto_to_an_empty_block_has_no_node_to_label_and_is_reported_unresolved() {
    // start -> landing | h, h -> landing | return, and a tagged back edge
    // landing -> h, with `landing` empty: the loop {h, landing} has two
    // entries, and the entry reaches the empty block first. The loop's own
    // way into it is a goto to code without a node to carry its label, so
    // the report says the goto dangles.
    let mut flow = Flow::starting_with("start");
    let landing = flow.empty();
    let h = flow.stmt("i < n");
    let tail = flow.stmt("return");
    flow.branch(flow.entry(), landing, h);
    flow.branch(h, landing, tail);
    flow.edge(landing, h, EdgeKind::Back);

    let tree = structure_and_check_dangling(&flow.cfg);
    let report = tree.report();

    assert!(!report.is_fully_structured());
    assert!(goto_targets_in_tree(&tree).contains(&landing), "{tree:?}");
    assert_eq!(report.unresolved_labels, [landing]);
    assert!(!label_blocks_in_tree(&tree).contains(&landing));
}

#[test]
fn children_are_allocated_before_their_parents_when_goto_labels_are_applied() {
    let (flow, _, _) = irreducible_pair();
    let tree = structure_and_check(&flow.cfg);
    let report = tree.report();
    assert!(!report.gotos.is_empty(), "the fixture needs labels");

    assert_children_precede_parents(&tree);
}
