//! Which code a `try` holds: one region's protected code, the exits it
//! resumes at, and the code of other regions it must leave alone.

extern crate alloc;
use alloc::vec;

use super::semantics::assert_runs_alike;
use super::{
    body_contains_block, body_subtree, contains_block, find_try_catch, has_node_kind, pseudocode,
};
use crate::block::BlockId;
use crate::cfg::Cfg;
use crate::edge::EdgeKind;
use crate::region::{Handler, HandlerBody, HandlerKind, Region};
use crate::test_util::{MockInst, ff};
use crate::{ControlNode, ControlTree};

#[test]
fn a_try_anchored_at_a_switch_case_is_structured_inside_that_case() {
    // b0 dispatches to the cases p and q, which rejoin at m. p is protected
    // and its pad h rejoins at m too: the case arm of p is the try.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let p = cfg.new_block();
    let q = cfg.new_block();
    let handler = cfg.new_block();
    let merge = cfg.new_block();
    for (block, name) in [
        (cfg.entry(), "dispatch"),
        (p, "protected"),
        (q, "other"),
        (handler, "caught"),
        (merge, "after"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    cfg.add_edge(cfg.entry(), p, EdgeKind::SwitchCase);
    cfg.add_edge(cfg.entry(), q, EdgeKind::SwitchCase);
    cfg.add_edge(p, merge, EdgeKind::Fallthrough);
    cfg.add_edge(q, merge, EdgeKind::Fallthrough);
    cfg.add_edge(p, handler, EdgeKind::ExceptionHandler);
    cfg.add_edge(handler, merge, EdgeKind::Fallthrough);
    cfg.add_region(Region {
        protected_blocks: [p].into_iter().collect(),
        handlers: vec![Handler {
            entry: handler,
            body: HandlerBody::known([handler]),
            kind: HandlerKind::Catch,
        }],
        parent: None,
    })
    .unwrap();

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    assert_eq!(
        report.unstructured_regions,
        [],
        "the region has a known extent: {}",
        pseudocode(&cfg, &tree)
    );
    let (try_body, _, _) = find_try_catch(&tree).expect("the case of p is a try");
    assert!(body_contains_block(&tree, try_body, p));
}

#[test]
fn a_region_entered_at_two_blocks_is_not_one_try() {
    // Both arms of the branch are protected by one region, so ordinary flow
    // enters its protected code at two blocks. No single `try` holds both
    // arms: the tree would cover one and leave the other raising into a pad
    // that its try does not enclose, so the region stays plain flow.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let first = cfg.new_block();
    let second = cfg.new_block();
    let handler = cfg.new_block();
    let merge = cfg.new_block();
    for (block, name) in [
        (cfg.entry(), "test"),
        (first, "first"),
        (second, "second"),
        (handler, "caught"),
        (merge, "after"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    cfg.add_edge(cfg.entry(), first, EdgeKind::ConditionalTrue);
    cfg.add_edge(cfg.entry(), second, EdgeKind::ConditionalFalse);
    cfg.add_edge(first, merge, EdgeKind::Fallthrough);
    cfg.add_edge(second, merge, EdgeKind::Fallthrough);
    cfg.add_edge(first, handler, EdgeKind::ExceptionHandler);
    cfg.add_edge(second, handler, EdgeKind::ExceptionHandler);
    cfg.add_edge(handler, merge, EdgeKind::Fallthrough);
    let region = cfg
        .add_region(Region {
            protected_blocks: [first, second].into_iter().collect(),
            handlers: vec![Handler {
                entry: handler,
                body: HandlerBody::known([handler]),
                kind: HandlerKind::Catch,
            }],
            parent: None,
        })
        .unwrap();

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    assert_eq!(report.unstructured_regions, [region], "{tree:?}");
    assert!(
        !has_node_kind(&tree, |node| matches!(node, ControlNode::TryCatch { .. })),
        "{}",
        pseudocode(&cfg, &tree)
    );
    assert!(contains_block(&tree, handler), "the pad is still emitted");
}

/// `try { x } catch { ... }; between; try { y } catch { ... }; end`, where the
/// first handler leaves to a block of its own, so the first region's exits
/// differ between its body and its handler. With `branching_first_try` the
/// first body also has a second exit, to a side block that rejoins at the end.
fn two_tries_in_sequence(branching_first_try: bool) -> (Cfg<MockInst>, [crate::BlockId; 2]) {
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let between = cfg.new_block();
    let second = cfg.new_block();
    let end = cfg.new_block();
    let first_pad = cfg.new_block();
    let first_pad_exit = cfg.new_block();
    let second_pad = cfg.new_block();
    let side = cfg.new_block();
    for (block, name) in [
        (cfg.entry(), "x"),
        (between, "between"),
        (second, "y"),
        (end, "end"),
        (first_pad, "first_caught"),
        (first_pad_exit, "first_leaves"),
        (second_pad, "second_caught"),
        (side, "side"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    if branching_first_try {
        cfg.add_edge(cfg.entry(), between, EdgeKind::ConditionalTrue);
        cfg.add_edge(cfg.entry(), side, EdgeKind::ConditionalFalse);
        cfg.add_edge(side, end, EdgeKind::Fallthrough);
    } else {
        cfg.add_edge(cfg.entry(), between, EdgeKind::Fallthrough);
    }
    cfg.add_edge(between, second, EdgeKind::Fallthrough);
    cfg.add_edge(second, end, EdgeKind::Fallthrough);
    cfg.add_edge(cfg.entry(), first_pad, EdgeKind::ExceptionHandler);
    cfg.add_edge(first_pad, first_pad_exit, EdgeKind::Fallthrough);
    cfg.add_edge(second, second_pad, EdgeKind::ExceptionHandler);
    for (protected, pad, extent) in [
        (cfg.entry(), first_pad, vec![first_pad]),
        (second, second_pad, vec![second_pad]),
    ] {
        cfg.add_region(Region {
            protected_blocks: [protected].into_iter().collect(),
            handlers: vec![Handler {
                entry: pad,
                body: HandlerBody::known(extent),
                kind: HandlerKind::Catch,
            }],
            parent: None,
        })
        .unwrap();
    }
    (cfg, [between, second])
}

fn count_tries_in_try_bodies(tree: &ControlTree) -> usize {
    tree.preorder()
        .filter_map(|id| match *tree.node(id) {
            ControlNode::TryCatch { try_body, .. } => Some(try_body),
            _ => None,
        })
        .map(|body| {
            body_subtree(tree, body)
                .into_iter()
                .filter(|&id| matches!(tree.node(id), ControlNode::TryCatch { .. }))
                .count()
        })
        .sum()
}

#[test]
fn a_try_resumes_after_its_body_when_its_handler_leaves_elsewhere() {
    // The first region's body falls into `between`, its handler into
    // `first_leaves`, so the two exits differ. The code after the try belongs
    // after it, not in it, and the second try follows the first.
    let (cfg, [between, _]) = two_tries_in_sequence(false);
    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    let (try_body, _, _) = find_try_catch(&tree).expect("the first region is a try");
    assert!(
        !body_contains_block(&tree, try_body, between),
        "{}",
        pseudocode(&cfg, &tree)
    );
    assert_eq!(count_tries_in_try_bodies(&tree), 0);
    assert!(report.is_fully_structured(), "{report:?}");
}

#[test]
fn a_try_is_not_swallowed_into_the_try_before_it() {
    // The first try leaves its body along two arms, so it has no single exit
    // to resume at. Neither the unprotected code after it nor the second
    // region's protected code is lifted into it.
    let (cfg, _) = two_tries_in_sequence(true);
    let tree = ControlTree::compute(&cfg);
    assert_eq!(
        count_tries_in_try_bodies(&tree),
        0,
        "{}",
        pseudocode(&cfg, &tree)
    );
}

#[test]
fn a_try_does_not_hold_code_that_no_region_protects() {
    // `if (*a != 0 && *b != 0) helper_1; helper_2;`, where the loads and their
    // tests are protected and both calls are not: an exception of `helper_1`
    // is not caught by the handler, so no `try` may hold it, though only the
    // protected code reaches it.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let second = cfg.new_block();
    let call_1 = cfg.new_block();
    let call_2 = cfg.new_block();
    let pad = cfg.new_block();
    for (block, name) in [
        (cfg.entry(), "test_a"),
        (second, "test_b"),
        (call_1, "helper_1"),
        (call_2, "helper_2"),
        (pad, "caught"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    cfg.add_edge(cfg.entry(), second, EdgeKind::ConditionalTrue);
    cfg.add_edge(cfg.entry(), call_2, EdgeKind::ConditionalFalse);
    cfg.add_edge(second, call_1, EdgeKind::ConditionalTrue);
    cfg.add_edge(second, call_2, EdgeKind::ConditionalFalse);
    cfg.add_edge(call_1, call_2, EdgeKind::Fallthrough);
    cfg.add_edge(cfg.entry(), pad, EdgeKind::ExceptionUnwind);
    cfg.add_edge(second, pad, EdgeKind::ExceptionUnwind);
    cfg.add_region(Region {
        protected_blocks: [cfg.entry(), second].into_iter().collect(),
        handlers: vec![Handler {
            entry: pad,
            body: HandlerBody::known([pad]),
            kind: HandlerKind::Catch,
        }],
        parent: None,
    })
    .unwrap();

    let tree = ControlTree::compute(&cfg);
    let text = pseudocode(&cfg, &tree);
    assert_eq!(tree.report().unstructured_regions, [], "{text}");
    let (try_body, _, _) = find_try_catch(&tree).expect("the region is a try");
    for unprotected in [call_1, call_2] {
        assert!(
            !body_contains_block(&tree, try_body, unprotected),
            "the try holds unprotected code: {text}"
        );
        assert!(contains_block(&tree, unprotected), "{text}");
    }
}

#[test]
fn a_handler_that_resumes_at_the_start_of_its_try_jumps_to_the_try() {
    // `start; retry: try { faults } catch { fix; goto retry; } end`, the
    // handler resuming at the faulting code, as an SEH filter that continues
    // execution does. No jump may enter a `try` body, so the label of the
    // faulting code wraps the `try`.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let faults = cfg.new_block();
    let end = cfg.new_block();
    let pad = cfg.new_block();
    let caught = cfg.new_block();
    let fix = cfg.new_block();
    for (block, name) in [
        (cfg.entry(), "start"),
        (faults, "faults"),
        (end, "end"),
        (pad, "dispatch"),
        (caught, "caught"),
        (fix, "fix"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    cfg.add_edge(cfg.entry(), faults, EdgeKind::Fallthrough);
    cfg.add_edge(faults, end, EdgeKind::Fallthrough);
    cfg.add_edge(faults, pad, EdgeKind::ExceptionUnwind);
    cfg.add_edge(pad, caught, EdgeKind::ConditionalTrue);
    cfg.add_edge(pad, fix, EdgeKind::ConditionalFalse);
    cfg.add_edge(caught, end, EdgeKind::Fallthrough);
    cfg.add_edge(fix, faults, EdgeKind::Jump);
    cfg.add_region(Region {
        protected_blocks: [faults].into_iter().collect(),
        handlers: vec![Handler {
            entry: pad,
            body: HandlerBody::known([pad, caught, fix]),
            kind: HandlerKind::Catch,
        }],
        parent: None,
    })
    .unwrap();

    let tree = ControlTree::compute(&cfg);
    let text = pseudocode(&cfg, &tree);
    assert_eq!(tree.report().unstructured_regions, [], "{text}");
    let (try_body, _, _) = find_try_catch(&tree).expect("the region is a try");
    assert!(
        !body_subtree(&tree, try_body)
            .into_iter()
            .any(|id| matches!(tree.node(id), ControlNode::Label { .. })),
        "a label inside the try body: {text}"
    );
    assert!(
        tree.preorder().any(|id| match *tree.node(id) {
            ControlNode::Label { block, body } => {
                block == faults
                    && matches!(tree.body(body), &[only]
                        if matches!(tree.node(only), ControlNode::TryCatch { .. }))
            }
            _ => false,
        }),
        "the label of the faulting code wraps the try: {text}"
    );
}

#[test]
fn two_filters_that_share_a_retry_jump_find_the_label_of_the_retried_code() {
    // `again: __try { r = *p; } __except (filter()) { goto again; } return r;`
    // as compiled code has it: the load and the store of `r` raise into one
    // filter each, and both filters reach one block that only jumps to
    // `again`. That block emits no node, so a goto to it names the code that
    // it leads to. The region of the store also holds the `return`. `code`
    // tells whether `again` holds code before the `__try`.
    for code in [false, true] {
        let mut cfg: Cfg<MockInst> = Cfg::new();
        let [
            again,
            load,
            store,
            end,
            retry,
            pad_1,
            pad_2,
            search_1,
            search_2,
        ] = core::array::from_fn(|_| cfg.new_block());
        for (block, name) in [
            (cfg.entry(), "start"),
            (load, "load"),
            (store, "store"),
            (end, "end"),
            (pad_1, "filter_1"),
            (pad_2, "filter_2"),
            (search_1, "search_1"),
            (search_2, "search_2"),
        ] {
            cfg.block_mut(block).push(ff(name));
        }
        if code {
            cfg.block_mut(again).push(ff("again"));
        }
        cfg.add_edge(cfg.entry(), again, EdgeKind::Fallthrough);
        cfg.add_edge(again, load, EdgeKind::Fallthrough);
        cfg.add_edge(load, store, EdgeKind::Fallthrough);
        cfg.add_edge(store, end, EdgeKind::Fallthrough);
        cfg.add_edge(retry, again, EdgeKind::Jump);
        for (raises, protected, pad, search) in [
            (load, vec![load], pad_1, search_1),
            (store, vec![store, end], pad_2, search_2),
        ] {
            cfg.add_edge(raises, pad, EdgeKind::ExceptionUnwind);
            cfg.add_edge(pad, retry, EdgeKind::SwitchCase);
            cfg.add_edge(pad, raises, EdgeKind::SwitchCase);
            cfg.add_edge(pad, search, EdgeKind::SwitchCase);
            cfg.add_region(Region {
                protected_blocks: protected.into_iter().collect(),
                handlers: vec![Handler {
                    entry: pad,
                    body: HandlerBody::known([pad, search]),
                    kind: HandlerKind::Catch,
                }],
                parent: None,
            })
            .unwrap();
        }

        let tree = ControlTree::compute(&cfg);
        let text = pseudocode(&cfg, &tree);
        let report = tree.report();
        assert_eq!(report.unresolved_labels, [], "code {code}: {text}");
        assert_runs_alike(&cfg, &tree, report, "two filters that share a retry jump");
    }
}

/// `try { a; if x goto entry; } b; entry: try { later } end`, where no region
/// protects `b`: the entry of the second region holds no code, so no node of
/// its body stands for it. `code` tells whether `later` holds code.
fn a_region_entered_at_a_block_without_code(code: bool) -> (Cfg<MockInst>, BlockId, BlockId) {
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let [b, entry, later, end, pad_1, pad_2] = core::array::from_fn(|_| cfg.new_block());
    for (block, name) in [
        (cfg.entry(), "a"),
        (b, "b"),
        (end, "end"),
        (pad_1, "caught_1"),
        (pad_2, "caught_2"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    if code {
        cfg.block_mut(later).push(ff("later"));
    }
    cfg.add_edge(cfg.entry(), entry, EdgeKind::ConditionalTrue);
    cfg.add_edge(cfg.entry(), b, EdgeKind::ConditionalFalse);
    cfg.add_edge(b, entry, EdgeKind::Jump);
    cfg.add_edge(entry, later, EdgeKind::Jump);
    cfg.add_edge(later, end, EdgeKind::Jump);
    for (protected, pad) in [(vec![cfg.entry()], pad_1), (vec![entry, later], pad_2)] {
        for &block in &protected {
            cfg.add_edge(block, pad, EdgeKind::ExceptionUnwind);
        }
        cfg.add_region(Region {
            protected_blocks: protected.into_iter().collect(),
            handlers: vec![Handler {
                entry: pad,
                body: HandlerBody::known([pad]),
                kind: HandlerKind::Catch,
            }],
            parent: None,
        })
        .unwrap();
    }
    (cfg, entry, later)
}

#[test]
fn a_goto_to_a_try_whose_entry_holds_no_code_finds_the_label_of_the_try() {
    // `b` may not lie in the first `try`, so a goto reaches it, and it leaves
    // for the second `try` by another. The entry there emits no node: the
    // label of the `try` names the first node of its body, or the entry when
    // no block has code.
    for code in [true, false] {
        let (cfg, entry, later) = a_region_entered_at_a_block_without_code(code);
        let tree = ControlTree::compute(&cfg);
        let text = pseudocode(&cfg, &tree);
        let report = tree.report();
        assert_eq!(report.unresolved_labels, [], "{text}");
        let named = if code { later } else { entry };
        assert!(
            report.gotos.iter().any(|goto| goto.target == named),
            "{report:?} {text}"
        );
        assert!(
            tree.preorder().any(|id| matches!(*tree.node(id),
                ControlNode::Label { block, body } if block == named
                    && matches!(tree.body(body), &[only]
                        if matches!(tree.node(only), ControlNode::TryCatch { .. })))),
            "the label wraps the try: {text}"
        );
        assert_runs_alike(&cfg, &tree, report, "a try entered at a block without code");
    }
}

#[test]
fn a_try_does_not_take_the_test_block_of_its_loop_from_another_region() {
    // b1 heads a do-while whose latch b2 is protected by a second region, not
    // by the try around b1. The latch is the loop's test, which the loop node
    // would own, so the loop is endless inside the try and b2 keeps its try.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let header = cfg.new_block();
    let latch = cfg.new_block();
    let exit = cfg.new_block();
    let first_pad = cfg.new_block();
    let second_pad = cfg.new_block();
    for (block, name) in [
        (cfg.entry(), "start"),
        (header, "loop_head"),
        (latch, "loop_test"),
        (exit, "end"),
        (first_pad, "first_caught"),
        (second_pad, "second_caught"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    cfg.add_edge(cfg.entry(), header, EdgeKind::Fallthrough);
    cfg.add_edge(header, latch, EdgeKind::Fallthrough);
    cfg.add_edge(latch, header, EdgeKind::ConditionalTrue);
    cfg.add_edge(latch, exit, EdgeKind::ConditionalFalse);
    cfg.add_edge(header, first_pad, EdgeKind::ExceptionHandler);
    cfg.add_edge(latch, second_pad, EdgeKind::ExceptionHandler);
    for (protected, pad) in [(header, first_pad), (latch, second_pad)] {
        cfg.add_region(Region {
            protected_blocks: [protected].into_iter().collect(),
            handlers: vec![Handler {
                entry: pad,
                body: HandlerBody::known([pad]),
                kind: HandlerKind::Catch,
            }],
            parent: None,
        })
        .unwrap();
    }

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    assert_eq!(
        tree.preorder()
            .filter(|&id| matches!(tree.node(id), ControlNode::TryCatch { .. }))
            .count(),
        2,
        "both regions stay a try: {}",
        pseudocode(&cfg, &tree)
    );
    assert_eq!(report.unstructured_regions, [], "{report:?}");
    assert_eq!(count_tries_in_try_bodies(&tree), 0);
}
