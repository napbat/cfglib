//! Regression tests for `DoWhile` latch labeling, in-loop sweeping of
//! escaped loop-body blocks, `sole_forward_entry` loop-tail bounds, and
//! `While` condition chains adjacent to exception regions (napbat/cfglib#149).

extern crate alloc;
use alloc::vec;

use super::{ControlNode, ControlTree, LoopKind, invariants, pseudocode};
use crate::block::BlockId;
use crate::cfg::Cfg;
use crate::edge::EdgeKind;
use crate::region::{Handler, HandlerBody, HandlerKind, Region};
use crate::test_util::{MockInst, ff};

fn add_catch(cfg: &mut Cfg<MockInst>, protected: &[BlockId], pad: BlockId, exit: BlockId) {
    for &block in protected {
        cfg.add_edge(block, pad, EdgeKind::ExceptionUnwind);
    }
    cfg.add_edge(pad, exit, EdgeKind::Jump);
    cfg.add_region(Region {
        protected_blocks: protected.iter().copied().collect(),
        handlers: vec![Handler {
            entry: pad,
            body: HandlerBody::known([pad]),
            kind: HandlerKind::Catch,
        }],
        parent: None,
    })
    .unwrap();
}

#[test]
fn a_try_inside_a_do_while_sweeps_its_escaped_sibling_inside_the_loop() {
    // Pattern A: a multi-exit `try` inside a `DoWhile` exits to a second
    // region's protected block inside the same loop. Sweeping that escaped
    // block inside the loop before popping `LoopContext` keeps transfers to
    // `latch` as structured `continue` instead of a dangling top-level `goto`.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let [header, t1, mid, t2, latch, out, pad1, pad2] = core::array::from_fn(|_| cfg.new_block());
    for (block, name) in [
        (cfg.entry(), "entry"),
        (header, "header"),
        (t1, "try1"),
        (mid, "mid"),
        (t2, "try2"),
        (latch, "latch"),
        (out, "out"),
        (pad1, "pad1"),
        (pad2, "pad2"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    cfg.add_edge(cfg.entry(), header, EdgeKind::Fallthrough);
    cfg.add_edge(header, t1, EdgeKind::Fallthrough);
    cfg.add_edge(t1, t2, EdgeKind::ConditionalTrue);
    cfg.add_edge(t1, mid, EdgeKind::ConditionalFalse);
    cfg.add_edge(mid, t2, EdgeKind::Fallthrough);
    cfg.add_edge(t2, out, EdgeKind::ConditionalTrue);
    cfg.add_edge(t2, latch, EdgeKind::ConditionalFalse);
    cfg.add_edge(latch, header, EdgeKind::ConditionalTrue);
    cfg.add_edge(latch, out, EdgeKind::ConditionalFalse);
    add_catch(&mut cfg, &[t1], pad1, out);
    add_catch(&mut cfg, &[t2], pad2, out);

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    let text = pseudocode(&cfg, &tree);
    assert_eq!(report.unresolved_labels, [], "{text}");
    assert_eq!(report.unstructured_regions, [], "{text}");
    assert!(
        tree.preorder().any(|id| matches!(
            *tree.node(id),
            ControlNode::Loop {
                header: h,
                kind: LoopKind::DoWhile { latch: span, .. },
                ..
            } if h == header && span.block() == latch
        )),
        "the loop stays a DoWhile when its escaped sibling is swept inside it:\n{text}"
    );
    invariants::check(&cfg, &tree, report, "pattern A in-loop sweep");
}

#[test]
fn a_loop_exit_inlined_tail_keeps_downstream_try_inside_do_while() {
    // Pattern B: an outer loop exits on a sole-forward-entry unclaimed tail
    // that runs a downstream `DoWhile` loop containing `try` regions. Escaping
    // a loop-only bound (`root_set().is_none()`) uses `Bound::Whole` so the
    // downstream `DoWhile` keeps its protected blocks inside its body instead
    // of sweeping them out to top level.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let [
        outer_hdr,
        outer_test,
        tail,
        inner_hdr,
        t1,
        t2,
        inner_latch,
        out,
        pad1,
        pad2,
    ] = core::array::from_fn(|_| cfg.new_block());
    for (block, name) in [
        (cfg.entry(), "entry"),
        (outer_hdr, "outer_hdr"),
        (outer_test, "outer_test"),
        (tail, "tail"),
        (inner_hdr, "inner_hdr"),
        (t1, "t1"),
        (t2, "t2"),
        (inner_latch, "inner_latch"),
        (out, "out"),
        (pad1, "pad1"),
        (pad2, "pad2"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    cfg.add_edge(cfg.entry(), outer_hdr, EdgeKind::Fallthrough);
    cfg.add_edge(outer_hdr, tail, EdgeKind::ConditionalTrue);
    cfg.add_edge(outer_hdr, outer_test, EdgeKind::ConditionalFalse);
    cfg.add_edge(outer_test, outer_hdr, EdgeKind::ConditionalTrue);
    cfg.add_edge(outer_test, out, EdgeKind::ConditionalFalse);

    cfg.add_edge(tail, inner_hdr, EdgeKind::Fallthrough);
    cfg.add_edge(inner_hdr, t1, EdgeKind::ConditionalTrue);
    cfg.add_edge(inner_hdr, t2, EdgeKind::ConditionalFalse);
    cfg.add_edge(t1, inner_latch, EdgeKind::Jump);
    cfg.add_edge(t2, inner_latch, EdgeKind::Jump);
    cfg.add_edge(inner_latch, inner_hdr, EdgeKind::ConditionalTrue);
    cfg.add_edge(inner_latch, out, EdgeKind::ConditionalFalse);
    add_catch(&mut cfg, &[t1], pad1, out);
    add_catch(&mut cfg, &[t2], pad2, out);

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    let text = pseudocode(&cfg, &tree);
    assert_eq!(report.unresolved_labels, [], "{text}");
    assert_eq!(report.unstructured_regions, [], "{text}");
    assert_eq!(report.swept_blocks, [], "{text}");
    invariants::check(&cfg, &tree, report, "pattern B loop-exit inline");
}

#[test]
fn a_handler_inlined_tail_demotes_do_while_when_its_latch_is_targeted() {
    // Stage 3 backstop: escaping a handler's `Bound::Set` into a sole-entry
    // unclaimed tail stays under `Bound::Set(unclaimed)`, so a `try` block
    // inside a downstream `DoWhile` escapes to the top-level sweep and emits a
    // `Goto` to the `DoWhile`'s latch (both directly and through an empty
    // trampoline). Demoting the `DoWhile` to `Endless` with an explicit
    // `IfThenElse` for the latch resolves the label and preserves semantics,
    // including a `Continue` inside the loop body.
    for via_empty_trampoline in [false, true] {
        let mut cfg: Cfg<MockInst> = Cfg::new();
        let [
            outer_try,
            outer_pad,
            tail,
            hdr,
            cont_arm,
            inner_try,
            tramp,
            latch,
            out,
            inner_pad,
        ] = core::array::from_fn(|_| cfg.new_block());
        for (block, name) in [
            (cfg.entry(), "entry"),
            (outer_try, "outer_try"),
            (outer_pad, "outer_pad"),
            (tail, "tail"),
            (hdr, "hdr"),
            (cont_arm, "cont_arm"),
            (inner_try, "inner_try"),
            (latch, "latch"),
            (out, "out"),
            (inner_pad, "inner_pad"),
        ] {
            cfg.block_mut(block).push(ff(name));
        }
        // `tramp` intentionally holds no instructions when used.
        cfg.add_edge(cfg.entry(), outer_try, EdgeKind::Fallthrough);
        cfg.add_edge(outer_try, out, EdgeKind::Fallthrough);
        cfg.add_edge(outer_try, outer_pad, EdgeKind::ExceptionUnwind);
        cfg.add_edge(outer_pad, tail, EdgeKind::Fallthrough);
        cfg.add_region(Region {
            protected_blocks: [outer_try].into_iter().collect(),
            handlers: vec![Handler {
                entry: outer_pad,
                body: HandlerBody::known([outer_pad]),
                kind: HandlerKind::Catch,
            }],
            parent: None,
        })
        .unwrap();

        cfg.add_edge(tail, hdr, EdgeKind::Fallthrough);
        cfg.add_edge(hdr, cont_arm, EdgeKind::ConditionalTrue);
        cfg.add_edge(hdr, inner_try, EdgeKind::ConditionalFalse);
        // Exercises rewriting an in-body `Continue` to `Break(Some(latch))`
        // inside a `Labeled { exit: latch }` wrapper.
        cfg.add_edge(cont_arm, latch, EdgeKind::ConditionalTrue);
        cfg.add_edge(cont_arm, out, EdgeKind::ConditionalFalse);
        if via_empty_trampoline {
            cfg.add_edge(inner_try, tramp, EdgeKind::Jump);
            cfg.add_edge(tramp, latch, EdgeKind::Jump);
        } else {
            cfg.add_edge(inner_try, latch, EdgeKind::Jump);
        }
        cfg.add_edge(latch, hdr, EdgeKind::ConditionalTrue);
        cfg.add_edge(latch, out, EdgeKind::ConditionalFalse);
        add_catch(&mut cfg, &[inner_try], inner_pad, out);

        let tree = ControlTree::compute(&cfg);
        let report = tree.report();
        let text = pseudocode(&cfg, &tree);
        assert_eq!(
            report.unresolved_labels,
            [],
            "trampoline={via_empty_trampoline}:\n{text}"
        );
        assert!(
            tree.preorder().any(|id| matches!(
                *tree.node(id),
                ControlNode::Loop {
                    header,
                    kind: LoopKind::Endless,
                    ..
                } if header == hdr
            )),
            "targeted DoWhile demotes to Endless (trampoline={via_empty_trampoline}):\n{text}"
        );
        assert!(
            tree.preorder().any(
                |id| matches!(*tree.node(id), ControlNode::Label { block, .. } if block == latch)
            ),
            "demoted latch carries its label (trampoline={via_empty_trampoline}):\n{text}"
        );
        invariants::check(&cfg, &tree, report, "handler-inlined demoted DoWhile");
    }
}

#[test]
fn nested_demoted_do_whiles_preserve_multilevel_continues_and_arena_order() {
    // Two nested `DoWhile` loops both entered inside a handler's `unclaimed`
    // tail, both with escaped `try` blocks jumping back to their latches and
    // with an inner branch continuing to the outer latch as well as the inner
    // latch.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let [
        outer_try,
        outer_pad,
        tail,
        out_hdr,
        in_hdr,
        in_branch,
        in_try,
        in_latch,
        out_try,
        out_latch,
        out,
        in_pad,
        out_pad,
    ] = core::array::from_fn(|_| cfg.new_block());
    for (block, name) in [
        (cfg.entry(), "entry"),
        (outer_try, "outer_try"),
        (outer_pad, "outer_pad"),
        (tail, "tail"),
        (out_hdr, "out_hdr"),
        (in_hdr, "in_hdr"),
        (in_branch, "in_branch"),
        (in_try, "in_try"),
        (in_latch, "in_latch"),
        (out_try, "out_try"),
        (out_latch, "out_latch"),
        (out, "out"),
        (in_pad, "in_pad"),
        (out_pad, "out_pad"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    cfg.add_edge(cfg.entry(), outer_try, EdgeKind::Fallthrough);
    cfg.add_edge(outer_try, out, EdgeKind::Fallthrough);
    cfg.add_edge(outer_try, outer_pad, EdgeKind::ExceptionUnwind);
    cfg.add_edge(outer_pad, tail, EdgeKind::Fallthrough);
    cfg.add_region(Region {
        protected_blocks: [outer_try].into_iter().collect(),
        handlers: vec![Handler {
            entry: outer_pad,
            body: HandlerBody::known([outer_pad]),
            kind: HandlerKind::Catch,
        }],
        parent: None,
    })
    .unwrap();

    cfg.add_edge(tail, out_hdr, EdgeKind::Fallthrough);
    cfg.add_edge(out_hdr, in_hdr, EdgeKind::ConditionalTrue);
    cfg.add_edge(out_hdr, out_try, EdgeKind::ConditionalFalse);

    cfg.add_edge(in_hdr, in_branch, EdgeKind::ConditionalTrue);
    cfg.add_edge(in_hdr, in_try, EdgeKind::ConditionalFalse);
    // Multi-level continue to outer latch and single-level continue to inner latch.
    cfg.add_edge(in_branch, out_latch, EdgeKind::ConditionalTrue);
    cfg.add_edge(in_branch, in_latch, EdgeKind::ConditionalFalse);
    cfg.add_edge(in_try, in_latch, EdgeKind::Jump);
    cfg.add_edge(in_latch, in_hdr, EdgeKind::ConditionalTrue);
    cfg.add_edge(in_latch, out_latch, EdgeKind::ConditionalFalse);

    cfg.add_edge(out_try, out_latch, EdgeKind::Jump);
    cfg.add_edge(out_latch, out_hdr, EdgeKind::ConditionalTrue);
    cfg.add_edge(out_latch, out, EdgeKind::ConditionalFalse);

    add_catch(&mut cfg, &[in_try], in_pad, out);
    add_catch(&mut cfg, &[out_try], out_pad, out);

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    let text = pseudocode(&cfg, &tree);
    assert_eq!(report.unresolved_labels, [], "{text}");
    invariants::check(&cfg, &tree, report, "nested demoted DoWhiles");
}

#[test]
fn a_while_condition_chain_does_not_swallow_a_try_anchor() {
    // A straight-line `While` condition chain whose trailing link anchors a
    // `try` region must fall back to `Endless` so the region stays structured
    // rather than being absorbed into `LoopKind::While::condition`.
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let [header, cond, body, out, pad] = core::array::from_fn(|_| cfg.new_block());
    for (block, name) in [
        (cfg.entry(), "entry"),
        (header, "header"),
        (cond, "cond"),
        (body, "body"),
        (out, "out"),
        (pad, "pad"),
    ] {
        cfg.block_mut(block).push(ff(name));
    }
    cfg.add_edge(cfg.entry(), header, EdgeKind::Fallthrough);
    cfg.add_edge(header, cond, EdgeKind::Fallthrough);
    cfg.add_edge(cond, out, EdgeKind::ConditionalTrue);
    cfg.add_edge(cond, body, EdgeKind::ConditionalFalse);
    cfg.add_edge(body, header, EdgeKind::Jump);
    add_catch(&mut cfg, &[cond], pad, out);

    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    let text = pseudocode(&cfg, &tree);
    assert_eq!(report.unresolved_labels, [], "{text}");
    assert_eq!(report.unstructured_regions, [], "{text}");
    invariants::check(&cfg, &tree, report, "while chain try anchor");
}
