//! Graphs with a hundred thousand blocks that the structurer has to sweep, jump
//! into, or claim for a region: the work has to stay linear in the number of
//! blocks, not quadratic in it.
//!
//! Each test checks that every instruction of the graph appears in the tree
//! exactly once, which is what a decompiler relies on, and that no label is
//! left without its block.

extern crate alloc;
use alloc::vec::Vec;

use super::small_stack::on_small_stack;
use crate::block::BlockId;
use crate::cfg::Cfg;
use crate::edge::EdgeKind;
use crate::region::{Handler, HandlerBody, HandlerKind, Region};
use crate::test_util::{DfInst, df_ff};
use crate::{ControlTree, StructuringReport};

const BLOCKS: usize = 100_000;

fn new_block(cfg: &mut Cfg<DfInst>) -> BlockId {
    let block = cfg.new_block();
    cfg.block_mut(block).push(df_ff("work"));
    cfg.block_mut(block).push(df_ff("more"));
    block
}

/// Structure `cfg` on a small stack and check that every instruction is in the
/// tree once. Returns the report.
fn structure_and_cover(build: fn(usize) -> Cfg<DfInst>) -> StructuringReport {
    on_small_stack(move || {
        let cfg = build(BLOCKS);
        let tree = ControlTree::compute(&cfg);
        let report = tree.report();
        let mut seen = 0;
        tree.for_each_instruction(&cfg, |_, _| seen += 1);
        let total: usize = cfg
            .block_ids()
            .map(|block| cfg.block(block).instructions().len())
            .sum();
        assert_eq!(seen, total, "every instruction once");
        assert_eq!(report.unresolved_labels, []);
        report.clone()
    })
}

/// A switch whose `count` arms each jump to one shared block that the switch
/// has no merge at, so every arm names a block with `count` predecessors and
/// breaks out of the labeled block it follows. The shared block and the
/// default go on at one tail, which is the merge: were the default to leave
/// the function instead, the arms would rejoin at the shared block beside it
/// and jump nowhere.
fn jumps_into_one_block(count: usize) -> Cfg<DfInst> {
    let mut cfg = Cfg::new();
    let dispatch = cfg.entry();
    cfg.block_mut(dispatch).push(df_ff("switch"));
    let shared = new_block(&mut cfg);
    let other = new_block(&mut cfg);
    let tail = new_block(&mut cfg);
    for _ in 0..count {
        let arm = new_block(&mut cfg);
        cfg.add_edge(dispatch, arm, EdgeKind::SwitchCase);
        cfg.add_edge(arm, shared, EdgeKind::Jump);
    }
    cfg.add_edge(dispatch, other, EdgeKind::Fallthrough);
    cfg.add_edge(shared, tail, EdgeKind::Fallthrough);
    cfg.add_edge(other, tail, EdgeKind::Fallthrough);
    cfg
}

/// A switch whose `count` arms each jump to one shared block while its
/// default leaves the function: the arms rejoin at the shared block.
fn arms_beside_a_diverging_default(count: usize) -> Cfg<DfInst> {
    let mut cfg = Cfg::new();
    let dispatch = cfg.entry();
    cfg.block_mut(dispatch).push(df_ff("switch"));
    let shared = new_block(&mut cfg);
    let other = new_block(&mut cfg);
    for _ in 0..count {
        let arm = new_block(&mut cfg);
        cfg.add_edge(dispatch, arm, EdgeKind::SwitchCase);
        cfg.add_edge(arm, shared, EdgeKind::Jump);
    }
    cfg.add_edge(dispatch, other, EdgeKind::Fallthrough);
    cfg
}

/// A switch whose arms `x(i)` each jump to one shared tail and then to a
/// block `u(i)` of their own. Only the first jump of a block is its flow, so
/// no walk reaches a `u`, and the sweep emits each of them.
fn swept_blocks(count: usize) -> Cfg<DfInst> {
    let mut cfg = Cfg::new();
    let dispatch = cfg.entry();
    cfg.block_mut(dispatch).push(df_ff("switch"));
    let other = new_block(&mut cfg);
    let tail = new_block(&mut cfg);
    for _ in 0..count {
        let arm = new_block(&mut cfg);
        let target = new_block(&mut cfg);
        cfg.add_edge(dispatch, arm, EdgeKind::SwitchCase);
        cfg.add_edge(arm, tail, EdgeKind::Jump);
        cfg.add_edge(arm, target, EdgeKind::Jump);
    }
    cfg.add_edge(dispatch, other, EdgeKind::Fallthrough);
    cfg.add_edge(other, tail, EdgeKind::Fallthrough);
    cfg
}

/// A chain of `count` blocks, each protected by a region of its own whose
/// catch pad no call unwinds into. The pad `p(i)` jumps to the blocks `d(i)`
/// and `d(i + 1)`, which nothing else reaches: the sweep emits each pad with
/// the code its first jump reaches, and the code only a second jump reaches
/// on its own.
fn dead_pads(count: usize) -> Cfg<DfInst> {
    let mut cfg = Cfg::new();
    let entry = cfg.entry();
    cfg.block_mut(entry).push(df_ff("start"));
    let chain: Vec<BlockId> = (0..count).map(|_| new_block(&mut cfg)).collect();
    let pads: Vec<BlockId> = (0..count).map(|_| new_block(&mut cfg)).collect();
    let dead: Vec<BlockId> = (0..=count).map(|_| new_block(&mut cfg)).collect();
    cfg.add_edge(entry, chain[0], EdgeKind::Fallthrough);
    for index in 0..count {
        if let Some(&next) = chain.get(index + 1) {
            cfg.add_edge(chain[index], next, EdgeKind::Fallthrough);
        }
        cfg.add_edge(pads[index], dead[index], EdgeKind::Jump);
        cfg.add_edge(pads[index], dead[index + 1], EdgeKind::Jump);
        cfg.add_region(Region {
            protected_blocks: [chain[index]].into_iter().collect(),
            handlers: alloc::vec![Handler {
                entry: pads[index],
                body: HandlerBody::known([pads[index]]),
                kind: HandlerKind::Catch,
            }],
            parent: None,
        })
        .unwrap();
    }
    cfg
}

/// `count` regions, each protecting one block of a chain, each with a catch pad
/// that no call unwinds into but the protected block. A pad's extent is the pad
/// alone, and every pad jumps to the first block of one shared tail of `count`
/// blocks: the code after the `try`.
fn pads_sharing_a_tail(count: usize) -> Cfg<DfInst> {
    let mut cfg = Cfg::new();
    let entry = cfg.entry();
    cfg.block_mut(entry).push(df_ff("start"));
    let chain: Vec<BlockId> = (0..count).map(|_| new_block(&mut cfg)).collect();
    let tail: Vec<BlockId> = (0..count).map(|_| new_block(&mut cfg)).collect();
    cfg.add_edge(entry, chain[0], EdgeKind::Fallthrough);
    for pair in chain.windows(2) {
        cfg.add_edge(pair[0], pair[1], EdgeKind::Fallthrough);
    }
    cfg.add_edge(chain[count - 1], tail[0], EdgeKind::Fallthrough);
    for pair in tail.windows(2) {
        cfg.add_edge(pair[0], pair[1], EdgeKind::Fallthrough);
    }
    for &protected in &chain {
        let pad = new_block(&mut cfg);
        cfg.add_edge(protected, pad, EdgeKind::ExceptionHandler);
        cfg.add_edge(pad, tail[0], EdgeKind::Jump);
        cfg.add_region(Region {
            protected_blocks: [protected].into_iter().collect(),
            handlers: alloc::vec![Handler {
                entry: pad,
                body: HandlerBody::known([pad]),
                kind: HandlerKind::Catch,
            }],
            parent: None,
        })
        .unwrap();
    }
    cfg
}

/// One region with `count` handlers, each a pad that jumps to the first block
/// of one shared tail of `count` blocks.
fn many_handlers(count: usize) -> Cfg<DfInst> {
    let mut cfg = Cfg::new();
    let entry = cfg.entry();
    cfg.block_mut(entry).push(df_ff("start"));
    let protected = new_block(&mut cfg);
    let tail: Vec<BlockId> = (0..count).map(|_| new_block(&mut cfg)).collect();
    cfg.add_edge(entry, protected, EdgeKind::Fallthrough);
    cfg.add_edge(protected, tail[0], EdgeKind::Fallthrough);
    for pair in tail.windows(2) {
        cfg.add_edge(pair[0], pair[1], EdgeKind::Fallthrough);
    }
    let handlers = (0..count)
        .map(|_| {
            let pad = new_block(&mut cfg);
            cfg.add_edge(protected, pad, EdgeKind::ExceptionHandler);
            cfg.add_edge(pad, tail[0], EdgeKind::Jump);
            Handler {
                entry: pad,
                body: HandlerBody::known([pad]),
                kind: HandlerKind::Catch,
            }
        })
        .collect();
    cfg.add_region(Region {
        protected_blocks: [protected].into_iter().collect(),
        handlers,
        parent: None,
    })
    .unwrap();
    cfg
}

/// `count` endless loops nested in each other, each with its header protected
/// by a region of its own (one block, one catch pad that jumps to the way out
/// of the function): the regions are as many as the loops, and each loop sits
/// in the body of a `try` that holds one block of it.
fn endless_loops_each_in_a_try(count: usize) -> Cfg<DfInst> {
    let mut cfg = Cfg::new();
    let entry = cfg.entry();
    cfg.block_mut(entry).push(df_ff("start"));
    let headers: Vec<BlockId> = (0..count).map(|_| new_block(&mut cfg)).collect();
    let tests: Vec<BlockId> = (0..count).map(|_| new_block(&mut cfg)).collect();
    let latches: Vec<BlockId> = (0..count).map(|_| new_block(&mut cfg)).collect();
    let out = new_block(&mut cfg);
    cfg.add_edge(entry, headers[0], EdgeKind::Fallthrough);
    for index in 0..count {
        if let Some(&inner) = headers.get(index + 1) {
            cfg.add_edge(headers[index], inner, EdgeKind::Fallthrough);
        }
        let leave = if index == 0 { out } else { tests[index - 1] };
        cfg.add_edge(tests[index], leave, EdgeKind::ConditionalTrue);
        cfg.add_edge(tests[index], latches[index], EdgeKind::ConditionalFalse);
        cfg.add_edge(latches[index], headers[index], EdgeKind::Jump);
    }
    cfg.add_edge(headers[count - 1], tests[count - 1], EdgeKind::Fallthrough);
    for &header in &headers {
        let pad = new_block(&mut cfg);
        cfg.add_edge(header, pad, EdgeKind::ExceptionHandler);
        cfg.add_edge(pad, out, EdgeKind::Jump);
        cfg.add_region(Region {
            protected_blocks: [header].into_iter().collect(),
            handlers: alloc::vec![Handler {
                entry: pad,
                body: HandlerBody::known([pad]),
                kind: HandlerKind::Catch,
            }],
            parent: None,
        })
        .unwrap();
    }
    cfg
}

#[test]
fn a_hundred_thousand_jumps_into_one_block_structure_in_linear_time() {
    let report = structure_and_cover(jumps_into_one_block);
    assert!(report.is_fully_structured(), "{:?}", report.gotos.first());
}

#[test]
fn a_hundred_thousand_arms_rejoin_beside_a_diverging_default_in_linear_time() {
    let report = structure_and_cover(arms_beside_a_diverging_default);
    assert!(report.is_fully_structured(), "{:?}", report.gotos.first());
}

#[test]
fn a_hundred_thousand_swept_blocks_are_emitted_in_linear_time() {
    let report = structure_and_cover(swept_blocks);
    assert!(
        report.swept_blocks.len() > BLOCKS / 2,
        "the refused blocks are swept: {}",
        report.swept_blocks.len()
    );
}

#[test]
fn a_hundred_thousand_dead_pads_and_their_jump_targets_are_emitted_in_linear_time() {
    let report = structure_and_cover(dead_pads);
    assert_eq!(report.unstructured_regions, []);
    assert!(
        report.swept_blocks.len() > BLOCKS / 2,
        "the dead blocks are swept: {}",
        report.swept_blocks.len()
    );
}

#[test]
fn a_hundred_thousand_pads_sharing_a_tail_are_ordered_in_linear_time() {
    let report = structure_and_cover(pads_sharing_a_tail);
    assert_eq!(report.unstructured_regions, []);
}

#[test]
fn a_hundred_thousand_handlers_of_one_region_are_ordered_in_linear_time() {
    let report = structure_and_cover(many_handlers);
    assert_eq!(report.unstructured_regions, []);
}

/// `count` nested `DoWhile` loops whose bodies sit inside one enclosing `try`
/// while an inner branch jumps to a block outside the `try` (yet inside the
/// outermost loop): tests that `set_bound_deferred` prevents inner loops from
/// re-scanning targets excluded by an enclosing `Bound::Set`.
fn nested_do_whiles_inside_one_try(count: usize) -> Cfg<DfInst> {
    let mut cfg = Cfg::new();
    let entry = cfg.entry();
    cfg.block_mut(entry).push(df_ff("start"));
    let headers: Vec<BlockId> = (0..count).map(|_| new_block(&mut cfg)).collect();
    let latches: Vec<BlockId> = (0..count).map(|_| new_block(&mut cfg)).collect();
    let escaped = new_block(&mut cfg);
    let out = new_block(&mut cfg);
    let pad = new_block(&mut cfg);

    cfg.add_edge(entry, headers[0], EdgeKind::Fallthrough);
    for index in 0..count {
        if let Some(&inner) = headers.get(index + 1) {
            cfg.add_edge(headers[index], inner, EdgeKind::Fallthrough);
        } else {
            cfg.add_edge(headers[index], escaped, EdgeKind::ConditionalTrue);
            cfg.add_edge(headers[index], latches[index], EdgeKind::ConditionalFalse);
        }
        let leave = if index == 0 { out } else { latches[index - 1] };
        cfg.add_edge(latches[index], headers[index], EdgeKind::ConditionalTrue);
        cfg.add_edge(latches[index], leave, EdgeKind::ConditionalFalse);
    }
    cfg.add_edge(escaped, latches[0], EdgeKind::Jump);

    let mut protected = alloc::collections::BTreeSet::new();
    for index in 1..count {
        protected.insert(headers[index]);
        protected.insert(latches[index]);
    }
    cfg.add_edge(headers[1], pad, EdgeKind::ExceptionUnwind);
    cfg.add_edge(pad, out, EdgeKind::Jump);
    cfg.add_region(Region {
        protected_blocks: protected,
        handlers: alloc::vec![Handler {
            entry: pad,
            body: HandlerBody::known([pad]),
            kind: HandlerKind::Catch,
        }],
        parent: None,
    })
    .unwrap();
    cfg
}

#[test]
fn a_hundred_thousand_nested_endless_loops_each_in_a_try_are_followed_in_linear_time() {
    let report = structure_and_cover(endless_loops_each_in_a_try);
    assert_eq!(report.unstructured_regions, []);
}

#[test]
fn a_hundred_thousand_nested_do_whiles_inside_one_try_stay_linear_and_label_cleanly() {
    let report = structure_and_cover(nested_do_whiles_inside_one_try);
    assert_eq!(report.unstructured_regions, []);
}
