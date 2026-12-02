//! Every small control-flow graph against the invariants of a control tree.
//!
//! The graphs are every combination of terminators, one per block, over up to
//! four blocks. The structure each yields is free to differ, but the tree
//! must cover the instructions of every reachable block exactly once, name
//! a goto only where the report does, and be the same tree whether a block
//! is emptied by the caller or really empty.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;

use super::invariants::check;
use crate::ControlTree;
use crate::block::BlockId;
use crate::cfg::Cfg;
use crate::edge::EdgeKind;
use crate::test_util::{DfInst, df_ff};

/// How one block ends.
#[derive(Clone, Copy, Debug)]
pub(super) enum Terminator {
    Exit,
    One(usize, EdgeKind),
    Branch(usize, usize),
    Switch { cases: u32, default: Option<usize> },
}

impl Terminator {
    fn edges(self, count: usize) -> Vec<(usize, EdgeKind)> {
        match self {
            Self::Exit => Vec::new(),
            Self::One(target, kind) => vec![(target, kind)],
            Self::Branch(on_true, on_false) => vec![
                (on_true, EdgeKind::ConditionalTrue),
                (on_false, EdgeKind::ConditionalFalse),
            ],
            Self::Switch { cases, default } => (0..count)
                .filter(|target| cases & (1 << target) != 0)
                .map(|target| (target, EdgeKind::SwitchCase))
                .chain(default.map(|target| (target, EdgeKind::Fallthrough)))
                .collect(),
        }
    }
}

/// Every terminator over `count` blocks, switches included on request.
pub(super) fn terminators(count: usize, kinds: &[EdgeKind], switches: bool) -> Vec<Terminator> {
    let mut all = vec![Terminator::Exit];
    for target in 0..count {
        all.extend(kinds.iter().map(|&kind| Terminator::One(target, kind)));
    }
    for on_true in 0..count {
        for on_false in 0..count {
            all.push(Terminator::Branch(on_true, on_false));
        }
    }
    if switches {
        for cases in 1..(1_u32 << count) {
            all.push(Terminator::Switch {
                cases,
                default: None,
            });
            all.extend((0..count).map(|target| Terminator::Switch {
                cases,
                default: Some(target),
            }));
        }
    }
    all
}

/// The graph of `terminators`, block `b` holding `instructions[b]` instructions.
pub(super) fn graph(terminators: &[Terminator], instructions: &[usize]) -> Cfg<DfInst> {
    let count = terminators.len();
    let mut cfg: Cfg<DfInst> = Cfg::new();
    let mut blocks = vec![cfg.entry()];
    blocks.extend((1..count).map(|_| cfg.new_block()));
    for (block, &length) in instructions.iter().enumerate() {
        for _ in 0..length {
            cfg.block_mut(blocks[block]).push(df_ff("i"));
        }
    }
    for (block, terminator) in terminators.iter().enumerate() {
        for (target, kind) in terminator.edges(count) {
            cfg.add_edge(blocks[block], blocks[target], kind);
        }
    }
    cfg
}

/// Call `visit` with every assignment of a terminator to each of `count`
/// blocks.
pub(super) fn for_each_graph(
    count: usize,
    terminators: &[Terminator],
    mut visit: impl FnMut(&[Terminator]),
) {
    let mut choice = vec![0_usize; count];
    loop {
        let picked: Vec<Terminator> = choice.iter().map(|&i| terminators[i]).collect();
        visit(&picked);
        let mut digit = 0;
        while digit < count {
            choice[digit] += 1;
            if choice[digit] < terminators.len() {
                break;
            }
            choice[digit] = 0;
            digit += 1;
        }
        if digit == count {
            return;
        }
    }
}

const ONE_SUCCESSOR: [EdgeKind; 4] = [
    EdgeKind::Fallthrough,
    EdgeKind::Unconditional,
    EdgeKind::Jump,
    EdgeKind::Back,
];

#[test]
fn every_graph_of_up_to_three_blocks_is_covered_exactly_once() {
    for count in 1..=3 {
        let all = terminators(count, &ONE_SUCCESSOR, true);
        for_each_graph(count, &all, |picked| {
            let cfg = graph(picked, &vec![1; count]);
            let tree = ControlTree::compute(&cfg);
            let report = tree.report();
            check(&cfg, &tree, report, &alloc::format!("{picked:?}"));
        });
    }
}

/// Check every `stride`-th graph of four blocks that end in a jump, a
/// fallthrough, a branch or an exit, in the order of `for_each_graph`.
fn check_graphs_of_four_blocks(stride: usize) {
    let all = terminators(4, &[EdgeKind::Fallthrough, EdgeKind::Jump], false);
    let mut index = 0_usize;
    for_each_graph(4, &all, |picked| {
        let sampled = index.is_multiple_of(stride);
        index += 1;
        if !sampled {
            return;
        }
        let cfg = graph(picked, &[1; 4]);
        let tree = ControlTree::compute(&cfg);
        let report = tree.report();
        check(&cfg, &tree, report, &alloc::format!("{picked:?}"));
    });
}

#[test]
fn every_seventh_graph_of_four_blocks_is_covered_exactly_once() {
    // A deterministic seventh of the full sweep below, which takes about
    // 25 s. The 25 terminators are coprime to 7, so the sample takes every
    // terminator in every block.
    check_graphs_of_four_blocks(7);
}

#[test]
#[ignore = "slow sweep (about 25 s); the default run checks every seventh graph"]
fn every_graph_of_four_blocks_is_covered_exactly_once() {
    check_graphs_of_four_blocks(1);
}

/// Call `visit` with every instruction count in `0..=most` for each of `count`
/// blocks.
fn for_each_length(count: usize, most: usize, mut visit: impl FnMut(&[usize])) {
    let mut lengths = vec![0_usize; count];
    loop {
        visit(&lengths);
        let mut digit = 0;
        while digit < count && lengths[digit] == most {
            lengths[digit] = 0;
            digit += 1;
        }
        if digit == count {
            return;
        }
        lengths[digit] += 1;
    }
}

#[test]
fn blocks_without_instructions_are_covered_too() {
    // Two blocks take every terminator and zero to two instructions; three
    // blocks take jumps, branches, and zero or one instruction.
    for (count, most, kinds, switches) in [
        (1, 2, &ONE_SUCCESSOR[..], true),
        (2, 2, &ONE_SUCCESSOR[..], true),
        (3, 1, &[EdgeKind::Jump][..], false),
    ] {
        let all = terminators(count, kinds, switches);
        for_each_length(count, most, |lengths| {
            for_each_graph(count, &all, |picked| {
                let cfg = graph(picked, lengths);
                let tree = ControlTree::compute(&cfg);
                let report = tree.report();
                check(
                    &cfg,
                    &tree,
                    report,
                    &alloc::format!("{picked:?} with {lengths:?} instructions"),
                );
            });
        });
    }
}

#[test]
fn treating_blocks_as_empty_is_the_same_as_clearing_them() {
    for (count, switches) in [(1, true), (2, true), (3, false)] {
        let all = terminators(count, &[EdgeKind::Fallthrough, EdgeKind::Jump], switches);
        for_each_graph(count, &all, |picked| {
            for emptied in 0..(1_u32 << count) {
                let full = graph(picked, &vec![1; count]);
                let lengths: Vec<usize> = (0..count)
                    .map(|block| usize::from(emptied & (1 << block) == 0))
                    .collect();
                let cleared = graph(picked, &lengths);
                let blocks: Vec<BlockId> = (0..count)
                    .filter(|block| emptied & (1 << block) != 0)
                    .map(BlockId::from_index)
                    .collect();
                assert_eq!(
                    ControlTree::compute_treating_empty(&full, &blocks),
                    ControlTree::compute(&cleared),
                    "{picked:?} with {blocks:?} emptied"
                );
            }
        });
    }
}
