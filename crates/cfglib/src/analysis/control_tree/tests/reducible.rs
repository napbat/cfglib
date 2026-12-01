//! Every reducible graph of up to five blocks structures without a goto.
//!
//! A merge node follows a labeled block that the transfers to it break out
//! of, a block one forward edge enters is code in place, and a back edge is a
//! `continue`, so a reducible graph without exception regions needs no goto
//! (Ramsey, "Beyond Relooper", ICFP 2022, §6). The graphs are every
//! combination of terminators, one per block, whose blocks the entry all
//! reaches; the irreducible ones are checked to run like their graph too.
//!
//! Up to four blocks, every numbering of a graph is checked. Five blocks
//! are checked once per graph: in the numbering a depth-first walk from the
//! entry gives, true arm first, which every graph has exactly one of. Every
//! numbering of five blocks is about fifteen million graphs, minutes of
//! work, which an ignored test runs by hand; one per graph keeps the suite
//! to seconds.

extern crate alloc;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicUsize, Ordering};

use super::exhaustive::{Terminator, for_each_graph, graph, terminators};
use super::invariants::{check, render};
use crate::edge::EdgeKind;
use crate::{ControlTree, DominatorTree, is_reducible};

/// The most blocks a graph has.
const MOST_BLOCKS: usize = 5;

/// How the depth-first walk from the entry of the graph of `picked`, true
/// arm first, numbers its blocks.
#[derive(PartialEq, Eq)]
enum Numbering {
    /// Some block is unreachable.
    Partial,
    /// Every block is reached, in another order than the blocks'.
    Other,
    /// Every block is reached, in the order of the blocks.
    Preorder,
}

fn numbering(picked: &[Terminator]) -> Numbering {
    let mut reached = 0_u32;
    let mut next = 0;
    let mut in_order = true;
    let mut pending = vec![0_usize];
    while let Some(block) = pending.pop() {
        if reached & (1 << block) != 0 {
            continue;
        }
        reached |= 1 << block;
        in_order &= block == next;
        next += 1;
        match picked[block] {
            Terminator::Exit => {}
            Terminator::One(target, _) => pending.push(target),
            Terminator::Branch(on_true, on_false) => pending.extend([on_false, on_true]),
            Terminator::Switch { .. } => unreachable!("the graphs here have no switch"),
        }
    }
    if next < picked.len() {
        Numbering::Partial
    } else if in_order {
        Numbering::Preorder
    } else {
        Numbering::Other
    }
}

/// Structure the graph of `picked` and check it: no goto when it is
/// reducible, and the invariants of every tree, which run it like its graph.
/// Returns whether the graph is reducible.
fn check_graph(picked: &[Terminator]) -> bool {
    let cfg = graph(picked, &vec![1; picked.len()]);
    let tree = ControlTree::compute(&cfg);
    let report = tree.report();
    let context = alloc::format!("{picked:?}");
    check(&cfg, &tree, report, &context);
    let reducible = is_reducible(&cfg, &DominatorTree::compute(&cfg));
    assert!(
        !reducible || report.is_fully_structured(),
        "a goto in reducible {context}\n{}\n{report:?}",
        render(&tree)
    );
    reducible
}

/// Check every graph of `count` blocks whose entry reaches every block, in
/// every numbering or once per graph. Returns how many were reducible.
fn check_every_graph(count: usize, every_numbering: bool) -> usize {
    let all = terminators(count, &[EdgeKind::Fallthrough, EdgeKind::Jump], false);
    let next_first = AtomicUsize::new(0);
    let found = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, core::num::NonZero::get);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                let mut picked = Vec::with_capacity(count);
                loop {
                    let first = next_first.fetch_add(1, Ordering::Relaxed);
                    let Some(&entry) = all.get(first) else {
                        break;
                    };
                    for_each_graph(count - 1, &all, |rest| {
                        picked.clear();
                        picked.push(entry);
                        picked.extend_from_slice(rest);
                        let checked = match numbering(&picked) {
                            Numbering::Partial => false,
                            Numbering::Other => every_numbering,
                            Numbering::Preorder => true,
                        };
                        if !checked {
                            return;
                        }
                        if check_graph(&picked) {
                            found.fetch_add(1, Ordering::Relaxed);
                        }
                    });
                }
            });
        }
    });
    found.into_inner()
}

#[test]
fn every_reducible_graph_of_up_to_five_blocks_structures_without_a_goto() {
    let reducible: Vec<usize> = (1..=MOST_BLOCKS)
        .map(|count| check_every_graph(count, count < MOST_BLOCKS))
        .collect();
    // Each size has reducible graphs: the enumeration is not vacuous.
    assert!(reducible.iter().all(|&found| found > 0), "{reducible:?}");
}

/// Every numbering of every graph of five blocks, which takes minutes:
/// `cargo test --release -p cfglib --lib every_numbering -- --ignored`.
#[test]
#[ignore = "minutes of work; run by hand when the structure changes"]
fn every_numbering_of_every_reducible_graph_of_five_blocks_structures_without_a_goto() {
    assert!(check_every_graph(MOST_BLOCKS, true) > 0);
}
