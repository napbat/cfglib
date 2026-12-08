extern crate alloc;
extern crate std;

use alloc::vec;
use alloc::vec::Vec;

use super::*;
use crate::edge::EdgeKind;
use crate::graph::store::NodeOrder;

/// A small deterministic generator, so a failure replays.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from(self.0 >> 33).unwrap() % bound
    }
}

fn assert_matches(cfg: &Cfg<u32>, blocks: &[BlockId], model: &[Vec<u32>]) {
    for (&block, expected) in blocks.iter().zip(model) {
        assert_eq!(
            cfg.block(block).instructions(),
            expected.as_slice(),
            "{block}"
        );
    }
}

/// Every edit, at every place in the one list, leaves each block holding
/// exactly what a list per block would hold.
#[test]
fn interleaved_edits_keep_every_block_as_a_list_per_block_would() {
    let mut random = Lcg(7);
    let mut cfg = Cfg::<u32>::new();
    let mut blocks = vec![cfg.entry()];
    let mut model: Vec<Vec<u32>> = vec![Vec::new()];
    let mut next = 0u32;
    for _ in 0..4000 {
        let which = random.below(blocks.len());
        let (block, len) = (blocks[which], model[which].len());
        match random.below(11) {
            0 => {
                blocks.push(cfg.new_block());
                model.push(Vec::new());
            }
            1 | 2 => {
                cfg.block_mut(block).push(next);
                model[which].push(next);
                next += 1;
            }
            3 => {
                let at = random.below(len + 1);
                cfg.block_mut(block).insert(at, next);
                model[which].insert(at, next);
                next += 1;
            }
            4 => {
                cfg.block_mut(block).extend([next, next + 1, next + 2]);
                model[which].extend([next, next + 1, next + 2]);
                next += 3;
            }
            5 if len > 0 => {
                let at = random.below(len);
                assert_eq!(cfg.block_mut(block).remove(at), model[which].remove(at));
            }
            6 => {
                let keep = random.below(len + 1);
                cfg.block_mut(block).truncate(keep);
                model[which].truncate(keep);
            }
            7 => {
                cfg.block_mut(block).retain(|value| value % 3 != 0);
                model[which].retain(|value| value % 3 != 0);
            }
            8 => {
                let other = random.below(blocks.len());
                cfg.move_instructions(blocks[other], block);
                if other != which {
                    let moved = core::mem::take(&mut model[other]);
                    model[which].extend(moved);
                }
            }
            9 => {
                let at = random.below(len + 1);
                let tail = cfg.split_block(block, at, EdgeKind::Fallthrough);
                blocks.push(tail);
                let rest = model[which].split_off(at);
                model.push(rest);
            }
            _ => {
                let other = random.below(blocks.len());
                cfg.clone_instructions(blocks[other], block);
                let copied = model[other].clone();
                model[which].extend(copied);
            }
        }
        assert_matches(&cfg, &blocks, &model);
    }
}

/// Compaction drops the instructions of removed blocks and keeps those of
/// the survivors, wherever in the list either sat.
#[test]
fn compaction_keeps_the_survivors_instructions() {
    let mut cfg = Cfg::<u32>::new();
    let blocks: Vec<BlockId> = (0..6).map(|_| cfg.new_block()).collect();
    for round in 0..3 {
        for (index, &block) in blocks.iter().enumerate().rev() {
            cfg.block_mut(block)
                .push(u32::try_from(index * 10 + round).unwrap());
        }
    }
    cfg.block_mut(cfg.entry()).push(99);
    for &removed in &[blocks[1], blocks[4]] {
        let before = cfg.block(removed).instructions().to_vec();
        assert!(cfg.remove_block(removed));
        assert_eq!(
            cfg.block(removed).instructions(),
            before,
            "readable until compaction"
        );
    }
    let renumbering = cfg.compact(NodeOrder::Insertion);
    for (index, &block) in blocks.iter().enumerate() {
        let Some(block) = renumbering.node(block) else {
            continue;
        };
        let expected: Vec<u32> = (0..3)
            .map(|round| u32::try_from(index * 10 + round).unwrap())
            .collect();
        assert_eq!(cfg.block(block).instructions(), expected);
    }
    assert_eq!(cfg.block(cfg.entry()).instructions(), [99]);
    cfg.block_mut(cfg.entry()).insert(0, 98);
    assert_eq!(cfg.block(cfg.entry()).instructions(), [98, 99]);
}

/// Equality compares what each block holds, not where in the one list the
/// blocks were filled.
#[test]
fn graphs_filled_in_different_orders_are_equal() {
    let build = |first_entry: bool| {
        let mut cfg = Cfg::<u32>::new();
        let tail = cfg.new_block();
        cfg.add_edge(cfg.entry(), tail, EdgeKind::Fallthrough);
        if first_entry {
            cfg.block_mut(cfg.entry()).extend([1, 2]);
            cfg.block_mut(tail).push(3);
        } else {
            cfg.block_mut(tail).push(3);
            cfg.block_mut(cfg.entry()).extend([1, 2]);
        }
        cfg
    };
    assert_eq!(build(true), build(false));
    let mut other = build(true);
    other.block_mut(other.entry()).push(4);
    assert_ne!(build(true), other);
}

#[cfg(feature = "serde")]
#[test]
fn a_graph_filled_out_of_order_round_trips() {
    let mut cfg = Cfg::<u32>::new();
    let middle = cfg.new_block();
    let last = cfg.new_block();
    cfg.add_edge(cfg.entry(), middle, EdgeKind::Fallthrough);
    cfg.add_edge(middle, last, EdgeKind::Fallthrough);
    cfg.block_mut(last).extend([5, 6]);
    cfg.block_mut(middle).push(3);
    cfg.block_mut(cfg.entry()).push(1);
    cfg.block_mut(middle).insert(0, 2);
    cfg.block_mut(middle).set_label("middle");
    let text = serde_json::to_string(&cfg).unwrap();
    let decoded: Cfg<u32> = serde_json::from_str(&text).unwrap();
    assert_eq!(decoded, cfg);
    assert_eq!(decoded.block(middle).instructions(), [2, 3]);
    assert_eq!(decoded.block(middle).label(), Some("middle"));
}
