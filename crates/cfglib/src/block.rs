//! Basic block — a contiguous sequence of instructions with a single
//! entry point and a single exit point.

extern crate alloc;
use alloc::string::String;

use crate::graph::store::{Id, IdTag};

/// Tag marking an identity that addresses a basic block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockTag;

impl IdTag for BlockTag {
    const PREFIX: &'static str = "bb";
}

/// Opaque identifier for a basic block within a [`Cfg`](crate::Cfg).
///
/// A block identity is its slot in the CFG's store. Slots are never reused,
/// so an identity stays valid until [`Cfg::compact`](crate::Cfg::compact)
/// renumbers the graph and reports the change as a
/// [`Renumbering`](crate::Renumbering).
pub type BlockId = Id<BlockTag>;

/// A borrowed basic block: its linear sequence of instructions and its
/// label.
///
/// A [`Cfg`](crate::Cfg) keeps the instructions of all its blocks in one
/// list, and a block is a range of that list, so
/// [`Cfg::block`](crate::Cfg::block) returns this view by value rather than a
/// reference to a stored block. The block does not carry its own identity:
/// that is the slot the CFG minted it in, which
/// [`Cfg::block_ids`](crate::Cfg::block_ids) yields. Edit a block through
/// [`Cfg::block_mut`](crate::Cfg::block_mut).
///
/// Predication (ARM IT blocks, GPU wave predication, CMOV sequences) is not
/// block state: a guard belongs to the instruction payload.
#[derive(Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct BasicBlock<'a, I> {
    /// Instructions in program order.
    instructions: &'a [I],
    /// Optional human-readable label (e.g. from a `label` instruction).
    label: Option<&'a str>,
}

impl<I> Clone for BasicBlock<'_, I> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<I> Copy for BasicBlock<'_, I> {}

impl<'a, I> BasicBlock<'a, I> {
    /// The block of `instructions` with `label`.
    pub(crate) const fn new(instructions: &'a [I], label: Option<&'a str>) -> Self {
        Self {
            instructions,
            label,
        }
    }

    /// The instructions inside this block.
    #[inline]
    #[must_use]
    pub const fn instructions(self) -> &'a [I] {
        self.instructions
    }

    /// Optional label for this block.
    #[inline]
    #[must_use]
    pub const fn label(self) -> Option<&'a str> {
        self.label
    }

    /// The number of instructions in the block.
    #[inline]
    #[must_use]
    pub const fn len(self) -> usize {
        self.instructions.len()
    }

    /// Returns `true` if the block contains no instructions.
    #[inline]
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.instructions.is_empty()
    }
}

/// The node payload of a block in the store of a [`Cfg`](crate::Cfg): the
/// range of the CFG's instruction list that the block holds, and its label.
///
/// The ranges of two blocks never overlap, a removed block's range included
/// until compaction reclaims it. The start of an empty block means nothing:
/// the instruction list is never indexed through it, and edits do not keep
/// it current.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct BlockSlot {
    /// Index of the first instruction in the CFG's instruction list.
    pub(crate) start: usize,
    /// Number of instructions.
    pub(crate) len: usize,
    /// Optional human-readable label.
    pub(crate) label: Option<String>,
}

impl BlockSlot {
    /// An empty block without a label.
    pub(crate) const fn new() -> Self {
        Self {
            start: 0,
            len: 0,
            label: None,
        }
    }

    /// The block's range of the instruction list; empty for an empty block,
    /// whatever its start.
    pub(crate) const fn range(&self) -> core::ops::Range<usize> {
        if self.len == 0 {
            0..0
        } else {
            self.start..self.start + self.len
        }
    }

    /// One past the last instruction of a non-empty block.
    pub(crate) const fn end(&self) -> usize {
        self.start + self.len
    }
}
