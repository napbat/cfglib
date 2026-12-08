//! The one instruction list of a [`Cfg`] and the edits of each block's range
//! of it.
//!
//! Every block is a range of `Cfg::instructions`, and the ranges of two
//! blocks never overlap. An edit that grows or shrinks a block in the middle
//! of the list moves the instructions after it and shifts the start of every
//! other block after it; an edit at the end of the list, or to an empty
//! block, moves nothing.

extern crate alloc;

use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use crate::block::{BasicBlock, BlockId};

use super::Cfg;

/// Mutable access to one block of a [`Cfg`]: its instructions and its label.
///
/// [`Cfg::block_mut`] returns it. The instructions of all blocks share one
/// list, so the edits that change a block's length are methods of this
/// handle rather than of a `Vec`: appending to the block that ends the list
/// or to an empty block costs no more than a `Vec` push, and an edit
/// elsewhere moves the instructions after the block.
///
/// # Examples
///
/// ```
/// use cfglib::Cfg;
///
/// let mut cfg = Cfg::<u32>::new();
/// let entry = cfg.entry();
/// let mut block = cfg.block_mut(entry);
/// block.extend([1, 2, 3]);
/// block.retain(|&instruction| instruction != 2);
/// block.instructions_mut()[0] = 10;
/// block.set_label("entry");
/// assert_eq!(cfg.block(entry).instructions(), [10, 3]);
/// assert_eq!(cfg.block(entry).label(), Some("entry"));
/// ```
#[derive(Debug)]
pub struct BasicBlockMut<'a, I, E = ()> {
    cfg: &'a mut Cfg<I, E>,
    id: BlockId,
}

impl<'a, I, E> BasicBlockMut<'a, I, E> {
    /// The handle of block `id`.
    ///
    /// # Panics
    ///
    /// Panics if `id` names no block slot in `cfg`.
    pub(super) fn new(cfg: &'a mut Cfg<I, E>, id: BlockId) -> Self {
        assert!(
            id.index() < cfg.graph.node_bound(),
            "block {id} names no block slot of this CFG"
        );
        Self { cfg, id }
    }

    /// The instructions inside this block.
    #[inline]
    #[must_use]
    pub fn instructions(&self) -> &[I] {
        let range = self.cfg.graph.node(self.id).range();
        &self.cfg.instructions[range]
    }

    /// The instructions inside this block, to edit in place.
    #[inline]
    pub fn instructions_mut(&mut self) -> &mut [I] {
        let range = self.cfg.graph.node(self.id).range();
        &mut self.cfg.instructions[range]
    }

    /// Optional label for this block.
    #[inline]
    #[must_use]
    pub fn label(&self) -> Option<&str> {
        self.cfg.graph.node(self.id).label.as_deref()
    }

    /// Set or replace the block's human-readable label.
    #[inline]
    pub fn set_label(&mut self, label: impl Into<String>) {
        self.cfg.graph.node_mut(self.id).label = Some(label.into());
    }

    /// The number of instructions in the block.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.cfg.graph.node(self.id).len
    }

    /// Returns `true` if the block contains no instructions.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Append an instruction to the end of the block.
    #[inline]
    pub fn push(&mut self, instruction: I) {
        self.cfg
            .insert_instructions(self.id, self.len(), [instruction]);
    }

    /// Append every instruction of `instructions` to the end of the block.
    pub fn extend(&mut self, instructions: impl IntoIterator<Item = I>) {
        self.cfg
            .insert_instructions(self.id, self.len(), instructions);
    }

    /// Append clones of `instructions` to the end of the block.
    pub fn extend_from_slice(&mut self, instructions: &[I])
    where
        I: Clone,
    {
        self.extend(instructions.iter().cloned());
    }

    /// Insert an instruction at `index`, shifting the later instructions of
    /// the block up.
    ///
    /// # Panics
    ///
    /// Panics if `index` exceeds the block's length.
    pub fn insert(&mut self, index: usize, instruction: I) {
        self.cfg.insert_instructions(self.id, index, [instruction]);
    }

    /// Remove and return the instruction at `index`, shifting the later
    /// instructions of the block down.
    ///
    /// # Panics
    ///
    /// Panics if `index` is not below the block's length.
    pub fn remove(&mut self, index: usize) -> I {
        let len = self.len();
        assert!(
            index < len,
            "removal index {index} is not below the block length {len}"
        );
        self.cfg
            .remove_instructions(self.id, index..index + 1, |list, at| list.remove(at))
    }

    /// Keep the first `len` instructions and drop the rest; does nothing
    /// when the block is not longer than `len`.
    pub fn truncate(&mut self, len: usize) {
        let current = self.len();
        if len < current {
            self.cfg
                .remove_instructions(self.id, len..current, |list, at| {
                    list.drain(at..at + (current - len));
                });
        }
    }

    /// Remove every instruction of the block.
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Keep only the instructions for which `keep` returns `true`, in their
    /// order. `keep` sees every instruction once, in order.
    pub fn retain(&mut self, mut keep: impl FnMut(&I) -> bool) {
        let instructions = self.instructions_mut();
        let mut kept = 0;
        for read in 0..instructions.len() {
            if keep(&instructions[read]) {
                instructions.swap(kept, read);
                kept += 1;
            }
        }
        self.truncate(kept);
    }

    /// Replace every instruction of the block with `instructions`.
    pub fn replace(&mut self, instructions: impl IntoIterator<Item = I>) {
        self.clear();
        self.extend(instructions);
    }

    /// The block as a read-only view.
    #[must_use]
    pub fn as_block(&self) -> BasicBlock<'_, I> {
        self.cfg.block(self.id)
    }
}

impl<I, E> Cfg<I, E> {
    /// Move every instruction of `from` to the end of `to`, leaving `from`
    /// empty. Labels stay where they are.
    ///
    /// The instructions move inside the CFG's one instruction list, so the
    /// move allocates nothing; when `from` follows `to` in that list, as a
    /// fallthrough successor built after its predecessor does, nothing moves
    /// at all.
    ///
    /// # Panics
    ///
    /// Panics if either id names no block slot in this CFG.
    ///
    /// # Examples
    ///
    /// ```
    /// use cfglib::Cfg;
    ///
    /// let mut cfg = Cfg::<u32>::new();
    /// let (head, tail) = (cfg.entry(), cfg.new_block());
    /// cfg.block_mut(tail).extend([3, 4]);
    /// cfg.block_mut(head).extend([1, 2]);
    /// cfg.move_instructions(tail, head);
    /// assert_eq!(cfg.block(head).instructions(), [1, 2, 3, 4]);
    /// assert!(cfg.block(tail).is_empty());
    /// ```
    pub fn move_instructions(&mut self, from: BlockId, to: BlockId) {
        let source = self.graph.node(from);
        let (start, len) = (source.start, source.len);
        let target = self.graph.node(to);
        if from == to || len == 0 {
            return;
        }
        if target.len == 0 {
            let target = self.graph.node_mut(to);
            target.start = start;
            target.len = len;
        } else {
            let (target_start, target_end) = (target.start, target.end());
            if start > target_end {
                // [target_end, end) holds the blocks between, then `from`:
                // `from` moves down to `target_end` and the blocks between
                // move up past it.
                self.instructions[target_end..start + len].rotate_right(len);
                self.shift_starts(target_end..start, len, true);
            } else if start + len <= target_start {
                // [start, target_end) holds `from`, the blocks between, then
                // `to`: `from` moves to the end and the rest moves down.
                self.instructions[start..target_end].rotate_left(len);
                self.shift_starts(start + len..target_end, len, false);
            }
            self.graph.node_mut(to).len += len;
        }
        self.graph.node_mut(from).len = 0;
    }

    /// Give the empty block `id` the instructions `range` of the list,
    /// which no other block holds. A builder that makes the list first
    /// assigns its runs this way, so nothing moves.
    pub(crate) fn assign_instructions(&mut self, id: BlockId, range: Range<usize>) {
        debug_assert!(
            range.end <= self.instructions.len(),
            "the range is in the list"
        );
        let slot = self.graph.node_mut(id);
        debug_assert_eq!(slot.len, 0, "only an empty block takes a range");
        slot.start = range.start;
        slot.len = range.len();
    }

    /// Split block `id` at instruction `at`, which the caller checked is at
    /// most its length: the instructions from `at` on become the
    /// instructions of the empty block `tail`. Nothing moves.
    pub(super) fn split_instructions(&mut self, id: BlockId, at: usize, tail: BlockId) {
        let head = self.graph.node_mut(id);
        let len = head.len;
        debug_assert!(at <= len, "split point {at} exceeds the block length {len}");
        let start = head.start + at;
        head.len = at;
        let tail = self.graph.node_mut(tail);
        debug_assert_eq!(tail.len, 0, "a split moves into an empty block");
        tail.start = start;
        tail.len = len - at;
    }

    /// Append clones of the instructions of `from` to the end of `to`.
    ///
    /// The clones are made in place in the CFG's one instruction list, with
    /// no list in between.
    ///
    /// # Panics
    ///
    /// Panics if either id names no block slot in this CFG.
    ///
    /// # Examples
    ///
    /// ```
    /// use cfglib::Cfg;
    ///
    /// let mut cfg = Cfg::<u32>::new();
    /// let copy = cfg.new_block();
    /// cfg.block_mut(cfg.entry()).extend([1, 2]);
    /// cfg.clone_instructions(cfg.entry(), copy);
    /// assert_eq!(cfg.block(copy).instructions(), [1, 2]);
    /// ```
    pub fn clone_instructions(&mut self, from: BlockId, to: BlockId)
    where
        I: Clone,
    {
        let range = self.graph.node(from).range();
        let len = self.graph.node(to).len;
        let old_end = self.instructions.len();
        self.instructions.extend_from_within(range);
        self.place_appended(to, len, old_end);
    }

    /// Insert `instructions` into block `id` before its instruction `index`.
    fn insert_instructions(
        &mut self,
        id: BlockId,
        index: usize,
        instructions: impl IntoIterator<Item = I>,
    ) {
        let len = self.graph.node(id).len;
        assert!(
            index <= len,
            "insertion index {index} exceeds the block length {len}"
        );
        let old_end = self.instructions.len();
        self.instructions.extend(instructions);
        self.place_appended(id, index, old_end);
    }

    /// Move the instructions appended to the list after `old_end` into
    /// block `id` before its instruction `index`.
    fn place_appended(&mut self, id: BlockId, index: usize, old_end: usize) {
        let added = self.instructions.len() - old_end;
        if added == 0 {
            return;
        }
        let slot = self.graph.node_mut(id);
        let start = slot.start;
        if slot.len == 0 {
            slot.start = old_end;
        } else {
            let at = start + index;
            if at != old_end {
                self.instructions[at..].rotate_right(added);
                // An insertion at the front of the block finds the block
                // itself starting at `at`; it keeps that start.
                self.shift_starts(at..old_end, added, true);
                self.graph.node_mut(id).start = start;
            }
        }
        self.graph.node_mut(id).len += added;
    }

    /// Remove the instructions `range` of block `id` with `remove`, which
    /// receives the list and the position of the first of them, and close
    /// the gap.
    fn remove_instructions<R>(
        &mut self,
        id: BlockId,
        range: Range<usize>,
        remove: impl FnOnce(&mut Vec<I>, usize) -> R,
    ) -> R {
        let slot = self.graph.node_mut(id);
        let at = slot.start + range.start;
        let count = range.len();
        slot.len -= count;
        let old_end = self.instructions.len();
        let removed = remove(&mut self.instructions, at);
        if at + count != old_end {
            self.shift_starts(at + count..old_end, count, false);
        }
        removed
    }

    /// Move by `by` the start of every non-empty block, removed blocks
    /// included, that starts in `starts`, up or down.
    fn shift_starts(&mut self, starts: Range<usize>, by: usize, up: bool) {
        for slot in self.graph.slots_mut() {
            if slot.len != 0 && starts.contains(&slot.start) {
                if up {
                    slot.start += by;
                } else {
                    slot.start -= by;
                }
            }
        }
    }

    /// Drop the instructions of the removed blocks, which compaction is
    /// about to forget, and close the gaps they leave.
    pub(super) fn reclaim_removed_instructions(&mut self) {
        let mut removed: Vec<Range<usize>> = (0..self.graph.node_bound())
            .map(BlockId::from_index)
            .filter(|&id| !self.graph.contains_node(id))
            .map(|id| self.graph.node(id).range())
            .filter(|range| !range.is_empty())
            .collect();
        if removed.is_empty() {
            return;
        }
        removed.sort_unstable_by_key(|range| range.start);
        let mut position = 0;
        let mut next = 0;
        self.instructions.retain(|_| {
            let here = position;
            position += 1;
            while removed.get(next).is_some_and(|range| range.end <= here) {
                next += 1;
            }
            removed.get(next).is_none_or(|range| range.start > here)
        });
        // Each range's end now counts the instructions removed up to it.
        let mut total = 0;
        for range in &mut removed {
            total += range.len();
            range.end = total;
        }
        for slot in self.graph.slots_mut() {
            if slot.len != 0 {
                let before = removed.partition_point(|range| range.start < slot.start);
                if before != 0 {
                    slot.start -= removed[before - 1].end;
                }
            }
        }
    }
}

/// Two CFGs are equal when their stores, entries and exception metadata
/// are, each block compared by its instructions and label wherever its
/// instructions sit in the instruction list.
impl<I: PartialEq, E: PartialEq> PartialEq for Cfg<I, E> {
    fn eq(&self, other: &Self) -> bool {
        self.entry == other.entry
            && self.regions == other.regions
            && self.cleanups == other.cleanups
            && self.graph.eq_by_nodes(&other.graph, |ours, theirs| {
                ours.label == theirs.label
                    && self.instructions[ours.range()] == other.instructions[theirs.range()]
            })
    }
}

impl<I: Eq, E: Eq> Eq for Cfg<I, E> {}

#[cfg(test)]
mod tests;
