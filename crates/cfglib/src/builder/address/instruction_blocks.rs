//! The block of each instruction address of an address-built graph.

extern crate alloc;

use alloc::vec::Vec;
use core::iter::{Copied, Zip};
use core::ops::Index;
use core::slice;

use crate::block::BlockId;

/// The block that holds each instruction of an
/// [`AddressGraph`](super::AddressGraph), by instruction start address.
///
/// The build reads the instructions in strictly increasing address order, so
/// the table keeps the addresses as one sorted list and the blocks as a
/// parallel list: it costs no allocation beyond those two lists, and a lookup
/// is a binary search.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstructionBlocks<A> {
    /// The instruction start addresses, strictly increasing.
    addresses: Vec<A>,
    /// The block of the instruction at the same position of `addresses`.
    blocks: Vec<BlockId>,
}

impl<A> Default for InstructionBlocks<A> {
    fn default() -> Self {
        Self {
            addresses: Vec::new(),
            blocks: Vec::new(),
        }
    }
}

impl<A: Ord + Copy> InstructionBlocks<A> {
    /// The table of `addresses`, strictly increasing, and the block of each.
    pub(super) fn new(addresses: Vec<A>, blocks: Vec<BlockId>) -> Self {
        debug_assert_eq!(
            addresses.len(),
            blocks.len(),
            "every instruction address has one block"
        );
        debug_assert!(
            addresses.is_sorted_by(|earlier, later| earlier < later),
            "instruction addresses are strictly increasing"
        );
        Self { addresses, blocks }
    }

    /// The block of the instruction that starts at `address`, or `None` when
    /// no instruction starts there.
    #[must_use]
    pub fn get(&self, address: A) -> Option<BlockId> {
        self.addresses
            .binary_search(&address)
            .ok()
            .map(|position| self.blocks[position])
    }

    /// Sets the block of the instruction at `address`, and returns the block
    /// that it replaced.
    ///
    /// A caller that splits a block moves the instructions after the split
    /// point to the new block. An address that starts no instruction yet is
    /// added in address order and returns `None`.
    pub fn insert(&mut self, address: A, block: BlockId) -> Option<BlockId> {
        match self.addresses.binary_search(&address) {
            Ok(position) => Some(core::mem::replace(&mut self.blocks[position], block)),
            Err(position) => {
                self.addresses.insert(position, address);
                self.blocks.insert(position, block);
                None
            }
        }
    }

    /// The number of instruction addresses.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.addresses.len()
    }

    /// Whether the table holds no instruction.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.addresses.is_empty()
    }

    /// The instruction start addresses, in increasing order.
    #[must_use]
    pub fn addresses(&self) -> &[A] {
        &self.addresses
    }

    /// Each instruction address and its block, in increasing address order.
    pub fn iter(&self) -> InstructionBlocksIter<'_, A> {
        self.addresses
            .iter()
            .copied()
            .zip(self.blocks.iter().copied())
    }
}

/// The iterator of [`InstructionBlocks::iter`].
pub type InstructionBlocksIter<'a, A> =
    Zip<Copied<slice::Iter<'a, A>>, Copied<slice::Iter<'a, BlockId>>>;

impl<'a, A: Ord + Copy> IntoIterator for &'a InstructionBlocks<A> {
    type Item = (A, BlockId);
    type IntoIter = InstructionBlocksIter<'a, A>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<A: Ord + Copy> Index<&A> for InstructionBlocks<A> {
    type Output = BlockId;

    /// The block of the instruction at the address.
    ///
    /// # Panics
    ///
    /// Panics when no instruction starts at the address.
    fn index(&self, address: &A) -> &BlockId {
        let position = self
            .addresses
            .binary_search(address)
            .unwrap_or_else(|_| panic!("no instruction starts at the address"));
        &self.blocks[position]
    }
}
