//! Built-once key tables whose value runs all live in one array.
//!
//! Three shapes over one representation: a key column beside the
//! compressed-sparse-row columns that hold every key's values end to end.
//! [`Fanout`] keys those runs by a sparse ordered key, [`DenseFanout`] by an
//! index into a dense `0..bound` key space, and [`SortedMap`] is the
//! degenerate case in which a key owns one value rather than a run — the same
//! sorted key column, so it is documented, built, and tested beside them
//! rather than in a second module that would repeat the story.
//!
//! # Why this lives beside the store
//!
//! This is [`Graph`](crate::Graph)'s compressed base with the edges taken out
//! of it. A store's outgoing adjacency *is* a dense fan-out — a node index to
//! a run of edge identities in one flat array — and the sparse form is that
//! same table for keys that do not fill a dense space: a symbol to the sites
//! that reference it, a scope to the rows declared in it, a file to its flow
//! sites. Those tables get hand-rolled per consumer, once per index, which is
//! what this module exists to stop; keeping them next to the store that
//! already owns the shape says what they are, where a utility module named for
//! nothing in particular would not.
//!
//! # Built once, then read
//!
//! Every table here is constructed from all of its pairs at once and is
//! read-only afterwards. That is what buys the representation: exact-sized
//! columns, no per-key allocation, a binary search or a direct index instead
//! of a tree walk, and ascending iteration straight down an array. A table
//! that must keep accepting insertions wants a
//! [`BTreeMap`](alloc::collections::BTreeMap); one built from what an
//! analysis just recorded wants this.
//!
//! # Capacity
//!
//! Run bounds are `u32`, so one table holds at most `u32::MAX` values. That is
//! the dense-space contract [`Graph`](crate::Graph) states for its slots, and
//! it is enforced the same way: a panic while building, never a silent
//! truncation.
//!
//! # Why the store's base is still its own
//!
//! [`Graph`](crate::Graph) keeps its four adjacency columns rather than two
//! [`DenseFanout`]s. Its base run is only half of an adjacency answer — a walk
//! continues into the delta chain and a redirected endpoint replaces the run
//! wholesale — so the columns are read by a cursor holding delta and
//! relocation state, not through [`DenseFanout::get`]. Folding them into
//! tables would also change the serialized shape of a public type under the
//! `serde` feature, and the two disagree about the empty table: a fan-out has
//! one canonical empty form, while a store distinguishes a fresh base from a
//! compacted empty one and derives `PartialEq` over that difference. Neither
//! is a behavior-preserving refactor, so the store keeps its own columns and
//! fills them with the counting sort that builds a [`DenseFanout`].

extern crate alloc;

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::borrow::Borrow;
use core::marker::PhantomData;

use crate::graph::view::DenseId;
use crate::identity::word;

/// Reject a key outside a dense table's `0..bound` key space.
///
/// Kept out of line so the read it guards stays small enough to inline.
#[cold]
#[inline(never)]
fn key_outside(bound: usize) -> ! {
    panic!("dense fan-out key is outside 0..{bound}")
}

/// A sparse ordered key to its run of values, every run in one array.
///
/// The table costs three allocations no matter how many keys it holds, which
/// is the point: a per-key `Vec` pays an allocation, a pointer, and a capacity
/// word for every key, and a reverse index over a workspace has millions of
/// them.
///
/// Every key owns at least one value, so [`contains_key`](Self::contains_key)
/// and a non-empty [`get`](Self::get) mean the same thing. Keys are stored
/// once and never copied, so a key may be a `String` or any other owned
/// identity, and it is read back through any borrowed form of itself.
///
/// # Examples
///
/// ```
/// use cfglib::Fanout;
///
/// // Pairs arrive in any order; duplicates of one pair collapse.
/// let sites = Fanout::from_pairs(vec![("write", 4), ("read", 1), ("read", 1), ("read", 7)]);
///
/// assert_eq!(sites.get(&"read"), [1, 7]);
/// assert_eq!(sites.get(&"write"), [4]);
/// assert!(sites.get(&"call").is_empty());
/// assert_eq!(sites.len(), 2);
/// assert_eq!(sites.value_count(), 3);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fanout<K, V> {
    /// The distinct keys, ascending.
    keys: Box<[K]>,
    /// Run bounds into `values`: empty when there are no keys, and
    /// `keys.len() + 1` ascending offsets otherwise, so key `index` owns
    /// `offsets[index]..offsets[index + 1]`.
    offsets: Box<[u32]>,
    /// Every key's values, the runs in ascending key order.
    values: Box<[V]>,
}

impl<K, V> Fanout<K, V> {
    /// The number of distinct keys.
    #[must_use]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    /// Whether the table holds no keys.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The number of values across every run.
    #[must_use]
    pub fn value_count(&self) -> usize {
        self.values.len()
    }

    /// Every key, ascending.
    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.keys.iter()
    }

    /// Every key with its run, ascending by key.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &[V])> {
        self.keys
            .iter()
            .enumerate()
            .map(|(index, key)| (key, self.run(index)))
    }

    /// The run owned by the key at `index`.
    fn run(&self, index: usize) -> &[V] {
        let start = self.offsets[index] as usize;
        let end = self.offsets[index + 1] as usize;
        &self.values[start..end]
    }
}

impl<K: Ord, V> Fanout<K, V> {
    /// Builds the table from grouped values, keeping each group's order.
    ///
    /// Groups may arrive in any key order and a key may be grouped more than
    /// once; the sort is stable and repeated keys concatenate, so a key's run
    /// is every value given for it in the order it was given. A group with no
    /// values contributes no key.
    ///
    /// This is the sparse reading of grouped data: the key travels with its
    /// group because the key space is not dense.
    /// [`DenseFanout::from_grouped`] is the dense one — the groups are
    /// positional, one per key of a `0..bound` space in key order, and a key
    /// with no values keeps its place as an empty run.
    ///
    /// # Panics
    ///
    /// Panics when the groups hold more than `u32::MAX` values in total.
    #[must_use]
    pub fn from_grouped<G>(groups: impl IntoIterator<Item = (K, G)>) -> Self
    where
        G: IntoIterator<Item = V>,
    {
        // Each group is materialized so the sort moves whole runs rather than
        // individual values; the group vectors are consumed as the columns are
        // filled and none of them outlives the build.
        let mut grouped: Vec<(K, Vec<V>)> = groups
            .into_iter()
            .map(|(key, values)| (key, values.into_iter().collect()))
            .collect();
        grouped.sort_by(|left, right| left.0.cmp(&right.0));

        let value_count = grouped.iter().map(|(_, values)| values.len()).sum();
        let mut columns = Columns::with_capacity(grouped.len(), value_count);
        for (key, values) in grouped {
            if values.is_empty() {
                continue;
            }
            columns.open(key);
            columns.values.extend(values);
        }
        columns.finish()
    }

    /// The values recorded for `key`, or an empty slice when it is absent.
    ///
    /// `key` may be given in any borrowed form of the table's key type, the
    /// way a [`BTreeMap`](alloc::collections::BTreeMap) is queried: a
    /// `Fanout<String, _>` reads with a `&str` and a `Fanout<PathBuf, _>` with
    /// a `&Path`, so a caller that owns its keys need not build one to ask a
    /// question. The borrowed form orders keys the same way the owned one
    /// does, which is what [`Borrow`] already promises.
    #[must_use]
    pub fn get<Q>(&self, key: &Q) -> &[V]
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.search(key).map_or(&[][..], |index| self.run(index))
    }

    /// Whether the table holds a run for `key`.
    ///
    /// Takes a borrowed key on the same terms as [`get`](Self::get).
    #[must_use]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.search(key).is_ok()
    }

    /// Where `key` sits in the key column, or `Err` when it is absent.
    fn search<Q>(&self, key: &Q) -> Result<usize, usize>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.keys.binary_search_by(|probe| probe.borrow().cmp(key))
    }
}

impl<K: Ord, V: Ord> Fanout<K, V> {
    /// Builds the table from pairs in any order.
    ///
    /// Each run ends up ascending and deduplicated: repeated `(key, value)`
    /// pairs collapse to one value, which is what a table built from what an
    /// analysis observed usually wants. Use
    /// [`from_grouped`](Self::from_grouped) to keep a run's own order and its
    /// repetitions.
    ///
    /// # Panics
    ///
    /// Panics when `pairs` holds more than `u32::MAX` distinct pairs.
    #[must_use]
    pub fn from_pairs(mut pairs: Vec<(K, V)>) -> Self {
        pairs.sort_unstable();
        pairs.dedup();

        let mut columns = Columns::with_capacity(0, pairs.len());
        for (key, value) in pairs {
            columns.open(key);
            columns.values.push(value);
        }
        columns.finish()
    }
}

impl<K, V> Default for Fanout<K, V> {
    /// The empty table, which allocates nothing.
    fn default() -> Self {
        Self {
            keys: Box::default(),
            offsets: Box::default(),
            values: Box::default(),
        }
    }
}

/// [`Fanout`]'s columns under construction, keys opened in ascending order.
struct Columns<K, V> {
    keys: Vec<K>,
    offsets: Vec<u32>,
    values: Vec<V>,
}

impl<K: PartialEq, V> Columns<K, V> {
    fn with_capacity(keys: usize, values: usize) -> Self {
        Self {
            keys: Vec::with_capacity(keys),
            offsets: Vec::with_capacity(keys + 1),
            values: Vec::with_capacity(values),
        }
    }

    /// Starts `key`'s run at the current end of the value column, or leaves
    /// the open run alone when the same key repeats.
    fn open(&mut self, key: K) {
        if self.keys.last() == Some(&key) {
            return;
        }
        self.offsets.push(word(self.values.len()));
        self.keys.push(key);
    }

    /// Closes the last run and freezes the columns to their exact sizes.
    fn finish(mut self) -> Fanout<K, V> {
        if !self.keys.is_empty() {
            self.offsets.push(word(self.values.len()));
        }
        Fanout {
            keys: self.keys.into_boxed_slice(),
            offsets: self.offsets.into_boxed_slice(),
            values: self.values.into_boxed_slice(),
        }
    }
}

/// A dense `0..bound` key space to runs of values: the compressed-sparse-row
/// form of a [`Fanout`].
///
/// Lookup is an array index rather than a search, which is what a key space
/// that is already dense — node identities, file indices, scope indices —
/// should cost. Keys with no values are part of the table: they own an empty
/// run, and [`iter`](Self::iter) yields them, exactly as
/// [`Graph::node_ids`](crate::Graph::node_ids) yields a node with no edges.
///
/// `K` is any [`DenseId`], so a tagged store identity keys the table directly
/// and the index conversion stays where the identity is defined:
/// `DenseFanout<RefLoc, Id<SymbolTag>>` is a symbol's references, and the
/// default `usize` covers a plain dense index.
///
/// # Examples
///
/// ```
/// use cfglib::DenseFanout;
///
/// // Per-key order is arrival order: key 2 recorded "c" before "b".
/// let rows = DenseFanout::from_pairs(3, [(2usize, "c"), (0, "a"), (2, "b")]);
///
/// assert_eq!(rows.get(0), ["a"]);
/// assert!(rows.get(1).is_empty());
/// assert_eq!(rows.get(2), ["c", "b"]);
/// assert_eq!(rows.bound(), 3);
/// assert_eq!(rows.value_count(), 3);
/// ```
///
/// A tagged identity keys the same table:
///
/// ```
/// use cfglib::{DenseFanout, Graph, NodeId};
///
/// let mut graph = Graph::<&str, ()>::new();
/// let definition = graph.add_node("definition");
/// let call = graph.add_node("call");
///
/// let comments: DenseFanout<&str, NodeId> =
///     DenseFanout::from_pairs(graph.node_bound(), [(call, "tail call"), (call, "hot")]);
/// assert!(comments.get(definition).is_empty());
/// assert_eq!(comments.get(call), ["tail call", "hot"]);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseFanout<V, K: DenseId = usize> {
    /// Run bounds into `values`: empty when the key space is empty, and
    /// `bound + 1` ascending offsets otherwise, so key `index` owns
    /// `offsets[index]..offsets[index + 1]`.
    offsets: Box<[u32]>,
    /// Every key's values, the runs in ascending key order.
    values: Box<[V]>,
    key: PhantomData<fn() -> K>,
}

impl<V, K: DenseId> DenseFanout<V, K> {
    /// Builds the table over the `0..bound` key space from pairs in any order.
    ///
    /// One counting pass and one placing pass, so building costs
    /// `O(pairs + bound)` rather than a sort, and each key's run keeps the
    /// order its pairs arrived in. Data that is already grouped by key goes
    /// through [`from_grouped`](Self::from_grouped) instead, which skips both
    /// passes.
    ///
    /// # Panics
    ///
    /// Panics when a key is not below `bound`, or when `pairs` holds more than
    /// `u32::MAX` values.
    #[must_use]
    pub fn from_pairs(bound: usize, pairs: impl IntoIterator<Item = (K, V)>) -> Self {
        let pairs: Vec<(K, V)> = pairs.into_iter().collect();
        if bound == 0 {
            assert!(
                pairs.is_empty(),
                "dense fan-out key is outside the empty key space"
            );
            return Self::default();
        }
        let value_count = pairs.len();

        // The offsets column doubles as the placement cursors, sized to the
        // final `bound + 1` length so `into_boxed_slice` needs no shrinking
        // reallocation after the single in-place shift.
        let mut offsets = Vec::with_capacity(bound + 1);
        count_runs(bound, pairs.iter().map(|&(key, _)| key), &mut offsets);
        let mut slots: Vec<Option<V>> = Vec::with_capacity(value_count);
        slots.resize_with(value_count, || None);
        for (key, value) in pairs {
            let cursor = &mut offsets[key.index()];
            slots[*cursor as usize] = Some(value);
            *cursor += 1;
        }
        offsets.copy_within(0..bound, 1);
        offsets[0] = 0;
        let values = slots
            .into_iter()
            .map(|slot| slot.expect("every counted pair filled its reserved slot"))
            .collect::<Vec<_>>();

        Self {
            offsets: offsets.into_boxed_slice(),
            values: values.into_boxed_slice(),
            key: PhantomData,
        }
    }

    /// Builds the table over the `0..bound` key space from one group per key,
    /// in ascending key order, `bound` being the number of groups.
    ///
    /// A key whose group is empty owns an empty run, and every group keeps its
    /// own order. Values move from a group straight into the value column, so
    /// a caller that already holds its data grouped by key — a row list per
    /// file, a value list per node — pays the two columns and nothing per
    /// group, where [`from_pairs`](Self::from_pairs) would have it flatten the
    /// groups into pairs that the counting pass then regroups.
    ///
    /// [`Fanout::from_grouped`] is the sparse counterpart, taking `(key,
    /// group)` pairs in any key order; there an empty group contributes no
    /// key at all, because a sparse table holds only the keys it was given.
    ///
    /// # Examples
    ///
    /// ```
    /// use cfglib::DenseFanout;
    ///
    /// // The group's position is the key, so key 1 is present and empty.
    /// let rows: DenseFanout<&str> =
    ///     DenseFanout::from_grouped([vec!["a"], Vec::new(), vec!["c", "b"]]);
    ///
    /// assert_eq!(rows.bound(), 3);
    /// assert_eq!(rows.get(0), ["a"]);
    /// assert!(rows.get(1).is_empty());
    /// assert_eq!(rows.get(2), ["c", "b"]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics when the groups hold more than `u32::MAX` values in total.
    #[must_use]
    pub fn from_grouped<G: IntoIterator<Item = V>>(groups: impl IntoIterator<Item = G>) -> Self {
        let groups = groups.into_iter();
        // A group count the iterator already knows — every `Vec` or array of
        // groups knows it — sizes the offsets column once; the value column
        // grows by one `extend` per group, and both are then frozen to their
        // exact sizes.
        let mut offsets: Vec<u32> = Vec::with_capacity(groups.size_hint().0 + 1);
        let mut values: Vec<V> = Vec::new();
        for group in groups {
            offsets.push(word(values.len()));
            values.extend(group);
        }
        // The closing bound is also where the total is checked, so a table
        // that would overflow the run space panics rather than truncating.
        if !offsets.is_empty() {
            offsets.push(word(values.len()));
        }

        Self {
            offsets: offsets.into_boxed_slice(),
            values: values.into_boxed_slice(),
            key: PhantomData,
        }
    }

    /// The exclusive upper bound of the key space.
    #[must_use]
    #[inline]
    pub fn bound(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// The number of values across every run.
    #[must_use]
    #[inline]
    pub fn value_count(&self) -> usize {
        self.values.len()
    }

    /// The values recorded for `key`, in the order they arrived.
    ///
    /// # Panics
    ///
    /// Panics when `key` is not below [`bound`](Self::bound). A key of the
    /// table's own space that recorded nothing is not an error: it owns an
    /// empty run.
    #[must_use]
    #[inline]
    pub fn get(&self, key: K) -> &[V] {
        let index = key.index();
        // One read of the key's two run bounds: the window exists exactly when
        // `index < bound`, and the empty table has no window at all.
        let Some(&[start, end]) = self.offsets.get(index..).and_then(<[u32]>::first_chunk) else {
            key_outside(self.bound())
        };
        &self.values[start as usize..end as usize]
    }

    /// Every key of the space with its run, ascending, empty runs included.
    pub fn iter(&self) -> impl Iterator<Item = (K, &[V])> {
        (0..self.bound()).map(|index| (K::from_index(index), self.run(index)))
    }

    /// The run owned by the key at `index`.
    fn run(&self, index: usize) -> &[V] {
        let start = self.offsets[index] as usize;
        let end = self.offsets[index + 1] as usize;
        &self.values[start..end]
    }
}

impl<V: Copy, K: DenseId> DenseFanout<V, K> {
    /// Builds the table over the `0..bound` key space by listing `pairs` twice:
    /// once to count each key's run and once to place its values.
    ///
    /// Unlike [`from_pairs`](Self::from_pairs), this does not collect the pairs
    /// into a temporary buffer or stage values through `Option<V>`: it allocates
    /// only the table's offset and value columns. Each key's run keeps the
    /// order its pairs arrived in.
    ///
    /// `pairs` must yield the same keys with the same counts on both calls.
    ///
    /// # Examples
    ///
    /// ```
    /// use cfglib::DenseFanout;
    ///
    /// let edges = [(2_usize, "c"), (0, "a"), (2, "b")];
    /// let rows = DenseFanout::from_two_pass(3, || edges.iter().copied());
    ///
    /// assert_eq!(rows, DenseFanout::from_pairs(3, edges));
    /// assert_eq!(rows.get(0), ["a"]);
    /// assert!(rows.get(1).is_empty());
    /// assert_eq!(rows.get(2), ["c", "b"]);
    /// ```
    ///
    /// # Panics
    ///
    /// Panics when a key is not below `bound`, when the pairs number more than
    /// `u32::MAX`, or when the second pass disagrees with the first.
    #[must_use]
    pub fn from_two_pass<I: IntoIterator<Item = (K, V)>>(
        bound: usize,
        mut pairs: impl FnMut() -> I,
    ) -> Self {
        if bound == 0 {
            assert!(
                pairs().into_iter().next().is_none(),
                "dense fan-out key is outside the empty key space"
            );
            return Self::default();
        }
        let mut offsets = Vec::with_capacity(bound + 1);
        let mut values = Vec::new();
        Self::group_into(bound, pairs, &mut offsets, &mut values);
        Self {
            offsets: offsets.into_boxed_slice(),
            values: values.into_boxed_slice(),
            key: PhantomData,
        }
    }

    /// Groups `pairs` by key into the caller's columns: the counting sort of
    /// [`from_pairs`](Self::from_pairs) for pairs that can be listed twice,
    /// without collecting them.
    ///
    /// `pairs` is called once to count each key's pairs and once to place
    /// them, and lists the same pairs both times. Afterwards `offsets` holds
    /// the `bound + 1` run bounds, so key `index` owns
    /// `values[offsets[index]..offsets[index + 1]]`, and each run keeps the
    /// order its pairs were listed in. Both columns are cleared first and keep
    /// their capacity, so a scratch that owns them stops allocating once they
    /// have grown, and a table built once costs its two columns and nothing
    /// else.
    ///
    /// # Panics
    ///
    /// Panics when a key is not below `bound`, when the pairs number more than
    /// `u32::MAX`, or when the second pass disagrees with the first.
    pub(crate) fn group_into<I: IntoIterator<Item = (K, V)>>(
        bound: usize,
        mut pairs: impl FnMut() -> I,
        offsets: &mut Vec<u32>,
        values: &mut Vec<V>,
    ) {
        count_runs(bound, pairs().into_iter().map(|(key, _)| key), offsets);
        let total = offsets[bound] as usize;
        values.clear();
        // The first pair also fills the column, since every slot is written
        // once.
        let mut placed = 0_usize;
        let mut placing = pairs().into_iter();
        if let Some((key, value)) = placing.next() {
            assert!(
                total > 0,
                "dense fan-out second pass yielded more pairs than the first"
            );
            values.resize(total, value);
            let mut place = |key: K, value: V| {
                let index = key.index();
                if index >= bound {
                    key_outside(bound);
                }
                let cursor = &mut offsets[index];
                let slot = *cursor as usize;
                assert!(
                    slot < total,
                    "dense fan-out second pass yielded more pairs than the first"
                );
                values[slot] = value;
                *cursor += 1;
                placed += 1;
            };
            place(key, value);
            for (key, value) in placing {
                place(key, value);
            }
        }
        assert_eq!(
            placed, total,
            "dense fan-out second pass yielded {placed} pairs but the first counted {total}"
        );
        offsets.copy_within(0..bound, 1);
        offsets[0] = 0;
        assert!(
            offsets[bound] as usize == total
                && offsets.windows(2).all(|window| window[0] <= window[1]),
            "dense fan-out second pass disagreed with the first pass"
        );
    }
}

/// Counts the pairs of each key into `offsets` and turns the counts into the
/// start of each key's run: `offsets` holds `bound + 1` entries, with the run
/// of `key` starting at `offsets[key]` and the total pair count at
/// `offsets[bound]`.
///
/// The placing pass that follows puts each pair at its key's entry and
/// advances it, which leaves `offsets[key]` at the end of the key's run. A
/// single in-place shift right by one with a leading zero then turns `offsets`
/// into the final `bound + 1` run bounds without an extra slot or reallocation.
///
/// # Panics
///
/// Panics when a key is not below `bound`, or when the keys number more than
/// `u32::MAX`.
fn count_runs<K: DenseId>(bound: usize, keys: impl Iterator<Item = K>, offsets: &mut Vec<u32>) {
    offsets.clear();
    offsets.resize(bound + 1, 0);
    let counts = &mut offsets[..bound];
    for key in keys {
        let Some(count) = counts.get_mut(key.index()) else {
            key_outside(bound)
        };
        *count += 1;
    }
    let mut start = 0_u32;
    for slot in counts {
        let count = *slot;
        *slot = start;
        start = start
            .checked_add(count)
            .expect("dense fan-out value count exceeds u32::MAX");
    }
    offsets[bound] = start;
}

impl<V, K: DenseId> Default for DenseFanout<V, K> {
    /// The table over the empty key space, which allocates nothing.
    fn default() -> Self {
        Self {
            offsets: Box::default(),
            values: Box::default(),
            key: PhantomData,
        }
    }
}

/// A sparse ordered key to one value, in one sorted array.
///
/// The single-value case of a [`Fanout`], and the built-once counterpart of a
/// [`BTreeMap`](alloc::collections::BTreeMap): the same lookups and the same
/// ascending iteration out of one allocation instead of a tree of nodes.
/// Because it is built from pairs rather than inserted into, the caller says
/// what a repeated key keeps.
///
/// # Examples
///
/// ```
/// use cfglib::SortedMap;
///
/// // `|slot, value| *slot = value` is what repeated `insert` calls mean.
/// let last = SortedMap::from_pairs(vec![("a", 1), ("b", 2), ("a", 3)], |slot, value| {
///     *slot = value;
/// });
/// assert_eq!(last.get(&"a"), Some(&3));
///
/// // Any other fold over a key's pairs is equally available.
/// let total = SortedMap::from_pairs(vec![("a", 1), ("b", 2), ("a", 3)], |slot, value| {
///     *slot += value;
/// });
/// assert_eq!(total.get(&"a"), Some(&4));
/// assert_eq!(total.len(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SortedMap<K, V> {
    /// One entry per distinct key, ascending.
    entries: Box<[(K, V)]>,
}

impl<K, V> SortedMap<K, V> {
    /// The number of distinct keys.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the map holds no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Every entry in ascending key order, as a slice.
    #[must_use]
    pub fn entries(&self) -> &[(K, V)] {
        &self.entries
    }

    /// Every key with its value, ascending by key.
    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(key, value)| (key, value))
    }
}

impl<K: Ord, V> SortedMap<K, V> {
    /// Builds the map from pairs in any order, folding repeated keys with
    /// `merge`.
    ///
    /// The sort is stable, so `merge` sees a key's pairs in the order they
    /// were recorded and folds them left to right: `|slot, value| *slot =
    /// value` reproduces repeated `BTreeMap::insert` calls, and a field-wise
    /// merge keeps several recorded facts about one key.
    #[must_use]
    pub fn from_pairs(mut pairs: Vec<(K, V)>, mut merge: impl FnMut(&mut V, V)) -> Self {
        pairs.sort_by(|left, right| left.0.cmp(&right.0));

        let mut entries: Vec<(K, V)> = Vec::with_capacity(pairs.len());
        for (key, value) in pairs {
            match entries.last_mut() {
                Some(last) if last.0 == key => merge(&mut last.1, value),
                _ => entries.push((key, value)),
            }
        }
        Self {
            entries: entries.into_boxed_slice(),
        }
    }

    /// The value recorded for `key`, or `None` when it is absent.
    ///
    /// `key` may be given in any borrowed form of the map's key type, on the
    /// same terms as [`Fanout::get`] and
    /// [`BTreeMap::get`](alloc::collections::BTreeMap::get).
    #[must_use]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let index = self.search(key).ok()?;
        Some(&self.entries[index].1)
    }

    /// Whether the map holds an entry for `key`.
    ///
    /// Takes a borrowed key on the same terms as [`get`](Self::get).
    #[must_use]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.search(key).is_ok()
    }

    /// Where `key` sits in the entry column, or `Err` when it is absent.
    fn search<Q>(&self, key: &Q) -> Result<usize, usize>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.entries
            .binary_search_by(|entry| entry.0.borrow().cmp(key))
    }
}

impl<K, V> Default for SortedMap<K, V> {
    /// The empty map, which allocates nothing.
    fn default() -> Self {
        Self {
            entries: Box::default(),
        }
    }
}

#[cfg(test)]
mod tests;
