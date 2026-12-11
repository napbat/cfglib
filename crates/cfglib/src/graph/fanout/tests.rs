//! Behavior tests for the built-once key tables.
//!
//! The oracle sweeps and the edge cases of the public API live in the
//! integration target (`tests/integration/fanout_tables/`); these cover key
//! and value types it does not exercise.

extern crate alloc;
extern crate std;

use alloc::string::ToString;
use alloc::vec;
use alloc::vec::Vec;
use std::path::{Path, PathBuf};

use crate::graph::store::NodeId;

use super::{DenseFanout, Fanout, SortedMap};

#[test]
fn a_group_without_values_contributes_no_key() {
    let sites = Fanout::from_grouped([("read", vec![1_u32]), ("write", Vec::new())]);

    assert_eq!(sites.len(), 1);
    assert!(!sites.contains_key(&"write"));
    assert_eq!(sites.get(&"write"), [0_u32; 0]);
    assert_eq!(
        Fanout::<&str, u32>::from_grouped([("write", Vec::new())]),
        Fanout::default()
    );
}

#[test]
fn keys_and_values_need_not_be_copyable() {
    let sites = Fanout::from_grouped([
        ("beta".to_string(), vec!["second".to_string()]),
        ("alpha".to_string(), vec!["first".to_string()]),
    ]);

    assert_eq!(sites.get(&"alpha".to_string()), ["first".to_string()]);
    assert_eq!(
        sites.keys().cloned().collect::<Vec<_>>(),
        ["alpha".to_string(), "beta".to_string()]
    );
}

#[test]
fn a_path_keyed_table_is_looked_up_by_path() {
    let flows = Fanout::from_grouped([
        (PathBuf::from("src/main.rs"), vec![2_u32, 1]),
        (PathBuf::from("src/lib.rs"), vec![3]),
    ]);

    assert_eq!(flows.get(Path::new("src/lib.rs")), [3]);
    assert_eq!(flows.get(Path::new("src/main.rs")), [2, 1]);
    assert!(flows.contains_key(Path::new("src/main.rs")));
    assert!(!flows.contains_key(Path::new("src/other.rs")));
}

#[test]
fn groups_need_not_arrive_from_an_iterator_that_knows_its_length() {
    let filtered = (0..4_u32)
        .filter(|index| index % 2 == 0)
        .map(|index| vec![index]);
    let references: DenseFanout<u32, NodeId> = DenseFanout::from_grouped(filtered);

    assert_eq!(references.bound(), 2);
    assert_eq!(references.get(NodeId::from_index(0)), [0]);
    assert_eq!(references.get(NodeId::from_index(1)), [2]);
}

#[test]
fn dense_fanout_from_two_pass_matches_from_pairs() {
    type Case<'a> = (&'a str, usize, &'a [(usize, u32)]);
    let cases: &[Case<'_>] = &[
        ("empty space", 0, &[]),
        ("empty runs", 4, &[]),
        ("single entry", 1, &[(0, 9)]),
        (
            "preserving arrival order",
            4,
            &[(2, 30), (0, 10), (2, 20), (3, 40), (2, 10)],
        ),
    ];
    for &(name, bound, pairs) in cases {
        let two_pass = DenseFanout::from_two_pass(bound, || pairs.iter().copied());
        let one_pass = DenseFanout::from_pairs(bound, pairs.iter().copied());
        assert_eq!(two_pass, one_pass, "{name}");
    }
    assert_eq!(
        DenseFanout::<u32>::from_two_pass(0, core::iter::empty::<(usize, u32)>),
        DenseFanout::default()
    );

    let tagged_pairs = [
        (NodeId::from_index(2), 7_u32),
        (NodeId::from_index(0), 5),
        (NodeId::from_index(2), 9),
    ];
    let tagged = DenseFanout::from_two_pass(3, || tagged_pairs.iter().copied());
    assert_eq!(tagged, DenseFanout::from_pairs(3, tagged_pairs));
}

#[test]
#[should_panic(expected = "outside the empty key space")]
fn dense_fanout_from_two_pass_rejects_pair_in_empty_space() {
    let _ = DenseFanout::from_two_pass(0, || [(0_usize, 1_u32)]);
}

#[test]
#[should_panic(expected = "outside 0..2")]
fn dense_fanout_from_two_pass_rejects_key_at_bound() {
    let _ = DenseFanout::from_two_pass(2, || [(2_usize, 1_u32)]);
}

#[test]
#[should_panic(expected = "second pass")]
fn dense_fanout_from_two_pass_rejects_disagreeing_second_pass() {
    let mut pass = 0_u8;
    let _ = DenseFanout::from_two_pass(2, || {
        pass += 1;
        if pass == 1 {
            vec![(0_usize, 1_u32), (1, 2)]
        } else {
            vec![(0_usize, 1_u32)]
        }
    });
}

#[test]
fn sorted_map_entries_exposes_the_sorted_slice() {
    let empty = SortedMap::<&str, u32>::default();
    assert_eq!(empty.entries(), []);

    let map = SortedMap::from_pairs(
        vec![("c", 3_u32), ("a", 1), ("b", 2), ("a", 4)],
        |slot, value| *slot += value,
    );
    assert_eq!(map.entries(), &[("a", 5), ("b", 2), ("c", 3)]);
}
