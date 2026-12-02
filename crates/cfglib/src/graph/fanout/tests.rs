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

use super::{DenseFanout, Fanout};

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
