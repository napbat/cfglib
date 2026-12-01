//! Reducible shapes of compiled functions structure without a goto, with
//! code in their blocks and without.
//!
//! The shapes come from the graphs of a corpus of binaries and of Python
//! functions, and each block branches only by a true and false pair. They
//! hold what the exhaustive graphs do not: blocks that leave by unwinding
//! only, and chains of blocks without code that pass flow on to a merge node
//! or a loop. Rust and C# blocks that leave by several successors without a
//! branch, such as Rust's `?`, end their walk, which goes on where the
//! construct around them does: those shapes have to run like their graph.

extern crate alloc;
use alloc::format;
use alloc::vec::Vec;

use super::invariants::{check, render};
use super::literature_shapes::build;
use super::pseudocode;
use crate::ControlTree;
use crate::cfg::Cfg;
use crate::test_util::MockInst;

/// The shapes, in the syntax of the literature shapes, kinds spelled by
/// their names. Each block holds code; the test also empties every block.
const SHAPES: &str = "
# queue.py get: blocks that leave only by unwinding
b0 b1 b2 b3 b4 b5 b6 b7
b0 true b2
b0 false b3
b2 fallthrough b5
b3 true b4
b3 false b5
b4 unwind b1
b5 true b6
b5 false b7
b6 unwind b1
b7 unconditional b1

# Two arms that reach a merge node, one past a block without code
b0 b1 b2 b3 b4
b0 true b2
b0 false b3
b2 fallthrough b3
b3 fallthrough b4
b4 unconditional b1

# A loop whose arm jumps through a block without code to the latch
b0 b1 b2
b0 true b1
b0 false b2
b1 jump b2
b2 jump b0

# A loop whose arms share a latch that one of them jumps to
b0 b1 b2 b3 b4 b5 b6 b7 b8 b9 b10 b11
b0 fallthrough b1
b1 true b11
b1 false b2
b2 true b5
b2 false b3
b3 true b7
b3 false b4
b4 jump b6
b5 true b7
b5 false b6
b6 jump b1
b7 true b10
b7 false b8
b8 true b1
b8 false b9
b9 jump b1
b10 jump b1
";

/// Shapes with blocks of several successors and no branch, which run like
/// their graph when such a block takes its first edge.
const IRREGULAR: &str = "
# code.rs declare_code: a merge node that ends at Rust's `?`
b0 b1 b2 b3
b0 unconditional b1
b0 true b2
b0 false b3
b2 fallthrough b3
b3 unconditional b1
b3 unconditional b1

# queues.py join: code only an edge after the first leads to
b0 b1 b2 b3 b4
b0 true b2
b0 false b3
b2 unconditional b1
b2 fallthrough b4
b3 fallthrough b1
b4 fallthrough b3

# install.rs uninstall: a merge node that ends at Rust's `?` after its follow
b0 b1 b2 b3 b4 b5 b6 b7 b8
b0 unconditional b1
b0 true b2
b0 false b3
b2 unconditional b1
b2 true b4
b2 false b5
b3 unconditional b1
b3 fallthrough b6
b4 unconditional b1
b4 fallthrough b5
b5 fallthrough b3
b6 true b7
b6 false b8
b7 unconditional b1
b7 back b6
b8 unconditional b1
";

/// The shapes of `text`, in the syntax of [`SHAPES`], each with its title.
fn shapes(text: &'static str) -> Vec<(&'static str, Cfg<MockInst>)> {
    text.split("\n\n")
        .map(str::trim)
        .filter(|paragraph| !paragraph.is_empty())
        .map(|paragraph| {
            let mut lines = paragraph.lines();
            let title = lines.next().expect("a shape has a title");
            let names = lines.next().expect("a shape has blocks");
            (title, build(names, lines))
        })
        .collect()
}

#[test]
fn every_irregular_corpus_shape_runs_like_its_graph() {
    for (title, cfg) in shapes(IRREGULAR) {
        let tree = ControlTree::compute(&cfg);
        check(&cfg, &tree, tree.report(), title);
    }
}

#[test]
fn every_corpus_shape_structures_without_a_goto_with_code_and_without() {
    for (title, cfg) in shapes(SHAPES) {
        let mut empty = cfg.clone();
        for block in cfg.block_ids() {
            empty.block_mut(block).instructions_mut().clear();
        }
        let graphs = [
            (format!("{title}, with code"), cfg),
            (format!("{title}, without code"), empty),
        ];
        for (context, cfg) in graphs {
            let tree = ControlTree::compute(&cfg);
            let report = tree.report();
            check(&cfg, &tree, report, &context);
            assert!(
                report.is_fully_structured(),
                "{context}\n{}\n{report:?}",
                render(&tree)
            );
        }
    }
}

#[test]
fn the_edges_of_a_block_of_several_successors_make_no_merge_node() {
    // reify's new_string: b0 and b5 are Rust's `?`, an early exit beside the
    // fallthrough, so each ends its walk. b6 is entered by b4's false edge
    // and by b5's fallthrough, which no walk takes: it is code in place in
    // the else arm, as it was before merge nodes, and b1 follows the branch.
    let edges = [
        "b0 unconditional b1",
        "b0 unconditional b1",
        "b0 fallthrough b2",
        "b2 true b3",
        "b2 false b4",
        "b3 back b2",
        "b4 true b5",
        "b4 false b6",
        "b5 unconditional b1",
        "b5 fallthrough b6",
        "b6 unconditional b1",
    ];
    let cfg = build("b0 b1 b2 b3 b4 b5 b6", edges.into_iter());
    let tree = ControlTree::compute(&cfg);
    assert!(tree.report().is_fully_structured(), "{}", render(&tree));
    assert_eq!(
        pseudocode(&cfg, &tree),
        "\
b0
.bb2:
    while {
        b2
        break if !cond;
        b3
    }
    if (b4) {
        b5
    } else {
        b6
    }
    b1
"
    );
}
