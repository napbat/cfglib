//! The graphs of the structuring literature, each structured and checked.
//!
//! The edge lists are those the structuring review probed: Ramsey's Fig. 4
//! and his examples X1 to X3 ("Beyond Relooper", ICFP 2022), SAILR's
//! Listing 1 and Figs. 4 and 7 (USENIX Security 2024), Fig. 4 of the
//! systematization of knowledge by Behner et al., Cifuentes' thesis (ch. 6
//! and 7) and DREAM's running example, and the shapes that showed defects of
//! the walk this structurer replaced: a back edge counted as a second entry
//! (H1, H2, H4) and a merge that is not a post-dominator (H5). Every
//! reducible one structures without a goto, and every one runs like its
//! graph.

extern crate alloc;
use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use super::invariants::{check, render};
use super::pseudocode;
use crate::block::BlockId;
use crate::cfg::Cfg;
use crate::edge::EdgeKind;
use crate::test_util::{MockInst, ff};
use crate::{ControlTree, DominatorTree, GotoReason, is_reducible};

/// One shape per paragraph: a `#` title line, the blocks (the entry first; a
/// name that starts with `_` holds no instruction), then one edge per line as
/// `source kind target`, the kind `T`/`F` for a conditional's arms, `J` for a
/// jump, `L` for a fallthrough, and `S` for a switch case.
const SHAPES: &str = "
# H1 jump into a self-loop header (rotated loop entered by jmp)
entry h x
entry J h
h T h
h F x

# H1b same with fallthrough entry edge
entry h x
entry L h
h T h
h F x

# H2 loop whose second exit enters an endless loop
b0 b1 b2 b3
b0 T b1
b0 F b3
b1 T b0
b1 F b2
b2 L b2

# H2b same but the second exit returns (no self-loop)
b0 b1 b2 b3
b0 T b1
b0 F b3
b1 T b0
b1 F b2

# H3 shared continue tail (two paths to the latch)
b0 b1 b2 b3
b0 T b1
b0 F b2
b1 T b2
b1 F b3
b2 L b0

# H4 jump into inner self-loop inside a do-while (J edges)
b0 b1 b2 b3 b4
b0 J b3
b1 T b1
b1 F b2
b2 T b0
b2 F b4
b3 J b1

# H5 merge node that is not the ipdom: if (p) { if (q) goto m; s } m: r;
p q s m r z
p T q
p F m
q T m
q F s
s L z
m L r
r L z

# R3 Ramsey Fig. 4 (J edges as Jump)
A B C D E F
A T B
A F D
B T C
B F E
C J F
D T E
D F F
E J F

# R3L Ramsey Fig. 4 (J edges as Fallthrough)
A B C D E F
A T B
A F D
B T C
B F E
C L F
D T E
D F F
E L F

# X1 Ramsey X1 if (p && q) c else m (J as Jump)
E a c m z
E T a
E F m
a T c
a F m
c J z
m J z

# X2 shared tail from three levels (J as Jump)
E a b c x t z
E T a
E F b
a T c
a F t
b J t
c T x
c F t
x J z
t J z

# X3 loop with two exits (J as Jump)
e h b y x z
e J h
h T b
h F y
b T x
b F h
x J z
y J z

# SAILR-L1bin SAILR Listing 1 / Fig. 1 binary CFG (GCC -O2, reconstructed)
B0 B1 B2 B3 B4 B5 B6
B0 T B1
B0 F B4
B1 T B2
B1 F B4
B2 T B6
B2 F B3
B3 J B5
B4 T B5
B4 F B6
B5 J B6

# SAILR-L1src SAILR Listing 1 source CFG (one source goto S2->S6)
S0 S1 S2 S3 S4 S5 S6
S0 T S1
S0 F S4
S1 T S2
S1 F S4
S2 T S6
S2 F S3
S3 J S4
S4 T S5
S4 F S6
S5 J S6

# SAILR-F4opt SAILR Fig. 4 jump threading, optimized CFG
n0 n1 n2 n3 n4 n5
n0 T n1
n0 F n3
n1 T n2
n1 F n3
n2 J n4
n3 T n4
n3 F n5
n4 J n5

# SAILR-F4src SAILR Fig. 4 source CFG
s0 s1 s2 s3 s4 s5
s0 T s1
s0 F s3
s1 T s2
s1 F s3
s2 J s3
s3 T s4
s3 F s5
s4 J s5

# SAILR-F7opt SAILR Fig. 7 cross jumping, optimized CFG
n0 n1 L1 n2 L2
n0 T L1
n0 F n1
n1 T L1
n1 F n2
L1 J L2
n2 J L2

# SoK-F4 Behner SoK Fig. 4 (acyclic; Hex-Rays/Ghidra goto)
b1 b1b b2 b3 b4 b5 b6
b1 T b1b
b1 F b2
b1b T b3
b1b F b2
b2 T b5
b2 F b4
b3 J b5
b4 J b6
b5 J b6

# DREAM-Fig3 DREAM running example (Fig. 3, p. 4)
A c1 n1 c2 n2 n3 c3 b1 b2 n4 n5 n6 n7 d1 d2 d3 n8 n9
A T c1
A F b1
c1 T n1
c1 F c2
n1 J c1
c2 T n2
c2 F n3
n3 J c3
c3 T c1
c3 F n9
n2 J n9
b1 T b2
b1 F n4
n4 J n5
b2 T n6
b2 F n5
n5 J n7
n6 J n7
n7 J d1
d1 T d3
d1 F d2
d3 T n8
d3 F n9
d2 T n8
d2 F n9
n8 J d1

# DREAM-Fig3-L the same with J edges as Fallthrough
A c1 n1 c2 n2 n3 c3 b1 b2 n4 n5 n6 n7 d1 d2 d3 n8 n9
A T c1
A F b1
c1 T n1
c1 F c2
n1 L c1
c2 T n2
c2 F n3
n3 L c3
c3 T c1
c3 F n9
n2 L n9
b1 T b2
b1 F n4
n4 L n5
b2 T n6
b2 F n5
n5 L n7
n6 L n7
n7 L d1
d1 T d3
d1 F d2
d3 T n8
d3 F n9
d2 T n8
d2 F n9
n8 L d1

# CE-1 Cifuentes Fig. 6-30/6-33 || with shared then-body
c11 c12 c13 c14 c15
c11 T c13
c11 F c12
c12 T c14
c12 F c13
c13 J c14
c14 J c15

# CE-3 DREAM R2 abnormal selection path (= Cifuentes Fig. 6-20a)
b1 b2 n4 n5 n6 n7
b1 T b2
b1 F n4
n4 J n5
b2 T n6
b2 F n5
n5 J n7
n6 J n7

# CE-3-L the same with J edges as Fallthrough
b1 b2 n4 n5 n6 n7
b1 T b2
b1 F n4
n4 L n5
b2 T n6
b2 F n5
n5 L n7
n6 L n7

# CE-3r CE-3 with a return tail
v1 v2 v4 v5 X
v1 T v2
v1 F v4
v2 T v5
v2 F X
v4 J v5
v5 J X

# CE-4 DREAM R3 loop with unstructured condition
p d1 d2 d3 n8 n9
p J d1
d1 T d3
d1 F d2
d3 T n8
d3 F n9
d2 T n8
d2 F n9
n8 J d1

# CE-4-L the same with J edges as Fallthrough
p d1 d2 d3 n8 n9
p L d1
d1 T d3
d1 F d2
d3 T n8
d3 F n9
d2 T n8
d2 F n9
n8 L d1

# CE-5 Cifuentes Fig. 6-35 n-way with abnormal exit
w1 w2 w3 w4 w5 w6
w1 S w4
w1 S w3
w1 S w2
w4 J w5
w3 J w5
w2 T w6
w2 F w5
w5 J w6

# CE-5-L the same with J edges as Fallthrough
w1 w2 w3 w4 w5 w6
w1 S w4
w1 S w3
w1 S w2
w4 L w5
w3 L w5
w2 T w6
w2 F w5
w5 L w6

# CE-6 switch with case fall-through
s A B X
s S A
s S B
s L X
A J B
B J X

# CE-6-L the same with J edges as Fallthrough
s A B X
s S A
s S B
s L X
A L B
B L X

# CE-7 Cifuentes Fig. 7-14 canonical irreducible (exit added)
k1 k2 k3 k4
k1 T k3
k1 F k2
k2 J k3
k3 T k2
k3 F k4

# CE-8 three-term ||
a b c T E
a T T
a F b
b T T
b F c
c T T
c F E
T J E

# CE-10 DREAM R1 break with tail code
e c1 n1 c2 n2 n3 c3 n9
e J c1
c1 T n1
c1 F c2
n1 J c1
c2 T n2
c2 F n3
n3 J c3
c3 T c1
c3 F n9
n2 J n9

# CE-10-L the same with J edges as Fallthrough
e c1 n1 c2 n2 n3 c3 n9
e L c1
c1 T n1
c1 F c2
n1 L c1
c2 T n2
c2 F n3
n3 L c3
c3 T c1
c3 F n9
n2 L n9
";

/// The shapes of [`SHAPES`], each with its title.
fn shapes() -> Vec<(&'static str, Cfg<MockInst>)> {
    SHAPES
        .split("\n\n")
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

/// The graph of `names` and `edges` in the syntax of [`SHAPES`]. Each block
/// holds one instruction named after it. Besides the letters of [`SHAPES`],
/// an edge kind may be spelled by its [`EdgeKind::name`].
pub(super) fn build(
    names: &'static str,
    edges: impl Iterator<Item = &'static str>,
) -> Cfg<MockInst> {
    let mut cfg: Cfg<MockInst> = Cfg::new();
    let mut blocks: BTreeMap<&str, BlockId> = BTreeMap::new();
    for (index, name) in names.split_whitespace().enumerate() {
        let block = if index == 0 {
            cfg.entry()
        } else {
            cfg.new_block()
        };
        if !name.starts_with('_') {
            cfg.block_mut(block).push(ff(name));
        }
        blocks.insert(name, block);
    }
    for edge in edges {
        let [source, kind, target] = edge.split_whitespace().collect::<Vec<_>>()[..] else {
            panic!("an edge is `source kind target`: {edge}");
        };
        let kind = match kind {
            "T" => EdgeKind::ConditionalTrue,
            "F" => EdgeKind::ConditionalFalse,
            "J" => EdgeKind::Jump,
            "L" => EdgeKind::Fallthrough,
            "S" => EdgeKind::SwitchCase,
            name => EdgeKind::from_name(name).unwrap_or_else(|| panic!("edge kind {name}")),
        };
        cfg.add_edge(blocks[source], blocks[target], kind);
    }
    cfg
}

#[test]
fn every_reducible_shape_of_the_literature_structures_without_a_goto() {
    let mut irreducible = Vec::new();
    for (title, cfg) in shapes() {
        let tree = ControlTree::compute(&cfg);
        let report = tree.report();
        check(&cfg, &tree, report, title);
        if is_reducible(&cfg, &DominatorTree::compute(&cfg)) {
            assert!(
                report.is_fully_structured(),
                "{title}\n{}\n{report:?}",
                render(&tree)
            );
        } else {
            assert!(
                report
                    .gotos
                    .iter()
                    .all(|goto| goto.reason == GotoReason::RevisitedTarget),
                "{title}\n{}\n{report:?}",
                render(&tree)
            );
            irreducible.push(title);
        }
    }
    assert_eq!(
        irreducible,
        ["# CE-7 Cifuentes Fig. 7-14 canonical irreducible (exit added)"]
    );
}

/// The tree of the shape whose title starts with `prefix`, as pseudocode.
fn text_of(prefix: &str) -> String {
    let (_, cfg) = shapes()
        .into_iter()
        .find(|(title, _)| title.starts_with(prefix))
        .expect("the shape is listed");
    pseudocode(&cfg, &ControlTree::compute(&cfg))
}

#[test]
fn ramseys_figure_four_places_its_merge_nodes_after_labeled_blocks() {
    // E and F are merge nodes of A: E follows the block that the edges from B
    // and D break out of, and F, the higher in reverse postorder, the block
    // around that. E is not duplicated into both branches.
    assert_eq!(
        text_of("# R3 "),
        "\
.bb5: {
    .bb4: {
        if (A) {
            if (B) {
                C
            } else {
                break .bb4;
            }
        } else {
            if (D) {
                break .bb4;
            }
        }
        break .bb5;
    }
    E
}
F
"
    );
}

#[test]
fn a_merge_after_a_loop_with_two_exits_follows_the_loop() {
    // The loop leaves at its follow `y` or through `x`; both reach `z`, which
    // the header dominates, so `z` follows the loop and its follow in a
    // labeled block that `x` breaks out of.
    assert_eq!(
        text_of("# X3 "),
        "\
e
.bb5: {
    while {
        h
        break if !cond;
        if (b) {
            x
            break .bb5;
        } else {
            continue;
        }
    }
    y
}
z
"
    );
}
