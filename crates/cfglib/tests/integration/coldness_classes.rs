//! Integration tests: the coldness propagation of `ColdnessClasses`.
//!
//! The reference is the definition itself: every reachable node starts at
//! `Normal`, and the bounds (S), (B), and (F) apply one node at a time, in a
//! random order, until no bound lowers a class. The greatest assignment is
//! unique, so every order must reach the classes that the propagation finds.

use cfglib::ColdClass::{Never, Normal, Rare};
use cfglib::{ColdClass, ColdnessClasses, Graph, NodeId, Rooted};

use crate::rng::Rng;

/// A graph of numbered nodes with node 0 as the entry.
#[derive(Debug, Clone)]
struct Toy {
    seed: Vec<ColdClass>,
    ends: Vec<bool>,
    /// The `(target, cap)` edges of each node, in edge order.
    records: Vec<Vec<(usize, ColdClass)>>,
    /// The edges as a graph whose edges hold their caps, node `i` at index
    /// `i`.
    graph: Graph<(), ColdClass>,
}

impl Toy {
    /// A graph of `count` nodes, seeded `Normal`, without `ends` or edges.
    fn new(count: usize) -> Self {
        Self {
            seed: vec![Normal; count],
            ends: vec![false; count],
            records: vec![Vec::new(); count],
            graph: Graph::new(),
        }
    }

    /// Adds an edge from `source` to `target` with the cap `cap`.
    fn record(mut self, source: usize, target: usize, cap: ColdClass) -> Self {
        self.records[source].push((target, cap));
        self
    }

    fn seeded(mut self, node: usize, seed: ColdClass) -> Self {
        self.seed[node] = seed;
        self
    }

    fn ending(mut self, node: usize) -> Self {
        self.ends[node] = true;
        self
    }

    /// Builds the graph from the edges, in edge order.
    fn finish(mut self) -> Self {
        let mut graph = Graph::with_capacity(self.records.len(), 0);
        let nodes: Vec<NodeId> = self.records.iter().map(|_| graph.add_node(())).collect();
        for (source, records) in self.records.iter().enumerate() {
            for &(target, cap) in records {
                graph.add_edge(nodes[source], nodes[target], cap);
            }
        }
        self.graph = graph;
        self
    }

    fn classes(&self) -> ColdnessClasses<NodeId> {
        ColdnessClasses::compute(
            &Rooted::new(&self.graph, NodeId::from_index(0)),
            |node| self.seed[node.index()],
            |edge| *self.graph.edge(edge).payload(),
            |node| self.ends[node.index()],
        )
    }

    fn compute(&self) -> Vec<ColdClass> {
        let classes = self.classes();
        (0..self.records.len())
            .map(|node| classes.class(NodeId::from_index(node)))
            .collect()
    }

    /// The same graph with node `i` renumbered `to[i]`.
    fn renumbered(&self, to: &[usize]) -> Self {
        let count = self.records.len();
        let mut renumbered = Self::new(count);
        for node in 0..count {
            renumbered.seed[to[node]] = self.seed[node];
            renumbered.ends[to[node]] = self.ends[node];
            renumbered.records[to[node]] = self.records[node]
                .iter()
                .map(|&(target, cap)| (to[target], cap))
                .collect();
        }
        renumbered.finish()
    }
}

/// Returns the nodes that the entry reaches, in depth-first preorder.
fn reachable(records: &[Vec<(usize, ColdClass)>]) -> Vec<usize> {
    let mut seen = vec![false; records.len()];
    let mut order = Vec::new();
    let mut work = vec![0];
    while let Some(node) = work.pop() {
        if core::mem::replace(&mut seen[node], true) {
            continue;
        }
        order.push(node);
        work.extend(records[node].iter().rev().map(|&(target, _)| target));
    }
    order
}

/// A class drawn uniformly.
fn random_class(rng: &mut Rng) -> ColdClass {
    [Never, Rare, Normal][rng.below(3)]
}

/// The hottest of `values`, or `Never` when there is none.
fn hottest(values: impl IntoIterator<Item = ColdClass>) -> ColdClass {
    values.into_iter().max().unwrap_or(Never)
}

/// Applies the bounds one at a time, in an order that `rng` draws, until no
/// class changes.
fn chaotic(toy: &Toy, rng: &mut Rng) -> Vec<ColdClass> {
    let count = toy.records.len();
    let reach = reachable(&toy.records);
    let mut class = vec![Never; count];
    for &node in &reach {
        class[node] = Normal;
    }
    let mut bounds: Vec<(usize, u8)> = reach
        .iter()
        .flat_map(|&node| (0..3).map(move |kind| (node, kind)))
        .collect();
    loop {
        rng.shuffle(&mut bounds);
        let mut changed = false;
        for &(node, kind) in &bounds {
            let limit = match kind {
                0 => toy.seed[node],
                1 if toy.records[node].is_empty() => Normal,
                1 => match hottest(toy.records[node].iter().map(|&(t, cap)| cap.min(class[t]))) {
                    Never if toy.ends[node] => Rare,
                    top => top,
                },
                _ if node == 0 => Normal,
                _ => hottest(
                    (0..count)
                        .filter(|source| reach.contains(source))
                        .flat_map(|source| {
                            toy.records[source]
                                .iter()
                                .filter(move |&&(target, _)| target == node)
                                .map(move |&(_, cap)| (source, cap))
                        })
                        .map(|(source, cap)| cap.min(class[source])),
                ),
            };
            if limit < class[node] {
                class[node] = limit;
                changed = true;
            }
        }
        if !changed {
            return class;
        }
    }
}

/// A random graph of one to six nodes: parallel records, self-loops, every
/// seed and cap, and some nodes with `ends`.
fn random_toy(rng: &mut Rng) -> Toy {
    let count = 1 + rng.below(6);
    let mut toy = Toy::new(count);
    for node in 0..count {
        toy.seed[node] = if rng.below(3) == 0 {
            random_class(rng)
        } else {
            Normal
        };
        toy.ends[node] = rng.below(3) == 0;
        for _ in 0..rng.below(4) {
            let cap = if rng.below(4) == 0 { Rare } else { Normal };
            toy.records[node].push((rng.below(count), cap));
        }
    }
    toy.finish()
}

#[test]
fn the_classes_are_the_greatest_assignment_under_the_bounds() {
    let mut rng = Rng::xorshift(0x9e37_79b9_7f4a_7c15);
    for _ in 0..20_000 {
        let toy = random_toy(&mut rng);
        let classes = toy.compute();
        for _ in 0..3 {
            assert_eq!(classes, chaotic(&toy, &mut rng), "{toy:?}");
        }
    }
}

#[test]
fn the_order_of_nodes_and_edges_does_not_change_the_classes() {
    let mut rng = Rng::xorshift(0x2545_f491_4f6c_dd1d);
    for _ in 0..5_000 {
        let toy = random_toy(&mut rng);
        let expected = toy.compute();
        let mut permuted = toy.clone();
        for records in &mut permuted.records {
            rng.shuffle(records);
        }
        let permuted = permuted.finish();
        assert_eq!(permuted.compute(), expected, "{toy:?}");

        // Renumber every node but the entry.
        let mut to: Vec<usize> = (0..toy.records.len()).collect();
        rng.shuffle(&mut to[1..]);
        let renumbered = permuted.renumbered(&to).compute();
        let back: Vec<ColdClass> = to.iter().map(|&node| renumbered[node]).collect();
        assert_eq!(back, expected, "renumbered by {to:?}: {toy:?}");

        let mut doubled = permuted.clone();
        for records in &mut doubled.records {
            let copy = records.clone();
            records.extend(copy);
        }
        let doubled = doubled.finish();
        assert_eq!(doubled.compute(), expected, "parallel edges: {toy:?}");
    }
}

/// Worked examples of the bounds, each with the classes of every node.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "a table test keeps all its rows in one table"
)]
fn the_worked_examples_get_their_classes() {
    // 0 enters the cycle 1 <-> 2 at both nodes through capped records, and
    // returns through 3. Both nodes of the cycle exit to 3 as well.
    let cycle = Toy::new(4)
        .record(0, 1, Rare)
        .record(0, 2, Rare)
        .record(0, 3, Normal)
        .record(1, 2, Normal)
        .record(1, 3, Normal)
        .record(2, 1, Normal)
        .record(2, 3, Normal)
        .finish();
    let mut entered = cycle.clone().seeded(2, Rare);
    entered.records[0][0].1 = Normal;
    let entered = entered.finish();
    let silent = Toy::new(2).record(0, 1, Normal).seeded(1, Never).finish();
    // Node 1 leads only to the `Never` node 2, and the entry stays `Normal`
    // through node 3.
    let inner = Toy::new(4)
        .record(0, 1, Normal)
        .record(0, 3, Normal)
        .record(1, 2, Normal)
        .seeded(2, Never)
        .finish();

    let rows: [(&str, Toy, Vec<ColdClass>); 16] = [
        (
            "a seed is an upper bound",
            Toy::new(4)
                .record(0, 1, Normal)
                .record(0, 2, Normal)
                .record(0, 3, Normal)
                .seeded(1, Rare)
                .seeded(2, Never)
                .finish(),
            vec![Normal, Rare, Never, Normal],
        ),
        (
            "with no hotter record left, the seeds bound the entry through (B)",
            Toy::new(3)
                .record(0, 1, Normal)
                .record(0, 2, Normal)
                .seeded(1, Rare)
                .seeded(2, Never)
                .finish(),
            vec![Rare, Rare, Never],
        ),
        (
            "an entry whose records all lead to never is never",
            silent.clone(),
            vec![Never, Never],
        ),
        (
            "an ending entry whose records lead to never is rare",
            silent.ending(0),
            vec![Rare, Never],
        ),
        (
            "an inner node whose records all lead to never is never",
            inner.clone(),
            vec![Normal, Never, Never, Normal],
        ),
        (
            "an ending inner node whose records lead to never is rare",
            inner.ending(1),
            vec![Normal, Rare, Never, Normal],
        ),
        (
            "an exit-free loop stays normal",
            Toy::new(2)
                .record(0, 1, Normal)
                .record(1, 1, Normal)
                .finish(),
            vec![Normal, Normal],
        ),
        (
            "a loop whose only exit aborts stays normal",
            Toy::new(3)
                .record(0, 1, Normal)
                .record(1, 1, Normal)
                .record(1, 2, Normal)
                .seeded(2, Rare)
                .finish(),
            vec![Normal, Normal, Rare],
        ),
        (
            "a handler that normal flow also reaches stays normal",
            Toy::new(3)
                .record(0, 1, Normal)
                .record(0, 2, Rare)
                .record(1, 2, Normal)
                .finish(),
            vec![Normal, Normal, Normal],
        ),
        (
            "a handler reached only through a capped record is rare",
            Toy::new(3).record(0, 1, Normal).record(0, 2, Rare).finish(),
            vec![Normal, Normal, Rare],
        ),
        (
            "the entry is rare when every path ends in a rare node",
            Toy::new(4)
                .record(0, 1, Normal)
                .record(0, 2, Normal)
                .record(1, 3, Normal)
                .record(2, 3, Normal)
                .seeded(3, Rare)
                .finish(),
            vec![Rare, Rare, Rare, Rare],
        ),
        (
            "a node with another normal path stays normal past a never node",
            Toy::new(3)
                .record(0, 1, Normal)
                .record(0, 2, Normal)
                .record(1, 2, Normal)
                .seeded(1, Never)
                .finish(),
            vec![Normal, Never, Normal],
        ),
        (
            "a node reached only through a never node is never",
            Toy::new(4)
                .record(0, 1, Normal)
                .record(0, 3, Normal)
                .record(1, 2, Normal)
                .seeded(1, Never)
                .finish(),
            vec![Normal, Never, Never, Normal],
        ),
        // Each node of the cycle bounds the other only by its own class, so
        // the greatest assignment keeps the cycle `Normal`, as it keeps an
        // exit-free loop.
        (
            "an irreducible cycle supports itself",
            cycle.clone(),
            vec![Normal, Normal, Normal, Normal],
        ),
        // Node 1 has only `Rare` predecessors left, and (F) lowers it although
        // its exit to 3 is `Normal`.
        (
            "a rare seed cools an irreducible cycle",
            cycle.seeded(2, Rare),
            vec![Normal, Rare, Rare, Normal],
        ),
        (
            "a normal entry into the cooled cycle keeps its node normal",
            entered,
            vec![Normal, Normal, Rare, Normal],
        ),
    ];
    for (id, toy, want) in &rows {
        assert_eq!(toy.compute(), *want, "row {id}");
    }
}

#[test]
fn edges_from_unreached_nodes_are_ignored() {
    // Node 2 is unreachable and names node 1 with a normal edge; node 1 is
    // reachable only through a capped edge.
    let toy = Toy::new(3).record(0, 1, Rare).record(2, 1, Normal).finish();
    let classes = toy.classes();
    assert_eq!(classes.class(NodeId::from_index(1)), Rare);
    assert_eq!(classes.class(NodeId::from_index(2)), Never);
    assert_eq!(
        classes.class(NodeId::from_index(7)),
        Never,
        "past the node bound"
    );
}

#[test]
fn an_edge_is_as_cold_as_its_ends_and_its_cap() {
    let toy = Toy::new(4)
        .record(0, 1, Normal)
        .record(0, 2, Rare)
        .record(0, 3, Normal)
        .seeded(1, Rare)
        .finish();
    let classes = toy.classes();
    let node = NodeId::from_index;
    assert_eq!(toy.compute(), [Normal, Rare, Rare, Normal]);
    assert_eq!(
        classes.edge(node(0), Normal, node(1)),
        Rare,
        "the target is rare"
    );
    assert_eq!(
        classes.edge(node(0), Rare, node(3)),
        Rare,
        "the cap is rare"
    );
    assert_eq!(classes.edge(node(0), Normal, node(3)), Normal);
    assert_eq!(
        classes.edge(node(5), Normal, node(0)),
        Never,
        "past the node bound"
    );
}

#[test]
fn a_long_chain_falls_without_recursion() {
    let length = 100_000;
    let mut toy = Toy::new(length);
    for node in 1..length {
        toy.records[node - 1].push((node, Normal));
    }
    toy.seed[length - 1] = Never;
    let toy = toy.finish();
    assert!(toy.compute().iter().all(|&class| class == Never));

    let toy = toy.ending(length / 2);
    let classes = toy.compute();
    assert!(classes[..=length / 2].iter().all(|&class| class == Rare));
    assert!(
        classes[length / 2 + 1..]
            .iter()
            .all(|&class| class == Never)
    );
}

#[test]
fn a_hub_with_many_records_reaches_the_definition() {
    // The entry fans out to `width` nodes that all join one hub, and the hub
    // aborts. Every node is `Rare`.
    let width = 50_000;
    let hub = width + 1;
    let mut toy = Toy::new(width + 2);
    for node in 1..=width {
        toy.records[0].push((node, Normal));
        toy.records[node].push((hub, Normal));
    }
    toy.seed[hub] = Rare;
    let toy = toy.finish();
    assert!(toy.compute().iter().all(|&class| class == Rare));
}
