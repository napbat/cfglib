//! Integration tests: dominator-tree queries and recomputation after an edit.

use cfglib::{BlockId, Cfg, DominatorTree, EdgeKind};

/// `entry -> head`, `head -> {left, right} -> join`, `join -> head`, and
/// `head -> exit`.
fn diamond_loop() -> (Cfg<u32>, [BlockId; 6]) {
    let mut cfg = Cfg::<u32>::new();
    let entry = cfg.entry();
    let [head, left, right, join, exit] = [(); 5].map(|()| cfg.new_block());
    cfg.add_edge(entry, head, EdgeKind::Fallthrough);
    cfg.add_edge(head, left, EdgeKind::ConditionalTrue);
    cfg.add_edge(head, right, EdgeKind::ConditionalFalse);
    cfg.add_edge(left, join, EdgeKind::Fallthrough);
    cfg.add_edge(right, join, EdgeKind::Fallthrough);
    cfg.add_edge(join, head, EdgeKind::Back);
    cfg.add_edge(head, exit, EdgeKind::SwitchCase);
    (cfg, [entry, head, left, right, join, exit])
}

#[test]
fn the_tree_answers_ancestry_levels_and_common_dominators() {
    let (cfg, [entry, head, left, right, join, exit]) = diamond_loop();
    let dom = DominatorTree::compute(&cfg);

    assert_eq!(dom.idom(entry), None);
    assert_eq!(dom.idom(join), Some(head), "neither arm dominates the join");
    assert!(dom.dominates(head, join));
    assert!(dom.strictly_dominates(entry, exit));
    assert!(!dom.dominates(left, join));
    assert_eq!(dom.level(entry), Some(0));
    assert_eq!(dom.level(join), Some(2));

    assert_eq!(dom.nearest_common_dominator(left, right), Some(head));
    assert_eq!(dom.nearest_common_dominator(left, left), Some(left));
    assert_eq!(
        dom.nearest_common_dominator_among([left, right, exit]),
        Some(head)
    );
    assert_eq!(dom.nearest_common_dominator_among([join]), Some(join));

    assert_eq!(dom.preorder()[0], entry);
    assert_eq!(dom.subtree(head).len(), cfg.block_count() - 1);
    assert_eq!(
        dom.children(head).collect::<Vec<_>>(),
        [left, right, join, exit],
        "children come in ascending index order"
    );
}

#[test]
fn updating_after_an_edit_reports_the_blocks_whose_idom_changed() {
    let (mut cfg, [entry, head, left, right, join, exit]) = diamond_loop();
    let before = DominatorTree::compute(&cfg);

    // A second way into the join from the entry takes it out from under the
    // head: the head no longer dominates the join.
    cfg.add_edge(entry, join, EdgeKind::SwitchCase);
    let mut after = before.clone();
    let mut changed = Vec::new();
    after.apply_updates_in(
        &mut DominatorScratch::default(),
        &cfg,
        &[DominatorUpdate::Insert {
            from: entry,
            to: join,
        }],
        &mut changed,
    );

    assert_eq!(after, DominatorTree::compute(&cfg));
    assert_eq!(after.idom(join), Some(entry));
    assert_eq!(changed, [join]);
    for unchanged in [head, left, right, exit] {
        assert_eq!(after.idom(unchanged), before.idom(unchanged));
    }
}

use cfglib::{
    DominanceFrontiers, DominatorScratch, DominatorUpdate, NodeId, PostDominatorTree,
    control_dependence_graph,
};
use std::collections::BTreeSet;

/// `entry -> head`, a diamond `head -> {left, right} -> join`, the back edge
/// `join -> head`, and the exit `head -> exit`.
struct DiamondLoop {
    cfg: Cfg<u32>,
    head: BlockId,
    left: BlockId,
    right: BlockId,
    join: BlockId,
    exit: BlockId,
}

fn frontier_diamond_loop() -> DiamondLoop {
    let mut cfg = Cfg::<u32>::new();
    let entry = cfg.entry();
    let [head, left, right, join, exit] = [(); 5].map(|()| cfg.new_block());
    cfg.add_edge(entry, head, EdgeKind::Fallthrough);
    cfg.add_edge(head, left, EdgeKind::ConditionalTrue);
    cfg.add_edge(head, right, EdgeKind::ConditionalFalse);
    cfg.add_edge(left, join, EdgeKind::Fallthrough);
    cfg.add_edge(right, join, EdgeKind::Fallthrough);
    cfg.add_edge(join, head, EdgeKind::Back);
    cfg.add_edge(head, exit, EdgeKind::SwitchCase);
    DiamondLoop {
        cfg,
        head,
        left,
        right,
        join,
        exit,
    }
}

fn per_query(dominators: &DominatorTree, cfg: &Cfg<u32>, block: BlockId) -> BTreeSet<BlockId> {
    let mut out = Vec::new();
    dominators.frontier(cfg, block, &mut out);
    out.into_iter().collect()
}

#[test]
fn the_table_and_the_per_query_frontier_state_one_rule() {
    let DiamondLoop {
        cfg,
        head,
        left,
        right,
        join,
        exit,
    } = frontier_diamond_loop();
    let dominators = DominatorTree::compute(&cfg);
    let table = DominanceFrontiers::compute(&cfg, &dominators);

    for block in cfg.block_ids() {
        assert_eq!(
            table
                .frontier(block)
                .iter()
                .copied()
                .collect::<BTreeSet<_>>(),
            per_query(&dominators, &cfg, block),
            "frontier of {block:?}"
        );
    }
    assert_eq!(table.frontier(left), [join]);
    assert_eq!(table.frontier(right), [join]);
    assert_eq!(table.frontier(join), [head]);
    assert_eq!(
        table.frontier(head),
        [head],
        "a loop header is its own frontier"
    );
    assert_eq!(table.frontier(exit), []);
}

#[test]
fn an_iterated_frontier_is_the_closure_of_the_table() {
    let DiamondLoop {
        cfg,
        head,
        left,
        join,
        ..
    } = frontier_diamond_loop();
    let dominators = DominatorTree::compute(&cfg);
    let table = DominanceFrontiers::compute(&cfg, &dominators);

    let mut closure: BTreeSet<BlockId> = BTreeSet::new();
    let mut pending = vec![left];
    while let Some(block) = pending.pop() {
        for &next in table.frontier(block) {
            if closure.insert(next) {
                pending.push(next);
            }
        }
    }

    let mut scratch = DominatorScratch::default();
    let mut placed = Vec::new();
    dominators.iterated_frontier_in(&mut scratch, &cfg, [left], None, &mut placed);
    assert_eq!(placed.iter().copied().collect::<BTreeSet<_>>(), closure);
    assert_eq!(closure, BTreeSet::from([join, head]));

    let only_the_header = |block: BlockId| block == head;
    dominators.iterated_frontier_in(
        &mut scratch,
        &cfg,
        [left],
        Some(&only_the_header),
        &mut placed,
    );
    assert!(
        placed.is_empty(),
        "a rejected join is neither placed nor explored, so the header stays out"
    );
}

#[test]
fn the_post_dominance_frontier_lists_the_branches_that_decide_a_block() {
    let DiamondLoop {
        cfg,
        head,
        left,
        right,
        join,
        exit,
    } = frontier_diamond_loop();
    let post = PostDominatorTree::compute(&cfg);
    let dependences = control_dependence_graph(&cfg, &post);

    for block in cfg.block_ids() {
        let mut sources = Vec::new();
        post.frontier(&cfg, block, &mut sources);
        let from_graph: BTreeSet<BlockId> = dependences
            .predecessors(NodeId::from_index(block.index()))
            .map(|controller| dependences[controller])
            .collect();
        assert_eq!(
            sources.iter().copied().collect::<BTreeSet<_>>(),
            from_graph,
            "control-dependence sources of {block:?}"
        );
    }

    let mut sources = Vec::new();
    post.frontier(&cfg, left, &mut sources);
    assert_eq!(sources, [head]);
    post.frontier(&cfg, right, &mut sources);
    assert_eq!(sources, [head]);
    post.frontier(&cfg, exit, &mut sources);
    assert!(
        sources.is_empty(),
        "the only exit runs whatever the header decides"
    );
    post.frontier(&cfg, join, &mut sources);
    assert_eq!(
        sources,
        [head],
        "the loop keeps running until the header exits"
    );

    let mut decided = Vec::new();
    post.iterated_frontier_in(
        &mut DominatorScratch::default(),
        &cfg,
        [left, right],
        None,
        &mut decided,
    );
    assert_eq!(decided, [head]);
}
