extern crate alloc;

use alloc::borrow::Cow;
use alloc::string::{String, ToString};

use crate::cfg::Cfg;
use crate::display::DisplayInstr;
use crate::edge::EdgeKind;
use crate::graph::store::NodeOrder;
use crate::region::{Handler, HandlerBody, HandlerKind, Region, RegionId};
use crate::test_util::golden::assert_golden;

use crate::TextError;

use super::parse_cfg_listing;

/// The instruction the CFG text form round trips: its own line, verbatim.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Line(String);

impl DisplayInstr for Line {
    fn mnemonic(&self) -> Cow<'_, str> {
        Cow::Borrowed(&self.0)
    }
}

/// Read a CFG whose instructions are their own lines.
fn parse(text: &str) -> Result<Cfg<Line>, TextError> {
    parse_cfg_listing(text, |line| Ok(Line(line.to_string())))
}

/// A CFG with a removed block, a labeled block, every edge shape the form
/// distinguishes, and a protected region with two handlers.
fn protected_cfg() -> Cfg<Line> {
    let mut cfg = Cfg::<Line>::new();
    let header = cfg.new_block();
    let removed = cfg.new_block();
    let handler = cfg.new_block();
    let filter = cfg.new_block();
    let exit = cfg.new_block();

    cfg.block_mut(cfg.entry())
        .push(Line("x = read()".to_string()));
    cfg.block_mut(cfg.entry())
        .push(Line("branch x".to_string()));
    cfg.block_mut(header).set_label("loop_header");
    cfg.block_mut(header).push(Line("y = x + 1".to_string()));
    cfg.block_mut(handler).push(Line("catch e".to_string()));
    cfg.block_mut(filter)
        .push(Line("e is Overflow".to_string()));
    cfg.block_mut(exit).push(Line("return y".to_string()));
    cfg.remove_block(removed);

    cfg.add_edge(cfg.entry(), header, EdgeKind::ConditionalTrue);
    cfg.add_edge(cfg.entry(), exit, EdgeKind::ConditionalFalse);
    cfg.add_edge(header, header, EdgeKind::Back);
    cfg.add_edge(header, handler, EdgeKind::ExceptionUnwind);
    cfg.add_region(Region {
        protected_blocks: [cfg.entry(), header].into_iter().collect(),
        handlers: alloc::vec![
            Handler {
                entry: handler,
                body: HandlerBody::known([handler]),
                kind: HandlerKind::Catch,
            },
            Handler {
                entry: handler,
                body: HandlerBody::Unknown,
                kind: HandlerKind::Filter {
                    filter_block: filter,
                },
            },
        ],
        parent: None,
    })
    .unwrap();
    cfg
}

#[test]
fn a_cfg_writes_blocks_edges_and_regions() {
    assert_golden(
        "text/cfg-protected-region.txt",
        &protected_cfg().to_listing(),
    );
}

#[test]
fn a_region_whose_parent_comes_later_reads_back() {
    // `region_mut` can make a region the child of one added after it; the
    // CFG stays valid, so its text must read back too.
    let mut original = protected_cfg();
    let outer = original
        .add_region(Region {
            protected_blocks: [original.entry()].into_iter().collect(),
            handlers: alloc::vec![],
            parent: None,
        })
        .unwrap();
    original.region_mut(RegionId::from_raw(0)).parent = Some(outer);
    assert_eq!(original.check_regions(), Ok(()));

    let parsed = parse(&original.to_listing()).expect("a later parent is a region");
    assert!(parsed.regions().eq(original.regions()));
}

#[test]
fn an_instruction_is_read_back_whatever_its_first_character() {
    // Each of these would read as something else on its own line: a comment,
    // a blank line, an edge, or plain indentation.
    let texts = [
        "#pragma once",
        "    x = 1",
        "\ty = 2",
        "  ",
        "-> bb1 true",
        "\u{20}literal",
        "\u{a0}",
        "\\u{20} is a spelled-out escape",
    ];
    let mut cfg = Cfg::<Line>::new();
    let entry = cfg.entry();
    for text in texts {
        cfg.block_mut(entry).push(Line(text.to_string()));
    }

    let written = cfg.to_listing();
    let parsed = parse(&written).expect("the writer emits its own grammar");
    assert_eq!(
        parsed.block(parsed.entry()).instructions(),
        cfg.block(entry).instructions()
    );
    assert_eq!(parsed.to_listing(), written);
}

#[test]
fn a_region_that_still_names_a_removed_block_is_written_without_it() {
    let mut cfg = Cfg::<Line>::new();
    let body = cfg.new_block();
    let doomed = cfg.new_block();
    let landing = cfg.new_block();
    let stray = cfg.new_block();
    cfg.add_region(Region {
        protected_blocks: [cfg.entry(), body, doomed].into_iter().collect(),
        handlers: alloc::vec![Handler {
            entry: landing,
            body: HandlerBody::known([landing, stray]),
            kind: HandlerKind::Catch,
        }],
        parent: None,
    })
    .unwrap();
    cfg.remove_block(doomed);
    cfg.remove_block(stray);

    let written = cfg.to_listing();
    let parsed = parse(&written).expect("a region lists only blocks the text declares");

    let mut compacted = cfg.clone();
    compacted.compact(NodeOrder::Insertion);
    let region = |cfg: &Cfg<Line>| cfg.region(RegionId::from_raw(0)).clone();
    // Compaction renumbers; the text form keeps the numbers, holes and all.
    assert_eq!(
        region(&parsed).protected_blocks,
        [cfg.entry(), body].into_iter().collect()
    );
    assert_eq!(
        region(&parsed).handlers[0].body,
        HandlerBody::known([landing])
    );
    assert_eq!(
        region(&compacted).protected_blocks.len(),
        region(&parsed).protected_blocks.len(),
        "the text form keeps what compaction keeps"
    );
    assert_eq!(parsed.to_listing(), written);
}
