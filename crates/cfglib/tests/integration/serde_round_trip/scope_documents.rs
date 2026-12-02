//! Scope graphs and the statistics of their resolution: what an incremental
//! indexer persists so a later process resolves names without rebuilding the
//! graph.

use core::cmp::Ordering;

use cfglib::{
    EdgeRef, EdgeView, GraphView, PathSearchStats, Scope, ScopeDatum, ScopeDatumId, ScopeEdgeId,
    ScopeGraph, ScopeGraphPathLabel, ScopeGraphQuery, ScopeId, ScopeIndexConfig, ScopePath,
    ScopeQuery, ScopeReference, ScopeResolutionIndex,
};
use serde_json::json;

use crate::serde_round_trip::json::{document, load, round_trip};

type Names = ScopeGraph<String, String, String, String, String>;

/// Name lookup through `parent` and `import` edges, matching data of the
/// `value` relation by name, with declarations shadowing imports and imports
/// shadowing enclosing scopes.
struct NameLookup;

fn rank(label: &ScopeGraphPathLabel<'_, String>) -> u8 {
    match label {
        ScopeGraphPathLabel::Declaration => 0,
        ScopeGraphPathLabel::Edge(name) if name.as_str() == "import" => 1,
        ScopeGraphPathLabel::Edge(_) => 2,
    }
}

impl ScopeGraphQuery<String, String, String, String, String> for NameLookup {
    type State = ();

    fn initial_state(&self, _graph: &Names, _input: &ScopeQuery<'_, String>) -> Self::State {}

    fn step(
        &self,
        _graph: &Names,
        _input: &ScopeQuery<'_, String>,
        _path: &ScopePath,
        _state: &Self::State,
        edge: EdgeRef<'_, ScopeId, ScopeEdgeId, String>,
    ) -> Option<Self::State> {
        matches!(edge.data().as_str(), "parent" | "import").then_some(())
    }

    fn accepts(
        &self,
        graph: &Names,
        input: &ScopeQuery<'_, String>,
        _path: &ScopePath,
        _state: &Self::State,
        datum: ScopeDatumId,
    ) -> bool {
        let candidate = graph.datum(datum);
        candidate.relation() == "value" && candidate.data() == input.data()
    }

    fn compare_labels(
        &self,
        _graph: &Names,
        _input: &ScopeQuery<'_, String>,
        left: ScopeGraphPathLabel<'_, String>,
        right: ScopeGraphPathLabel<'_, String>,
    ) -> Option<Ordering> {
        Some(rank(&left).cmp(&rank(&right)))
    }
}

/// A module with an import scope, a body that sees both, one reference that
/// resolves locally, one through the parent, one through the import, one to
/// nothing, and an edge that was added and removed.
fn names() -> Names {
    let mut graph = Names::new();
    let module = graph.add_scope("module".to_owned());
    let imports = graph.add_scope("imports".to_owned());
    let body = graph.add_scope("body".to_owned());
    graph.add_edge(body, module, "parent".to_owned());
    graph.add_edge(body, imports, "import".to_owned());
    let withdrawn = graph.add_edge(imports, module, "parent".to_owned());
    graph.remove_edge(withdrawn);

    graph.add_datum(module, "value".to_owned(), "outer".to_owned());
    graph.add_datum(module, "type".to_owned(), "Outer".to_owned());
    graph.add_datum(imports, "value".to_owned(), "package".to_owned());
    graph.add_datum(body, "value".to_owned(), "item".to_owned());
    for name in ["item", "outer", "package", "Outer", "missing"] {
        graph.add_reference(body, name.to_owned());
    }
    graph
}

/// What every reference of `graph` resolves to, and which references point at
/// each datum: the analysis a consumer would run on a loaded graph.
fn resolutions(graph: &Names) -> (Vec<Vec<ScopeDatumId>>, Vec<Vec<cfglib::ScopeReferenceId>>) {
    let index = ScopeResolutionIndex::compute(graph, &NameLookup, ScopeIndexConfig::default());
    let targets = graph
        .reference_ids()
        .map(|reference| {
            index
                .resolution(reference)
                .candidates()
                .iter()
                .map(cfglib::ScopeResolutionCandidate::datum)
                .collect()
        })
        .collect();
    let users = (0..graph.datum_count())
        .map(ScopeDatumId::from_index)
        .map(|datum| index.references_to(datum).to_vec())
        .collect();
    (targets, users)
}

#[test]
fn a_scope_graph_decodes_equal_and_resolves_every_reference_like_the_original() {
    let original = names();
    let decoded: Names = round_trip(&original);
    assert_eq!(decoded, original);

    let (targets, users) = resolutions(&original);
    assert_eq!(resolutions(&decoded), (targets.clone(), users));
    let resolved: Vec<_> = targets.iter().map(Vec::len).collect();
    assert_eq!(
        resolved,
        [1, 1, 1, 0, 0],
        "the fixture resolves what it should: {targets:?}"
    );
}

#[test]
fn a_scope_graph_keeps_its_removed_edge_slot_and_adjacency() {
    let original = names();
    let decoded: Names = round_trip(&original);

    assert_eq!(decoded.graph().node_count(), original.graph().node_count());
    assert_eq!(decoded.graph().edge_count(), original.graph().edge_count());
    assert_eq!(decoded.edge_bound(), original.edge_bound());
    assert!(
        decoded.edge_bound() > decoded.graph().edge_count(),
        "the removed edge keeps its slot"
    );
    for scope in original.node_ids() {
        assert_eq!(
            decoded.scope(scope).payload(),
            original.scope(scope).payload()
        );
        assert_eq!(
            decoded.outgoing(scope).collect::<Vec<_>>(),
            original.outgoing(scope).collect::<Vec<_>>()
        );
        assert_eq!(
            decoded.incoming(scope).collect::<Vec<_>>(),
            original.incoming(scope).collect::<Vec<_>>()
        );
        assert_eq!(decoded.scope_data(scope), original.scope_data(scope));
        assert_eq!(
            decoded.scope_references(scope),
            original.scope_references(scope)
        );
    }
}

#[test]
fn a_decoded_scope_graph_keeps_growing_and_resolving_like_the_original() {
    let mut original = names();
    let mut decoded: Names = round_trip(&original);
    for graph in [&mut original, &mut decoded] {
        let body = graph.node_ids().last().expect("the fixture has scopes");
        graph.add_datum(body, "value".to_owned(), "missing".to_owned());
        graph.add_reference(body, "outer".to_owned());
    }
    assert_eq!(decoded, original);
    assert_eq!(resolutions(&decoded), resolutions(&original));
    let (targets, _) = resolutions(&decoded);
    assert_eq!(
        targets[3],
        [],
        "Outer is a type, the lookup asks for values"
    );
    assert_eq!(targets[4].len(), 1, "missing now resolves to the new datum");
}

#[test]
fn the_pieces_of_a_scope_graph_round_trip_on_their_own() {
    let graph = names();
    for scope in graph.node_ids() {
        let decoded: Scope<String> = round_trip(graph.scope(scope));
        assert_eq!(&decoded, graph.scope(scope));
        assert_eq!(round_trip(&scope), scope);
    }
    for datum in (0..graph.datum_count()).map(ScopeDatumId::from_index) {
        let decoded: ScopeDatum<String, String> = round_trip(graph.datum(datum));
        assert_eq!(&decoded, graph.datum(datum));
        assert_eq!(round_trip(&datum), datum);
    }
    for reference in graph.reference_ids() {
        let decoded: ScopeReference<String> = round_trip(graph.reference(reference));
        assert_eq!(&decoded, graph.reference(reference));
        assert_eq!(round_trip(&reference), reference);
    }
    for edge in graph.edge_ids() {
        assert_eq!(round_trip(&edge), edge);
    }
}

#[test]
fn path_search_statistics_round_trip_and_load_a_document_with_the_retired_retention_flag() {
    let stats = PathSearchStats {
        expanded_path_count: 3,
        complete_path_count: 2,
        path_length_limited: true,
        path_count_limited: false,
    };
    assert_eq!(round_trip(&stats), stats);
    assert_eq!(
        document(&stats),
        json!({
            "expanded_path_count": 3,
            "complete_path_count": 2,
            "path_length_limited": true,
            "path_count_limited": false,
        })
    );
    // A document written while the retention bound existed still loads.
    let written_before = json!({
        "expanded_path_count": 3,
        "complete_path_count": 2,
        "path_length_limited": true,
        "path_count_limited": false,
        "complete_path_count_limited": false,
    });
    assert_eq!(load::<PathSearchStats>(written_before).ok(), Some(stats));
}
