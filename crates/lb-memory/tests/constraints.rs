//! Step-1 tests: LinkML parsing, suite derivation (LinkML + OWL),
//! Cypher compilation, and execution against a fixture memory graph.
//! No network, no model.

use lb_memory::constraints::{
    compile_edge, compile_suite, norm_entity_type, norm_relation, suite_from_linkml,
    suite_from_ontology, CompiledCheck, EdgeCheck,
};
use lb_memory::onto;
use lb_memory::store::{EdgeMeta, Store};

const LINKML: &str = r#"
name: org-model
classes:
  Person:
    attributes:
      employer:
        range: Organization
        multivalued: false
  Organization: {}
slots:
  works_for:
    domain: Person
    range: Organization
    required: true
  knows:
    domain: Person
    range: Agent
"#;

#[test]
fn normalization_binds_all_spellings() {
    assert_eq!(norm_relation("works_for"), "worksfor");
    assert_eq!(norm_relation("works-for"), "worksfor");
    assert_eq!(norm_relation("Works For"), "worksfor");
    assert_eq!(norm_relation("knows"), "knows");
    assert_eq!(norm_entity_type("Person"), "person");
    assert_eq!(norm_entity_type("  Organization "), "organization");
}

#[test]
fn linkml_suite_derivation() {
    let suite = suite_from_linkml("org", LINKML).unwrap();
    assert_eq!(suite.source, "linkml:org");

    // One edge check per class-typed slot/attribute, deduped.
    let mut edges: Vec<_> = suite
        .edge
        .iter()
        .map(|e| (e.relation.clone(), e.src_types.clone(), e.dst_types.clone()))
        .collect();
    edges.sort();
    assert_eq!(
        edges,
        vec![
            (
                "employer".to_string(),
                vec!["person".to_string()],
                vec!["organization".to_string()]
            ),
            (
                "knows".to_string(),
                vec!["person".to_string()],
                vec!["agent".to_string()]
            ),
            (
                "works_for".to_string(),
                vec!["person".to_string()],
                vec!["organization".to_string()]
            ),
        ]
    );

    // required: true participates; multivalued: false caps at one.
    assert_eq!(suite.required.len(), 1);
    assert_eq!(suite.required[0].relation, "works_for");
    assert_eq!(suite.required[0].src_type, "person");
    assert_eq!(suite.cardinality.len(), 1);
    assert_eq!(suite.cardinality[0].relation, "employer");
    assert_eq!(suite.cardinality[0].max, 1);
}

#[test]
fn linkml_rejects_garbage() {
    assert!(suite_from_linkml("bad", "not: [valid").is_err());
    // A model with only scalar attributes yields no checks, not an error.
    let s = suite_from_linkml(
        "flat",
        "name: flat\nclasses:\n  Person:\n    attributes:\n      name:\n        range: string\n",
    )
    .unwrap();
    assert!(s.is_empty());
}

#[test]
fn ontology_suite_derivation() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("onto.lbdb").to_str().unwrap()).unwrap();
    // Same TURTLE fixture as the onto tests: knows has domain Person,
    // range Agent (plus SUBCLASS_OF/DOMAIN/RANGE structure).
    let triples =
        onto::parse_triples(onto_fixture().as_bytes(), ohi::Format::OwlTurtle, None).unwrap();
    onto::import_triples(
        &store,
        "example",
        &triples,
        &onto::OntologyMeta {
            ontology_iri: Some("https://example.org/onto".into()),
            version: Some("1.2.3".into()),
            source_url: "https://example.org/onto.ttl".into(),
            sha256: "ab".repeat(32),
        },
    )
    .unwrap();
    let suite = suite_from_ontology(&store, "example").unwrap();
    assert_eq!(suite.source, "ontology:example");
    assert_eq!(suite.edge.len(), 1);
    assert_eq!(suite.edge[0].relation, "knows");
    assert_eq!(suite.edge[0].src_types, vec!["person".to_string()]);
    assert_eq!(suite.edge[0].dst_types, vec!["agent".to_string()]);
    assert!(suite.required.is_empty() && suite.cardinality.is_empty());
}

fn onto_fixture() -> String {
    r#"
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix ex: <https://example.org/onto#> .

<https://example.org/onto> a owl:Ontology ;
    owl:versionInfo "1.2.3" .

ex:Person a owl:Class .
ex:Agent a owl:Class .
ex:knows a owl:ObjectProperty ;
    rdfs:label "knows" ;
    rdfs:domain ex:Person ;
    rdfs:range ex:Agent .
"#
    .to_string()
}

/// Fixture memory graph: Alice/Bob are people, Eve an agent, Acme/Globex
/// organizations. Planted violations: Alice knows Acme (knows wants an
/// agent), Bob has no works_for edge (required), Alice has two employer
/// edges (at most one).
fn fixture_store() -> (tempfile::TempDir, Store) {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("mem.lbdb").to_str().unwrap()).unwrap();
    let meta = EdgeMeta::default();
    let alice = store.upsert_entity("Alice", "person", &[], None).unwrap().0;
    let bob = store.upsert_entity("Bob", "person", &[], None).unwrap().0;
    let eve = store.upsert_entity("Eve", "agent", &[], None).unwrap().0;
    let acme = store
        .upsert_entity("Acme", "organization", &[], None)
        .unwrap()
        .0;
    let globex = store
        .upsert_entity("Globex", "organization", &[], None)
        .unwrap()
        .0;
    let link = |a, b, rel: &str| store.link_typed_relation(a, b, 1, rel, 0.9, &meta).unwrap();
    link(alice, acme, "knows"); // violation: Acme is no agent
    link(alice, eve, "knows"); // fine
    link(alice, acme, "works for"); // fine (matches works_for)
    link(alice, acme, "employer"); // fine alone…
    link(alice, globex, "employer"); // …but two employers violate max 1
    let _ = bob;
    (dir, store)
}

fn run(store: &Store, check: &CompiledCheck) -> Vec<Vec<lbug::Value>> {
    let params: Vec<(&str, lbug::Value)> = check
        .params
        .iter()
        .map(|(k, v)| (k.as_str(), v.clone()))
        .collect();
    store.run_params(&check.cypher, params).unwrap()
}

fn cell(row: &[lbug::Value], i: usize) -> String {
    match &row[i] {
        lbug::Value::String(s) => s.clone(),
        lbug::Value::Int64(n) => n.to_string(),
        other => format!("{other:?}"),
    }
}

#[test]
fn edge_check_finds_endpoint_violations() {
    let (_dir, store) = fixture_store();
    let suite = suite_from_linkml("org", LINKML).unwrap();
    let compiled: Vec<_> = compile_suite(&suite)
        .into_iter()
        .map(|c| (c.id.clone(), c))
        .collect();

    // knows: Alice -> Acme only (Eve is a proper agent).
    let rows = run(
        &store,
        &compiled
            .iter()
            .find(|(id, _)| id.starts_with("edge:knows"))
            .unwrap()
            .1,
    );
    assert_eq!(rows.len(), 1);
    assert_eq!(cell(&rows[0], 0), "Alice");
    assert_eq!(cell(&rows[0], 3), "Acme");

    // works_for: Alice -> Acme matches person -> organization.
    let rows = run(
        &store,
        &compiled
            .iter()
            .find(|(id, _)| id.starts_with("edge:worksfor"))
            .unwrap()
            .1,
    );
    assert!(rows.is_empty(), "{rows:?}");
}

#[test]
fn spelling_variants_match() {
    // Stored edges say "works for"; the LinkML slot says works_for.
    // (Covered above, but pin the normalization explicitly.)
    let (_dir, store) = fixture_store();
    let check = EdgeCheck {
        relation: "works-for".to_string(),
        src_types: vec!["person".to_string()],
        dst_types: vec!["organization".to_string()],
    };
    let rows = run(&store, &compile_edge(&check));
    assert!(rows.is_empty());
}

#[test]
fn required_and_cardinality_checks() {
    let (_dir, store) = fixture_store();
    let suite = suite_from_linkml("org", LINKML).unwrap();
    let compiled = compile_suite(&suite);

    let rows = run(
        &store,
        compiled
            .iter()
            .find(|c| c.id.starts_with("required:"))
            .unwrap(),
    );
    assert_eq!(rows.len(), 1);
    assert_eq!(cell(&rows[0], 0), "Bob");

    let rows = run(
        &store,
        compiled
            .iter()
            .find(|c| c.id.starts_with("cardinality:"))
            .unwrap(),
    );
    assert_eq!(rows.len(), 1);
    assert_eq!(cell(&rows[0], 0), "Alice");
    assert_eq!(cell(&rows[0], 2), "2");
}

#[test]
fn model_store_roundtrip() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("m.lbdb").to_str().unwrap()).unwrap();
    onto::store_model(
        &store,
        "org",
        "linkml-yaml",
        LINKML,
        "https://example.org/m.yaml",
        "aa",
    )
    .unwrap();
    let models = onto::list_models(&store).unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].graph, "org");
    assert_eq!(models[0].media_type, "linkml-yaml");
    assert!(store.constraint_model("org").unwrap().is_some());
    onto::drop_ontology_graph(&store, "org").unwrap();
    assert!(onto::list_models(&store).unwrap().is_empty());
}

#[test]
fn model_store_rejects_unparsable_linkml() {
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("m.lbdb").to_str().unwrap()).unwrap();
    assert!(onto::store_model(&store, "bad", "linkml-yaml", "not: [valid", "u", "s").is_err());
}
