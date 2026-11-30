//! Ontology flow tests: graph names, artifact selection, RDF parsing
//! and native-graph projection. All offline except `live_ohi_roundtrip`,
//! which needs network and is `#[ignore]`d (run with
//! `OHI_LIVE=1 cargo test --release -p lb-memory --test onto -- --ignored`).

use lb_memory::onto::{
    self, default_graph_name, graph_name_for_reference, parse_triples, sanitize_graph_name,
};
use lb_memory::store::Store;

const TURTLE: &str = r#"
@prefix owl: <http://www.w3.org/2002/07/owl#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .
@prefix ex: <https://example.org/onto#> .

<https://example.org/onto> a owl:Ontology ;
    owl:versionInfo "1.2.3" ;
    rdfs:label "Example ontology" .

ex:Person a owl:Class ;
    rdfs:label "Person" ;
    rdfs:comment "A human being" ;
    rdfs:subClassOf ex:Agent .

ex:Agent a owl:Class ;
    rdfs:label "Agent" .

ex:knows a owl:ObjectProperty ;
    rdfs:label "knows" ;
    rdfs:domain ex:Person ;
    rdfs:range ex:Agent .
"#;

fn foafish_triples() -> Vec<oxrdf::Triple> {
    parse_triples(TURTLE.as_bytes(), ohi::Format::OwlTurtle, None).expect("fixture parses")
}

#[test]
fn sanitize_graph_name_shapes() {
    assert_eq!(sanitize_graph_name("w3c/sosa"), "w3c_sosa");
    assert_eq!(sanitize_graph_name("w3c/sosa@2017"), "w3c_sosa_2017");
    assert_eq!(
        sanitize_graph_name("Friend of a Friend"),
        "friend_of_a_friend"
    );
    assert_eq!(sanitize_graph_name("9lives"), "g_9lives");
    assert_eq!(sanitize_graph_name("---"), "ontology");
    assert_eq!(sanitize_graph_name(""), "ontology");
    // Already clean names pass through untouched.
    assert_eq!(sanitize_graph_name("sosa"), "sosa");
    assert_eq!(sanitize_graph_name("my_onto2"), "my_onto2");
    // Long names truncate to 64 chars.
    assert_eq!(sanitize_graph_name(&"a".repeat(100)).len(), 64);
}

#[test]
fn graph_name_for_reference_shapes() {
    // References collapse to `{namespace}_{name}`; versions stay out so a
    // re-import refreshes one graph instead of scattering versions.
    assert_eq!(graph_name_for_reference("w3c/sosa"), "w3c_sosa");
    assert_eq!(graph_name_for_reference("w3c/sosa@2017"), "w3c_sosa");
    assert_eq!(
        graph_name_for_reference("w3c/sosa@2017-revision-2026-12-01"),
        "w3c_sosa"
    );
    assert_eq!(default_graph_name("w3c", "sosa"), "w3c_sosa");
    // URLs fall back to whole-string sanitizing.
    assert_eq!(
        graph_name_for_reference("https://example.org/pub/123"),
        sanitize_graph_name("https://example.org/pub/123")
    );
}

fn fixture_publication() -> ohi::Publication {
    // Minimal publication with an RDF artifact preferred over YAML ones.
    let text = serde_json::json!({
        "artifacts": [
            {
                "format": "linkml-yaml",
                "origin": "GENERATED",
                "roots": ["https://example.org/model.yaml"],
                "sha256": "00".repeat(32),
                "size_bytes": 10,
                "url": "https://example.org/model.yaml",
            },
            {
                "format": "owl-turtle",
                "origin": "UPSTREAM",
                "roots": ["https://example.org/onto.ttl"],
                "sha256": "11".repeat(32),
                "size_bytes": 20,
                "url": "https://example.org/onto.ttl",
            },
            {
                "format": "owl-rdfxml",
                "origin": "UPSTREAM",
                "roots": ["https://example.org/onto.owl"],
                "sha256": "22".repeat(32),
                "size_bytes": 30,
                "url": "https://example.org/onto.owl",
            },
        ],
        "authors": [{"name": "Example"}],
        "base_url": "https://example.org/pub/1",
        "dependencies": [],
        "description": "Example ontology",
        "keywords": [],
        "licenses": ["Apache-2.0"],
        "name": "example",
        "namespace": "example",
        "original_sources": [],
        "published_at": "2026-01-01T00:00:00Z",
        "publisher": "Example",
        "publishers": [{"name": "Example"}],
        "schema_version": 1,
        "title": "Example",
        "version": "1.0",
    });
    ohi::decode_publication(&text.to_string()).expect("fixture decodes")
}

#[test]
fn select_artifact_prefers_turtle_over_yaml_and_rdfxml() {
    let pub_ = fixture_publication();
    // Default: most faithful RDF artifact (turtle beats YAML and RDF/XML).
    let a = onto::select_artifact(&pub_, None).unwrap();
    assert_eq!(a.format, ohi::Format::OwlTurtle);
    // Explicit format is honored …
    let a = onto::select_artifact(&pub_, Some(ohi::Format::OwlRdfxml)).unwrap();
    assert_eq!(a.format, ohi::Format::OwlRdfxml);
    // … and missing formats name what *is* available.
    let err = onto::select_artifact(&pub_, Some(ohi::Format::ShaclTurtle)).unwrap_err();
    assert!(err.to_string().contains("owl-turtle"), "{err}");
}

#[test]
fn parse_rdf_and_header() {
    let triples = foafish_triples();
    assert_eq!(triples.len(), 13);
    let (iri, version) = onto::ontology_header(&triples);
    assert_eq!(iri.as_deref(), Some("https://example.org/onto"));
    assert_eq!(version.as_deref(), Some("1.2.3"));

    // RDF/XML parses too.
    let rdfxml = br#"<?xml version="1.0"?>
<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
         xmlns:rdfs="http://www.w3.org/2000/01/rdf-schema#"
         xmlns:owl="http://www.w3.org/2002/07/owl#">
  <owl:Ontology rdf:about="https://example.org/onto"/>
  <owl:Class rdf:about="https://example.org/onto#Agent"/>
</rdf:RDF>"#;
    let triples = parse_triples(rdfxml, ohi::Format::OwlRdfxml, None).expect("rdfxml parses");
    assert_eq!(triples.len(), 2);

    // Non-RDF formats are rejected with the importable list.
    let err = parse_triples(b"a: 1", ohi::Format::LinkmlYaml, None).unwrap_err();
    assert!(err.to_string().contains("owl-turtle"), "{err}");

    // Syntax errors surface.
    assert!(parse_triples(b"this is not turtle @@@", ohi::Format::OwlTurtle, None).is_err());
}

#[test]
fn import_projects_classes_properties_and_edges() {
    // Tempdir-backed (not ephemeral): `CREATE GRAPH` materializes graph
    // files next to the database, and :memory: would spill them into CWD.
    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("onto.lbdb").to_str().unwrap()).unwrap();
    let triples = foafish_triples();
    let imported = onto::import_triples(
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
    assert_eq!(imported.graph, "example");
    assert_eq!(imported.classes, 2); // Person, Agent
    assert_eq!(imported.properties, 1); // knows
    assert_eq!(imported.edges, 3); // SUBCLASS_OF + DOMAIN + RANGE

    // The projection is queryable in its graph …
    let rows = store
        .with_graph("example", |conn| {
            let mut stmt = conn.prepare(
                "MATCH (c:OntologyClass) RETURN c.iri AS iri, c.label AS label ORDER BY iri",
            )?;
            Ok(conn.execute(&mut stmt, vec![])?.collect::<Vec<_>>())
        })
        .unwrap();
    assert_eq!(rows.len(), 2);

    // … and listed as a native graph (memory tables are filtered out).
    let names: Vec<String> = store
        .list_graphs()
        .unwrap()
        .into_iter()
        .map(|g| g.name)
        .collect();
    assert!(names.contains(&"example".to_string()), "{names:?}");
    assert!(!names.contains(&"Memory".to_string()), "{names:?}");
    assert!(!names.contains(&"Entity".to_string()), "{names:?}");

    // … and registered in `main` with its artifact metadata.
    let listed = onto::list_ontologies(&store).unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].graph, "example");
    assert_eq!(
        listed[0].ontology_iri.as_deref(),
        Some("https://example.org/onto")
    );
    assert_eq!(listed[0].version.as_deref(), Some("1.2.3"));
    assert_eq!(listed[0].source_url, "https://example.org/onto.ttl");

    // Re-importing without `--replace` errors instead of doubling nodes.
    let again = onto::import_triples(
        &store,
        "example",
        &triples,
        &onto::OntologyMeta {
            ontology_iri: Some("https://example.org/onto".into()),
            version: Some("1.2.3".into()),
            source_url: "https://example.org/onto.ttl".into(),
            sha256: "ab".repeat(32),
        },
    );
    assert!(again.is_err(), "expected already-imported error");

    // Drop removes the graph and forgets its registry row.
    onto::drop_ontology_graph(&store, "example").unwrap();
    let names: Vec<String> = store
        .list_graphs()
        .unwrap()
        .into_iter()
        .map(|g| g.name)
        .collect();
    assert!(!names.contains(&"example".to_string()), "{names:?}");
    assert!(onto::list_ontologies(&store).unwrap().is_empty());
}

/// End-to-end against ohi.dev: search, inspect, download FOAF, project.
/// Needs network; run explicitly:
/// `OHI_LIVE=1 cargo test --release -p lb-memory --test onto -- --ignored`
#[test]
#[ignore]
fn live_ohi_roundtrip() {
    if std::env::var("OHI_LIVE").unwrap_or_default() != "1" {
        return;
    }
    let result = onto::search("friend of a friend", 1, 5).unwrap();
    assert!(!result.hits.is_empty());
    eprintln!(
        "first hit: {}/{}@{}",
        result.hits[0].namespace, result.hits[0].name, result.hits[0].version
    );

    let reference = format!(
        "{}/{}@{}",
        result.hits[0].namespace, result.hits[0].name, result.hits[0].version
    );
    let pub_ = onto::inspect(&reference).unwrap();
    let artifact = onto::select_artifact(&pub_, None).unwrap().clone();
    eprintln!("artifact: {} ({})", artifact.url, artifact.format);
    let bytes = onto::download(&artifact).unwrap();
    assert!(!bytes.is_empty());
    let triples =
        onto::parse_triples(&bytes, artifact.format, Some(artifact.url.as_str())).unwrap();
    assert!(!triples.is_empty());

    let dir = tempfile::tempdir().unwrap();
    let store = Store::open(dir.path().join("onto-live.lbdb").to_str().unwrap()).unwrap();
    let graph = graph_name_for_reference(&reference);
    let (ontology_iri, header_version) = onto::ontology_header(&triples);
    let imported = onto::import_triples(
        &store,
        &graph,
        &triples,
        &onto::OntologyMeta {
            ontology_iri,
            version: header_version.or(Some(pub_.version.clone())),
            source_url: artifact.url.clone(),
            sha256: artifact.sha256.clone(),
        },
    )
    .unwrap();
    eprintln!(
        "graph {graph}: {} classes, {} properties, {} edges",
        imported.classes, imported.properties, imported.edges
    );
    assert!(imported.classes > 0);
}
