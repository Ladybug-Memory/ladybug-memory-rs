//! Auto-ontology tests: draft -> list -> ground -> certify -> eval.
//! All offline (FakeExtractor without an embedder -> hashed fallback).
#![cfg(feature = "test-support")]

use lb_memory::auto_onto::{
    self, AutoVecDb, DraftOptions, HashExtractor,
};
use lb_memory::model::FakeExtractor;
use lb_memory::store::{EdgeMeta, Store};
use lb_memory::types::{Category, MemoryStatus, Provenance};

fn seed(store: &Store) {
    let meta = EdgeMeta::default();
    let m1 = store
        .insert_memory(
            "Tim Cook runs Apple as CEO.",
            Category::Work,
            "u",
            "p",
            "",
            7,
            MemoryStatus::Active,
            &Provenance::default(),
        )
        .unwrap();
    let m2 = store
        .insert_memory(
            "Apple revenue grew 10 percent last quarter.",
            Category::Work,
            "u",
            "p",
            "",
            6,
            MemoryStatus::Active,
            &Provenance::default(),
        )
        .unwrap();
    let (apple, _) = store
        .upsert_entity("Apple", "organization", &["Apple Inc".into()], None)
        .unwrap();
    let (tim, _) = store
        .upsert_entity("Tim Cook", "person", &[], None)
        .unwrap();
    store.link_mention(apple, m1, "Apple", 0.9, 14, 19, &meta).unwrap();
    store.link_mention(tim, m1, "Tim Cook", 0.95, 0, 8, &meta).unwrap();
    store.link_mention(apple, m2, "Apple", 0.9, 0, 5, &meta).unwrap();
    store
        .link_typed_relation(tim, apple, m1, "ceo of", 0.8, &meta)
        .unwrap();
}

#[test]
fn draft_list_ground_certify_eval() {
    let store = Store::ephemeral().unwrap();
    seed(&store);
    let vecdb = AutoVecDb::open_ephemeral().unwrap();
    let mut ext = FakeExtractor::default();

    let report = auto_onto::draft_ontology(
        &store,
        &vecdb,
        &mut ext,
        &DraftOptions {
            top_entities: 10,
            include_metrics: true,
        },
    )
    .unwrap();
    assert!(report.concepts >= 3, "concepts: {report:?}");
    assert!(report.relationships >= 1, "rels: {report:?}");
    assert!(report.groundings >= 1, "groundings: {report:?}");
    assert!(report.metrics >= 1, "metrics (revenue cue): {report:?}");

    // Idempotent re-draft: same counts, no dupes.
    let again = auto_onto::draft_ontology(
        &store,
        &vecdb,
        &mut ext,
        &DraftOptions {
            top_entities: 10,
            include_metrics: true,
        },
    )
    .unwrap();
    assert_eq!(again.concepts, report.concepts);

    // Expert judgment survives re-draft (no demotion to draft).
    assert!(auto_onto::certify(&store, "Apple").unwrap());
    auto_onto::draft_ontology(
        &store,
        &vecdb,
        &mut ext,
        &DraftOptions {
            top_entities: 10,
            include_metrics: true,
        },
    )
    .unwrap();
    let certified = auto_onto::list_concepts(&store, Some("certified")).unwrap();
    assert!(certified.iter().any(|c| c.name == "Apple"));

    let concepts = auto_onto::list_concepts(&store, None).unwrap();
    assert!(concepts.iter().any(|c| c.name == "Apple"));
    assert!(concepts.iter().any(|c| c.name == "Tim Cook"));

    let g = auto_onto::ground_question(&store, &vecdb, &mut ext, "Who runs Apple?", 5).unwrap();
    assert!(!g.hits.is_empty(), "grounding hits");
    assert!(g.hits.iter().any(|h| h.name == "Apple"), "hits: {:?}", g.hits);
    assert!(!g.cypher.is_empty() && !g.sql.is_empty());
    assert!(!g.steps.is_empty(), "auditable steps");

    // Certified entries outrank drafts on a re-ground.
    let g2 = auto_onto::ground_question(&store, &vecdb, &mut ext, "Apple revenue", 5).unwrap();
    assert_eq!(g2.hits[0].name, "Apple");

    // Eval: self-consistency golden set (each entry retrieves itself).
    let mut cases: Vec<(String, String)> = Vec::new();
    for c in auto_onto::list_concepts(&store, None).unwrap() {
        cases.push((c.name.clone(), c.id.clone()));
    }
    for m in auto_onto::list_metrics(&store, None).unwrap() {
        cases.push((m.name.clone(), m.id.clone()));
    }
    let eval = auto_onto::eval_grounding(&vecdb, &mut ext, &cases, 3).unwrap();
    assert!(eval.vector_recall >= 0.5, "eval: {eval:?}");
}

/// Multi-hop grounding: a 3-edge governed chain plus a time window and a
/// trust filter must all survive into both sketches.
#[test]
fn three_hop_with_time_and_trust_filter() {
    let store = Store::ephemeral().unwrap();
    auto_onto::ensure_auto_schema(&store).unwrap();
    for name in ["Alpha", "Beta", "Gamma", "Delta"] {
        store
            .run_cypher(&format!(
                "CREATE (c:AutoConcept {{id: 'concept:{n}', name: '{n}', definition: 'type {n}', \
                 domain: '{d}', grain: 'type', trust: 'draft', sources: '[]', synonyms: '[]'}})",                n = name.to_lowercase(),
                d = name.to_lowercase(),
            ))
            .unwrap();
    }
    for (a, rel, b) in [
        ("alpha", "rel_ab", "beta"),
        ("beta", "rel_bc", "gamma"),
        ("gamma", "rel_cd", "delta"),
    ] {
        store
            .run_cypher(&format!(
                "MATCH (u:AutoConcept), (v:AutoConcept) WHERE u.id = 'concept:{a}' AND v.id = 'concept:{b}' \
                 CREATE (u)-[:CONCEPT_RELATES {{relation_type: '{rel}', confidence: 0.9, sources: '[]'}}]->(v)"
            ))
            .unwrap();
    }
    let vecdb = AutoVecDb::open_ephemeral().unwrap();
    let mut hash = HashExtractor;
    for name in ["alpha", "beta", "gamma", "delta"] {
        let emb = auto_onto::embed_text(&mut hash, &format!("concept {name} type {name}")).unwrap();
        vecdb.upsert("concept", &format!("concept:{name}"), name, &format!("type {name}"), &emb).unwrap();
    }

    let g = auto_onto::ground_question(
        &store,
        &vecdb,
        &mut hash,
        "alpha beta gamma delta before 2020",
        4,
    )
    .unwrap();
    assert_eq!(g.hits.len(), 4, "hits: {:?}", g.hits);
    // Three governed hops, one RelatesTo pattern each.
    assert_eq!(g.cypher.matches("RelatesTo]->").count(), 3, "cypher: {}", g.cypher);
    // Time window pushed onto every hop.
    assert!(g.cypher.contains("valid_from") && g.cypher.contains("2020-01-01"), "cypher: {}", g.cypher);
    assert_eq!(g.sql.matches("JOIN rel_RelatesTo").count(), 3, "sql: {}", g.sql);
    assert!(g.steps.iter().any(|s| s.contains("3-hop")), "steps: {:?}", g.steps);
    assert!(g.steps.iter().any(|s| s.contains("time filter")), "steps: {:?}", g.steps);

    // Trust pushdown: only certified survives; none certified -> drafts + warning.
    let g2 = auto_onto::ground_question(
        &store,
        &vecdb,
        &mut hash,
        "certified alpha beta",
        4,
    )
    .unwrap();
    assert!(g2.warnings.iter().any(|w| w.contains("certified")), "warnings: {:?}", g2.warnings);
    assert!(auto_onto::certify(&store, "alpha").unwrap());
    let g3 = auto_onto::ground_question(
        &store,
        &vecdb,
        &mut hash,
        "certified alpha beta",
        4,
    )
    .unwrap();
    assert!(g3.hits.iter().all(|h| h.trust == "certified"), "hits: {:?}", g3.hits);
    assert!(g3.hits.iter().any(|h| h.name == "alpha"));
}

/// Native HNSW serves the semantic kNN; SQLite keeps the symbolic side
/// (cues/FTS/fallback). Skipped gracefully when the extension is
/// unreachable (offline), where the SQLite cache covers grounding.
#[test]
fn native_vector_index_serves_grounding() {
    let store = Store::ephemeral().unwrap();
    seed(&store);
    if !auto_onto::ensure_vector_extension(&store) {
        return;
    }
    let vecdb = AutoVecDb::open_ephemeral().unwrap();
    let mut hash = HashExtractor;
    auto_onto::draft_ontology(
        &store,
        &vecdb,
        &mut hash,
        &DraftOptions {
            top_entities: 10,
            include_metrics: true,
        },
    )
    .unwrap();
    assert!(auto_onto::ensure_vector_index(&store));
    // Node property round-trips through the native index.
    let probe =
        auto_onto::embed_text(&mut hash, "Apple: Instance of 'organization' mentioned 2 times in memory")
            .unwrap();
    let rows =
        auto_onto::query_native_vectors(&store, "AutoConcept", "auto_concept_embedding_idx", &probe, 3)
            .unwrap();
    assert!(!rows.is_empty());
    assert_eq!(rows[0].0, "concept:apple", "rows: {rows:?}");
    // Grounding prefers the native path and says so in its steps.
    let g = auto_onto::ground_question(&store, &vecdb, &mut hash, "Who runs Apple?", 3).unwrap();
    assert!(!g.hits.is_empty());
    assert!(
        g.steps.iter().any(|s| s.contains("native-hnsw")),
        "steps: {:?}",
        g.steps
    );
}
