//! Phase-1 learning loop: feedback log -> fitted fusion -> candidates.
//! All offline (FakeExtractor/hash fallback), deterministic.
#![cfg(feature = "test-support")]

use lb_memory::auto_onto::{self, AutoVecDb, DraftOptions, FeedbackHit, HashExtractor};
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
    let (apple, _) = store
        .upsert_entity("Apple", "organization", &["Apple Inc".into()], None)
        .unwrap();
    let (tim, _) = store
        .upsert_entity("Tim Cook", "person", &[], None)
        .unwrap();
    store.link_mention(apple, m1, "Apple", 0.9, 14, 19, &meta).unwrap();
    store.link_mention(tim, m1, "Tim Cook", 0.95, 0, 8, &meta).unwrap();
    store
        .link_typed_relation(tim, apple, m1, "ceo of", 0.8, &meta)
        .unwrap();
}

fn fb_hit(id: &str, name: &str, v: f32, l: f32) -> FeedbackHit {
    FeedbackHit {
        id: id.into(),
        name: name.into(),
        kind: "concept".into(),
        v,
        l,
        trust: "draft".into(),
        alias: 0.0,
    }
}

#[test]
fn feedback_log_adjudicate_and_learn() {
    let store = Store::ephemeral().unwrap();
    seed(&store);
    let vecdb = AutoVecDb::open_ephemeral().unwrap();
    let mut ext = FakeExtractor::default();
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

    // Grounding writes a pending audit row.
    let g = auto_onto::ground_question(&store, &vecdb, &mut ext, "Who runs Apple?", 3).unwrap();
    assert!(g.feedback_id >= 0);
    let rows = auto_onto::list_feedback(&vecdb, 10).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].outcome, "pending");
    assert!(!rows[0].hits.is_empty());

    // Adjudicate it, then learn from fully controlled synthetic rows
    // whose labels consistently favor lexical over vector.
    assert!(auto_onto::adjudicate_feedback(&vecdb, g.feedback_id, "accepted", &["concept:apple".into()]).unwrap());
    assert!(!auto_onto::adjudicate_feedback(&vecdb, 99999, "accepted", &[]).unwrap());
    for i in 0..4 {
        let id = auto_onto::log_feedback(
            &vecdb,
            &format!("lexical query {i}"),
            &[
                fb_hit("concept:alpha", "Alpha", 0.9, 0.1),
                fb_hit("concept:beta", "Beta", 0.1, 0.9),
            ],
            "test",
            &auto_onto::FusionWeights::defaults(),
        )
        .unwrap();
        auto_onto::adjudicate_feedback(&vecdb, id, "accepted", &["concept:beta".into()]).unwrap();
    }
    let report = auto_onto::learn_weights(&vecdb).unwrap();
    assert!(report.n_feedback >= 4, "report: {report:?}");
    assert_eq!(report.train_accuracy, 1.0, "report: {report:?}");
    assert!(
        report.weights.w_lex > report.weights.w_vec,
        "lexical upweighted: {:?}",
        report.weights
    );

    // Grounding now fuses with the fitted weights and says so.
    let g2 = auto_onto::ground_question(&store, &vecdb, &mut ext, "Who runs Apple?", 3).unwrap();
    assert!(
        g2.steps.iter().any(|s| s.contains("learned fusion")),
        "steps: {:?}",
        g2.steps
    );
}

#[test]
fn candidates_and_aliases() {
    let store = Store::ephemeral().unwrap();
    seed(&store);
    let vecdb = AutoVecDb::open_ephemeral().unwrap();
    let mut hash = HashExtractor;

    // Unknown term in the question log -> draft proposal.
    auto_onto::log_feedback(&vecdb, "quuxcorp revenue outlook", &[], "test", &auto_onto::FusionWeights::defaults()).unwrap();
    let rep = auto_onto::mine_candidates(&store, &vecdb, 20).unwrap();
    assert_eq!(rep.n_questions, 1);
    assert!(
        rep.uncovered.iter().any(|(t, _)| t == "quuxcorp"),
        "uncovered: {:?}",
        rep.uncovered
    );
    // "revenue" is a covered metric cue only after drafting; without a
    // draft it is also uncovered — either way the unknown term shows up.

    // Draft, certify something never retrieved -> stale.
    let mut ext = FakeExtractor::default();
    auto_onto::draft_ontology(
        &store,
        &vecdb,
        &mut ext,
        &DraftOptions {
            top_entities: 10,
            include_metrics: false,
        },
    )
    .unwrap();
    assert!(auto_onto::certify(&store, "Tim Cook").unwrap());
    let rep = auto_onto::mine_candidates(&store, &vecdb, 20).unwrap();
    assert!(
        rep.stale_certified.iter().any(|n| n == "Tim Cook"),
        "stale: {:?}",
        rep.stale_certified
    );

    // Expert alias fires at grounding time and is audited in steps.
    let id = auto_onto::register_alias(&store, &vecdb, "fruitco", "Apple").unwrap();
    assert_eq!(id, "concept:apple");
    assert!(auto_onto::register_alias(&store, &vecdb, "nope", "Missing").is_err());
    let g = auto_onto::ground_question(&store, &vecdb, &mut hash, "fruitco results", 4).unwrap();
    assert_eq!(g.hits[0].name, "Apple", "hits: {:?}", g.hits);
    assert!(
        g.steps.iter().any(|s| s.contains("alias cue")),
        "steps: {:?}",
        g.steps
    );
}
