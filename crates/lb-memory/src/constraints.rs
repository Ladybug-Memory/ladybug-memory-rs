//! Constraint checks compiled to Cypher, run directly on LadybugDB.
//!
//! No RDF roundtrip: LinkML models (fetched with
//! `onto get --format linkml-yaml`, stored by [`Store`]) and already
//! imported OWL ontology graphs (their `DOMAIN` / `RANGE` edges) are
//! translated into violation queries over the memory graph
//! (`Entity` / `RelatesTo`). Step 2 (`onto validate`, next) only assembles
//! suites and reports what these queries return.
//!
//! Binding conventions (stored data is never rewritten — both sides are
//! normalized inside the query):
//!
//! - LinkML/OWL class `Person` matches `entity_type` case-insensitively
//!   (`toLower(e.entity_type)`), so `Person` finds `person`.
//! - Relation names drop separators after lowercasing: the slot
//!   `works_for`, the OWL label `works for` and the extracted edge
//!   `works-for` all normalize to `worksfor`.
//!
//! Three check kinds, each compiling to one query returning *violations*
//! (empty = the constraint holds):
//!
//! - [`EdgeCheck`]: an edge's endpoints must have the declared types
//!   (slot domain/range, OWL `DOMAIN`/`RANGE`).
//! - [`RequiredCheck`]: every entity of a type must have at least one
//!   such edge (`required: true`).
//! - [`CardinalityCheck`]: at most `max` such edges per entity
//!   (`multivalued: false` means at most one).
//!
//! The LinkML subset understood is classes with attributes plus top-level
//! slots (`range`, `domain`, `required`, `multivalued`). Scalar ranges
//! (`string`, `integer`, …) carry no edges and are skipped — the memory
//! graph has no scalar attributes to check them against.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result};
use lbug::{LogicalType, Value};
use serde::Deserialize;

use crate::store::Store;

// ---------------------------------------------------------------------------
// Normalization (both sides, inside the query)
// ---------------------------------------------------------------------------

/// Lowercase alphanumeric-only form: `works_for`, `works-for` and
/// `Works For` all become `worksfor`.
pub fn norm_relation(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

/// Class binding: LinkML `Person` and OWL local names match the
/// lowercased GLiNER labels (`person`).
pub fn norm_entity_type(s: &str) -> String {
    s.trim().to_lowercase()
}

/// Cypher fragment normalizing a stored relation name, for comparison
/// against the pre-normalized `$rel` parameter.
fn rel_norm(edge: &str) -> String {
    format!("replace(replace(replace(toLower({edge}.relation_type), ' ', ''), '_', ''), '-', '')")
}

// ---------------------------------------------------------------------------
// LinkML subset
// ---------------------------------------------------------------------------

/// The LinkML subset we enforce: named classes with attributes, plus
/// top-level slots. Everything else in the document is ignored.
#[derive(Debug, Deserialize, Default)]
struct LinkmlModel {
    #[serde(default)]
    classes: BTreeMap<String, ClassDef>,
    #[serde(default)]
    slots: BTreeMap<String, SlotDef>,
}

#[derive(Debug, Deserialize, Default)]
struct ClassDef {
    #[serde(default)]
    attributes: BTreeMap<String, SlotDef>,
}

#[derive(Debug, Deserialize, Default, Clone)]
struct SlotDef {
    range: Option<String>,
    domain: Option<String>,
    required: Option<bool>,
    multivalued: Option<bool>,
}

/// Scalar ranges carry no edges in the memory graph — there are no scalar
/// attributes to check them against — so they contribute no checks.
const SCALAR_RANGES: &[&str] = &[
    "string",
    "integer",
    "float",
    "double",
    "decimal",
    "boolean",
    "date",
    "datetime",
    "time",
    "date object",
    "uri",
    "uriorcurie",
    "ncname",
    "nodeidentifier",
    "jsonpath",
    "sparqlpath",
    "any",
];

fn is_scalar(range: &str) -> bool {
    SCALAR_RANGES.contains(&range.trim().to_lowercase().as_str())
}

fn parse_linkml(text: &str) -> Result<LinkmlModel> {
    serde_yaml::from_str(text).context("parsing LinkML model")
}

// ---------------------------------------------------------------------------
// Check suite
// ---------------------------------------------------------------------------

/// One relation-endpoint constraint: edges whose name normalizes to
/// `relation` must run from `src_types` to `dst_types` (either side empty
/// = unconstrained). `relation` keeps its declared spelling (`works_for`)
/// for descriptions; matching normalizes both sides (see [`norm_relation`]).
/// Built from slot domain/range and OWL `DOMAIN` / `RANGE` edges.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EdgeCheck {
    pub relation: String,
    pub src_types: Vec<String>,
    pub dst_types: Vec<String>,
}

/// Participation: every entity of `src_type` must have at least one
/// `relation` edge (`required: true`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequiredCheck {
    pub relation: String,
    pub src_type: String,
}

/// Cardinality: at most `max` `relation` edges per entity of `src_type`
/// (`multivalued: false` compiles to `max = 1`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CardinalityCheck {
    pub relation: String,
    pub src_type: String,
    pub max: i64,
}

/// One constraint source's checks: a LinkML model or an OWL ontology
/// graph. Step 2 concatenates suites and runs each compiled check.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConstraintSuite {
    /// Where the checks came from (`linkml:<key>`, `ontology:<graph>`).
    pub source: String,
    pub edge: Vec<EdgeCheck>,
    pub required: Vec<RequiredCheck>,
    pub cardinality: Vec<CardinalityCheck>,
}

impl ConstraintSuite {
    pub fn is_empty(&self) -> bool {
        self.edge.is_empty() && self.required.is_empty() && self.cardinality.is_empty()
    }

    pub fn len(&self) -> usize {
        self.edge.len() + self.required.len() + self.cardinality.len()
    }
}

fn sorted(mut v: Vec<String>) -> Vec<String> {
    v.sort();
    v.dedup();
    v
}

/// Translate a stored LinkML model into checks.
pub fn suite_from_linkml(key: &str, text: &str) -> Result<ConstraintSuite> {
    let model = parse_linkml(text)?;
    let mut suite = ConstraintSuite {
        source: format!("linkml:{key}"),
        ..Default::default()
    };
    let mut edge_seen = BTreeSet::new();
    let mut edge = |relation: &str, src: Vec<String>, dst: Vec<String>| {
        if norm_relation(relation).is_empty() || (src.is_empty() && dst.is_empty()) {
            return;
        }
        if edge_seen.insert((norm_relation(relation), src.clone(), dst.clone())) {
            suite.edge.push(EdgeCheck {
                relation: relation.to_string(),
                src_types: src,
                dst_types: dst,
            });
        }
    };

    // Top-level slots: domain/range as declared.
    for (name, slot) in &model.slots {
        let range = slot.range.as_deref().unwrap_or("");
        if range.is_empty() || is_scalar(range) {
            continue;
        }
        let src = slot
            .domain
            .as_deref()
            .map(|d| vec![norm_entity_type(d)])
            .unwrap_or_default();
        edge(name, src.clone(), vec![norm_entity_type(range)]);
        if slot.required == Some(true) {
            for s in &src {
                suite.required.push(RequiredCheck {
                    relation: name.clone(),
                    src_type: s.clone(),
                });
            }
        }
        if slot.multivalued == Some(false) {
            for s in &src {
                suite.cardinality.push(CardinalityCheck {
                    relation: name.clone(),
                    src_type: s.clone(),
                    max: 1,
                });
            }
        }
    }

    // Class attributes: the owning class is the domain.
    for (class, def) in &model.classes {
        let src = norm_entity_type(class);
        for (name, attr) in &def.attributes {
            let range = attr.range.as_deref().unwrap_or("");
            if range.is_empty() || is_scalar(range) {
                continue;
            }
            edge(name, vec![src.clone()], vec![norm_entity_type(range)]);
            if attr.required == Some(true) {
                suite.required.push(RequiredCheck {
                    relation: name.clone(),
                    src_type: src.clone(),
                });
            }
            if attr.multivalued == Some(false) {
                suite.cardinality.push(CardinalityCheck {
                    relation: name.clone(),
                    src_type: src.clone(),
                    max: 1,
                });
            }
        }
    }
    Ok(suite)
}

/// Translate an imported OWL ontology graph's `DOMAIN` / `RANGE` edges
/// into checks. Property binding prefers `rdfs:label` (natural language
/// like the extracted edge labels) over the IRI local name; classes bind
/// by label, else local name.
pub fn suite_from_ontology(store: &Store, graph: &str) -> Result<ConstraintSuite> {
    let rows: Vec<(Vec<Value>, bool)> = store.with_graph(graph, |conn| {
        // One query per edge kind: this Cypher dialect has no `type(r)`.
        let mut out = Vec::new();
        for (rel, is_domain) in [("DOMAIN", true), ("RANGE", false)] {
            let mut stmt = conn.prepare(&format!(
                "MATCH (p:OntologyProperty)-[:{rel}]->(c:OntologyClass) \
                 RETURN p.iri AS piri, p.label AS plabel, c.iri AS ciri, c.label AS clabel"
            ))?;
            out.extend(
                conn.execute(&mut stmt, vec![])?
                    .collect::<Vec<_>>()
                    .into_iter()
                    .map(|r| (r, is_domain)),
            );
        }
        Ok(out)
    })?;
    // ((normalized key, display name), (domains, ranges))
    let mut by_prop: BTreeMap<(String, String), (BTreeSet<String>, BTreeSet<String>)> =
        BTreeMap::new();
    for (row, is_domain) in &rows {
        let class = label_or_local(&string_cell(row, 2), &string_cell(row, 3));
        if class.is_empty() {
            continue;
        }
        let prop = label_or_local(&string_cell(row, 0), &string_cell(row, 1));
        if prop.is_empty() {
            continue;
        }
        let entry = by_prop.entry((norm_relation(&prop), prop)).or_default();
        if *is_domain {
            entry.0.insert(norm_entity_type(&class));
        } else {
            entry.1.insert(norm_entity_type(&class));
        }
    }
    let mut suite = ConstraintSuite {
        source: format!("ontology:{graph}"),
        ..Default::default()
    };
    for ((_, display), (src, dst)) in by_prop {
        if src.is_empty() && dst.is_empty() {
            continue;
        }
        suite.edge.push(EdgeCheck {
            relation: display,
            src_types: sorted(src.into_iter().collect()),
            dst_types: sorted(dst.into_iter().collect()),
        });
    }
    Ok(suite)
}

fn string_cell(row: &[Value], i: usize) -> String {
    row.get(i)
        .map(|v| match v {
            Value::String(s) => s.clone(),
            other => format!("{other:?}"),
        })
        .unwrap_or_default()
}

/// `rdfs:label` when present, else the IRI local name (after the last
/// `#` or `/`).
fn label_or_local(iri: &str, label: &str) -> String {
    if !label.trim().is_empty() {
        return label.trim().to_string();
    }
    iri.rsplit(['#', '/']).next().unwrap_or("").to_string()
}

// ---------------------------------------------------------------------------
// Compilation to Cypher (violation queries)
// ---------------------------------------------------------------------------

/// One check ready to run: `cypher` with `params` returns `columns` in
/// order, one row per violation (no rows = holds).
#[derive(Debug, Clone)]
pub struct CompiledCheck {
    /// Stable id (`edge:<relation>@<src>-><dst>`, …) for step-2 reporting.
    pub id: String,
    /// Human description of the constraint.
    pub description: String,
    pub cypher: String,
    pub params: Vec<(String, Value)>,
    pub columns: Vec<String>,
}

fn str_list(values: Vec<String>) -> Value {
    Value::List(
        LogicalType::String,
        values.into_iter().map(Value::String).collect(),
    )
}

fn side(cond_var: &str, types: &[String], param: &str) -> (String, Option<(String, Value)>) {
    if types.is_empty() {
        ("true".to_string(), None)
    } else {
        (
            format!("toLower({cond_var}.entity_type) IN ${param}"),
            Some((param.to_string(), str_list(types.to_vec()))),
        )
    }
}

/// Compile one edge-endpoint check.
pub fn compile_edge(check: &EdgeCheck) -> CompiledCheck {
    let (src_cond, src_param) = side("a", &check.src_types, "types");
    let (dst_cond, dst_param) = side("b", &check.dst_types, "dst_types");
    let mut params = vec![(
        "rel".to_string(),
        Value::String(norm_relation(&check.relation)),
    )];
    params.extend(src_param);
    params.extend(dst_param);
    let (src_d, dst_d) = (check.src_types.join("|"), check.dst_types.join("|"));
    CompiledCheck {
        id: format!("edge:{}@{src_d}->{dst_d}", norm_relation(&check.relation)),
        description: format!(
            "edges '{}' must run {} -> {}",
            check.relation,
            if src_d.is_empty() { "any" } else { &src_d },
            if dst_d.is_empty() { "any" } else { &dst_d },
        ),
        cypher: format!(
            "MATCH (a:Entity)-[r:RelatesTo]->(b:Entity) WHERE {} = $rel AND NOT ({} AND {}) \
             RETURN a.canonical_name AS src, a.entity_type AS src_type, \
                    r.relation_type AS relation, b.canonical_name AS dst, b.entity_type AS dst_type",
            rel_norm("r"),
            src_cond,
            dst_cond,
        ),
        params,
        columns: ["src", "src_type", "relation", "dst", "dst_type"]
            .into_iter()
            .map(str::to_string)
            .collect(),
    }
}

/// Compile one participation check.
pub fn compile_required(check: &RequiredCheck) -> CompiledCheck {
    CompiledCheck {
        id: format!(
            "required:{}@{}",
            norm_relation(&check.relation),
            check.src_type
        ),
        description: format!(
            "every '{}' must have at least one '{}' edge",
            check.src_type, check.relation,
        ),
        cypher: format!(
            "MATCH (a:Entity) WHERE toLower(a.entity_type) IN $types \
             OPTIONAL MATCH (a)-[r:RelatesTo]->() WHERE {} = $rel \
             WITH a, count(r) AS n WHERE n = 0 \
             RETURN a.canonical_name AS entity, a.entity_type AS entity_type",
            rel_norm("r"),
        ),
        params: vec![
            (
                "rel".to_string(),
                Value::String(norm_relation(&check.relation)),
            ),
            ("types".to_string(), str_list(vec![check.src_type.clone()])),
        ],
        columns: ["entity", "entity_type"]
            .into_iter()
            .map(str::to_string)
            .collect(),
    }
}

/// Compile one cardinality check.
pub fn compile_cardinality(check: &CardinalityCheck) -> CompiledCheck {
    CompiledCheck {
        id: format!(
            "cardinality:{}@{}<={}",
            norm_relation(&check.relation),
            check.src_type,
            check.max
        ),
        description: format!(
            "'{}' entities have at most {} '{}' edge(s)",
            check.src_type, check.max, check.relation,
        ),
        cypher: format!(
            "MATCH (a:Entity)-[r:RelatesTo]->() WHERE {} = $rel AND toLower(a.entity_type) IN $types \
             WITH a, count(r) AS n WHERE n > $max \
             RETURN a.canonical_name AS entity, a.entity_type AS entity_type, n AS edges",
            rel_norm("r"),
        ),
        params: vec![
            ("rel".to_string(), Value::String(norm_relation(&check.relation))),
            ("types".to_string(), str_list(vec![check.src_type.clone()])),
            ("max".to_string(), Value::Int64(check.max)),
        ],
        columns: ["entity", "entity_type", "edges"]
            .into_iter()
            .map(str::to_string)
            .collect(),
    }
}

/// Compile a whole suite, edge checks first.
pub fn compile_suite(suite: &ConstraintSuite) -> Vec<CompiledCheck> {
    let mut out = Vec::with_capacity(suite.len());
    out.extend(suite.edge.iter().map(compile_edge));
    out.extend(suite.required.iter().map(compile_required));
    out.extend(suite.cardinality.iter().map(compile_cardinality));
    out
}
