//! Ontology search + download via the ohi.dev catalog, projected into
//! native Ladybug property graphs.
//!
//! This ports the `ohi` CLI flows (`search`, then `get`) into `lbm`, and
//! the projection mirrors ontobug's `project_ontology` — classes and
//! properties with `SUBCLASS_OF` / `EQUIVALENT_CLASS` / `DOMAIN` / `RANGE`
//! edges — except the tables live in a **native graph** created with
//! `CREATE GRAPH <ontology>` instead of ontobug's shared triple tables:
//!
//! ```text
//! lbm onto search sensors
//! lbm onto get w3c/sosa@2017 --graph sosa
//! lbm onto list
//! lbm onto drop sosa
//! ```
//!
//! Graph schemas (`USE GRAPH <name>` first):
//!
//! - `OntologyClass(id, iri, label, comment, namespace, graph)`
//! - `OntologyProperty(id, iri, kind, label, comment, rangeDatatypes, namespace, graph)`
//! - `Ontology(id, iri, version, sourceUrl, sha256, retrievedAt)`
//! - `SUBCLASS_OF / EQUIVALENT_CLASS (OntologyClass -> OntologyClass)`
//! - `DOMAIN / RANGE (OntologyProperty -> OntologyClass)`
//!
//! RDF artifacts (`owl-turtle`, `owl-rdfxml`, `rdfs-turtle`,
//! `shacl-turtle`) project into the graph; `linkml-yaml` stores the model
//! text for Cypher-native constraint checks (see `crate::constraints`) —
//! validation runs on LadybugDB, never on an RDF export. Ossie YAML is
//! rejected (no constraint mapping).

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{anyhow, Context, Result};
use lbug::{Connection, Value};
use oxrdf::{NamedOrBlankNode, Term, Triple};

pub use ohi::{Artifact, Format, Publication, SearchHit, SearchRequest, SearchResult};

use crate::store::Store;

// ---------------------------------------------------------------------------
// Catalog: search / inspect / download (the `ohi` flows)
// ---------------------------------------------------------------------------

/// Search ohi.dev publications. `page` is 1-based; `per_page` is capped at 250.
pub fn search(query: &str, page: i64, per_page: i64) -> Result<SearchResult> {
    let client = ohi::CatalogClient::new();
    let request = SearchRequest {
        page: Some(page.max(1)),
        per_page: Some(per_page.clamp(1, 250)),
        ..SearchRequest::new(query.to_string())
    };
    client
        .search(&request)
        .map_err(|e| anyhow!("ohi search failed: {e}"))
}

/// Fetch publication metadata for an ontology reference
/// (`namespace/name[@version]`) or an absolute publication URL.
pub fn inspect(target: &str) -> Result<Publication> {
    let client = ohi::CatalogClient::new();
    client
        .inspect(target)
        .map_err(|e| anyhow!("ohi inspect failed: {e}"))
}

/// Download one artifact file, verifying its SHA-256 against the catalog.
pub fn download(artifact: &Artifact) -> Result<Vec<u8>> {
    let client = ohi::CatalogClient::new();
    let bytes = client
        .get(&artifact.url)
        .map_err(|e| anyhow!("ohi download failed: {e}"))?;
    let digest = sha256_hex(&bytes);
    if digest != artifact.sha256 {
        return Err(anyhow!(
            "checksum mismatch for {}: catalog says {}, downloaded {}",
            artifact.url,
            artifact.sha256,
            digest
        ));
    }
    Ok(bytes)
}

fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// RDF-parseable artifacts, most faithful first. Everything else the
/// catalog may add (LinkML, Ossie, …) names no triples, so it sorts last.
const FORMAT_PREFERENCE: &[Format] = &[
    Format::OwlTurtle,
    Format::OwlRdfxml,
    Format::RdfsTurtle,
    Format::ShaclTurtle,
];

fn formats_list(pub_: &Publication) -> String {
    pub_.artifacts
        .iter()
        .map(|a| a.format.to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Pick the artifact to import: the requested `--format`, else the most
/// faithful RDF artifact the publication offers.
pub fn select_artifact(pub_: &Publication, format: Option<Format>) -> Result<&Artifact> {
    if let Some(want) = format {
        return pub_
            .artifacts
            .iter()
            .find(|a| a.format == want)
            .with_context(|| {
                format!(
                    "publication {} has no {want} artifact (has: {})",
                    pub_.base_url,
                    formats_list(pub_)
                )
            });
    }
    FORMAT_PREFERENCE
        .iter()
        .find_map(|f| pub_.artifacts.iter().find(|a| &a.format == f))
        .with_context(|| {
            format!(
                "publication {} has no RDF artifact (has: {})",
                pub_.base_url,
                formats_list(pub_)
            )
        })
}

// ---------------------------------------------------------------------------
// Graph names: `CREATE GRAPH <ontology>`
// ---------------------------------------------------------------------------

/// The charset a native graph name must fit: `[A-Za-z_][A-Za-z0-9_]*`
/// (`main` is reserved). Anything else — `w3c/sosa@2017`, FOAF's full
/// title — is sanitized into this form, or rejected with `--graph` named
/// as the fix.
pub fn sanitize_graph_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_underscore = true; // trim leading separators
    for c in name.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            prev_underscore = false;
        } else if !prev_underscore {
            out.push('_');
            prev_underscore = true;
        }
    }
    let mut out = out.trim_matches('_').to_string();
    if out.is_empty() {
        out = "ontology".to_string();
    }
    if !out.starts_with(|c: char| c.is_ascii_alphabetic()) {
        out = format!("g_{out}");
    }
    out.truncate(64);
    out
}

/// Default graph for a publication: `{namespace}_{name}`, sanitized
/// (`w3c/sosa` → `w3c_sosa`). Versions stay out of the name on purpose:
/// re-importing a newer release with `--replace` refreshes one graph
/// instead of scattering one graph per version.
pub fn default_graph_name(namespace: &str, name: &str) -> String {
    sanitize_graph_name(&format!("{namespace}_{name}"))
}

/// Default graph for a `get` reference: an `ns/name[@version]` reference
/// behaves like [`default_graph_name`]; a URL falls back to sanitizing
/// the whole string.
pub fn graph_name_for_reference(reference: &str) -> String {
    let base = reference.split('@').next().unwrap_or(reference);
    match base.split_once('/') {
        Some((ns, name)) if !ns.is_empty() && !name.is_empty() && !reference.contains("://") => {
            default_graph_name(ns, name)
        }
        _ => sanitize_graph_name(reference),
    }
}

// ---------------------------------------------------------------------------
// RDF parsing
// ---------------------------------------------------------------------------

fn rdf_format(format: Format) -> Result<oxrdfio::RdfFormat> {
    use oxrdfio::RdfFormat as F;
    match format {
        Format::OwlTurtle | Format::RdfsTurtle | Format::ShaclTurtle => Ok(F::Turtle),
        Format::OwlRdfxml => Ok(F::RdfXml),
        other => Err(anyhow!(
            "{other} is not RDF and cannot be projected into a property graph \
             (importable: owl-turtle, owl-rdfxml, rdfs-turtle, shacl-turtle)"
        )),
    }
}

/// Parse artifact bytes into triples. `base_iri` (usually the artifact
/// URL) resolves relative IRIs; unparseable documents error out.
pub fn parse_triples(bytes: &[u8], format: Format, base_iri: Option<&str>) -> Result<Vec<Triple>> {
    use oxrdfio::RdfParser;
    let fmt = rdf_format(format)?;
    let parser = RdfParser::from_format(fmt);
    let parser = match base_iri {
        Some(base) => parser
            .with_base_iri(base)
            .with_context(|| format!("bad base IRI {base}"))?,
        None => parser,
    };
    let triples = parser
        .for_slice(bytes)
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|e| anyhow!("RDF syntax: {e}"))?;
    Ok(triples
        .into_iter()
        .map(|q| Triple {
            subject: q.subject,
            predicate: q.predicate,
            object: q.object,
        })
        .collect())
}

// ---------------------------------------------------------------------------
// Property-graph projection (mirrors ontobug's `project_ontology`)
// ---------------------------------------------------------------------------

const RDF_TYPE: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#type";
const RDF_PROPERTY: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#Property";
const RDFS_CLASS: &str = "http://www.w3.org/2000/01/rdf-schema#Class";
const RDFS_LABEL: &str = "http://www.w3.org/2000/01/rdf-schema#label";
const RDFS_COMMENT: &str = "http://www.w3.org/2000/01/rdf-schema#comment";
const RDFS_DOMAIN: &str = "http://www.w3.org/2000/01/rdf-schema#domain";
const RDFS_RANGE: &str = "http://www.w3.org/2000/01/rdf-schema#range";
const OWL_CLASS: &str = "http://www.w3.org/2002/07/owl#Class";
const OWL_OBJECT_PROPERTY: &str = "http://www.w3.org/2002/07/owl#ObjectProperty";
const OWL_DATATYPE_PROPERTY: &str = "http://www.w3.org/2002/07/owl#DatatypeProperty";
const OWL_ANNOTATION_PROPERTY: &str = "http://www.w3.org/2002/07/owl#AnnotationProperty";
const OWL_EQUIVALENT_CLASS: &str = "http://www.w3.org/2002/07/owl#equivalentClass";
const OWL_SUBCLASS_OF: &str = "http://www.w3.org/2000/01/rdf-schema#subClassOf";
const OWL_ONTOLOGY: &str = "http://www.w3.org/2002/07/owl#Ontology";
const OWL_VERSION_IRI: &str = "http://www.w3.org/2002/07/owl#versionIRI";
const OWL_VERSION_INFO: &str = "http://www.w3.org/2002/07/owl#versionInfo";
const SDO_DOMAIN_INCLUDES: &str = "http://schema.org/domainIncludes";
const SDO_RANGE_INCLUDES: &str = "http://schema.org/rangeIncludes";
const XSD_NS: &str = "http://www.w3.org/2001/XMLSchema#";

fn subj_iri(t: &Triple) -> Option<String> {
    match &t.subject {
        NamedOrBlankNode::NamedNode(n) => Some(n.as_str().to_owned()),
        _ => None,
    }
}

fn iri_of(term: &Term) -> Option<String> {
    match term {
        Term::NamedNode(n) => Some(n.as_str().to_owned()),
        _ => None,
    }
}

fn literal_of(term: &Term) -> Option<String> {
    match term {
        Term::Literal(l) => Some(l.value().to_owned()),
        _ => None,
    }
}

/// The namespace of a term IRI: up to and including its last `#`, `/` or
/// `:` past the scheme ("" for blank labels and bare hosts). Same rule as
/// ontobug, so cross-tool Cypher recipes agree.
fn namespace_of(iri: &str) -> String {
    match iri.rfind(['#', '/', ':']) {
        Some(i) if i >= 8 => iri[..i + 1].to_owned(),
        _ => String::new(),
    }
}

/// Stable node id inside one graph's projection. The graph prefix keeps
/// ids unique if projections are ever merged; same scheme as ontobug.
fn content_id(graph: &str, iri: &str) -> String {
    format!("{graph}\u{1f}{iri}")
}

fn exec(conn: &Connection, cypher: &str, params: Vec<(&str, Value)>) -> Result<Vec<Vec<Value>>> {
    let mut stmt = conn.prepare(cypher)?;
    Ok(conn.execute(&mut stmt, params)?.collect())
}

fn create_ignoring_exists(conn: &Connection, ddl: &str) -> Result<()> {
    match exec(conn, ddl, vec![]) {
        Ok(_) => Ok(()),
        Err(e) if e.to_string().contains("already exists") => Ok(()),
        Err(e) => Err(e),
    }
}

const ONTOLOGY_DDL: &[&str] = &[
    "CREATE NODE TABLE IF NOT EXISTS OntologyClass(id STRING PRIMARY KEY, iri STRING, label STRING, comment STRING, namespace STRING, graph STRING)",
    "CREATE NODE TABLE IF NOT EXISTS OntologyProperty(id STRING PRIMARY KEY, iri STRING, kind STRING, label STRING, comment STRING, rangeDatatypes STRING, namespace STRING, graph STRING)",
    "CREATE NODE TABLE IF NOT EXISTS Ontology(id STRING PRIMARY KEY, iri STRING, version STRING, sourceUrl STRING, sha256 STRING, retrievedAt TIMESTAMP)",
    "CREATE REL TABLE IF NOT EXISTS SUBCLASS_OF(FROM OntologyClass TO OntologyClass)",
    "CREATE REL TABLE IF NOT EXISTS EQUIVALENT_CLASS(FROM OntologyClass TO OntologyClass)",
    "CREATE REL TABLE IF NOT EXISTS DOMAIN(FROM OntologyProperty TO OntologyClass)",
    "CREATE REL TABLE IF NOT EXISTS RANGE(FROM OntologyProperty TO OntologyClass)",
];

/// What an import records on its `Ontology` metadata node.
#[derive(Debug, Clone, Default)]
pub struct OntologyMeta {
    /// The `owl:Ontology` IRI the document declares (when exactly one).
    pub ontology_iri: Option<String>,
    /// `owl:versionIRI`, else `owl:versionInfo`, else the catalog version.
    pub version: Option<String>,
    /// The artifact URL the bytes came from.
    pub source_url: String,
    /// SHA-256 of the downloaded bytes (already verified).
    pub sha256: String,
}

/// One registered ontology graph and the artifact it came from.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct OntologySummary {
    /// Native graph name.
    pub graph: String,
    /// The `owl:Ontology` IRI the graph's artifact declares.
    pub ontology_iri: Option<String>,
    /// The version recorded at import.
    pub version: Option<String>,
    /// The artifact URL the bytes came from.
    pub source_url: String,
    /// SHA-256 of the downloaded bytes.
    pub sha256: String,
}

/// Every imported ontology, from the `OntologyGraph` registry in `main`
/// (no graph switching — one query). Graphs dropped out-of-band
/// (`DROP GRAPH` by hand) leave their row behind until `onto drop`.
pub fn list_ontologies(store: &Store) -> Result<Vec<OntologySummary>> {
    Ok(store
        .ontology_graphs()?
        .into_iter()
        .map(|r| OntologySummary {
            graph: r.graph,
            ontology_iri: (!r.iri.is_empty()).then_some(r.iri),
            version: (!r.version.is_empty()).then_some(r.version),
            source_url: r.source_url,
            sha256: r.sha256,
        })
        .collect())
}

/// One stored LinkML constraint model.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ModelSummary {
    /// Constraint key (same defaulting as ontology graphs).
    pub graph: String,
    /// Catalog format (`linkml-yaml`).
    pub media_type: String,
    /// The artifact URL the bytes came from.
    pub source_url: String,
    /// SHA-256 of the downloaded bytes.
    pub sha256: String,
}

/// Every stored LinkML model.
pub fn list_models(store: &Store) -> Result<Vec<ModelSummary>> {
    Ok(store
        .constraint_models()?
        .into_iter()
        .map(|r| ModelSummary {
            graph: r.graph,
            media_type: r.media_type,
            source_url: r.source_url,
            sha256: r.sha256,
        })
        .collect())
}

/// Store a downloaded LinkML model under `graph` (no graph is created —
/// models translate to Cypher checks at validate time).
pub fn store_model(
    store: &Store,
    graph: &str,
    media_type: &str,
    content: &str,
    source_url: &str,
    sha256: &str,
) -> Result<()> {
    // Fail fast on models the check compiler cannot read.
    crate::constraints::suite_from_linkml(graph, content)?;
    store.upsert_constraint_model(graph, media_type, content, source_url, sha256)
}

/// Drop a native graph and forget its registry row. Missing graphs are a
/// no-op for the registry half; a missing *graph* still errors unless the
/// row was already stale (dropped out-of-band), in which case only the
/// row is cleaned.
pub fn drop_ontology_graph(store: &Store, graph: &str) -> Result<()> {
    match store.drop_graph(graph) {
        Ok(()) => {}
        Err(e) if e.to_string().contains("does not exist") => {}
        Err(e) => return Err(e),
    }
    store.remove_ontology_graph(graph)?;
    // Models own no graph; forgetting the row is the whole drop.
    store.remove_constraint_model(graph)?;
    Ok(())
}

/// What projecting one artifact's triples built.
#[derive(Debug, Clone, Default)]
pub struct OntologyImport {
    /// The native graph holding the projection.
    pub graph: String,
    /// The `owl:Ontology` IRI the document declares (when exactly one).
    pub ontology_iri: Option<String>,
    /// The version recorded on the `Ontology` node.
    pub version: Option<String>,
    pub classes: usize,
    pub properties: usize,
    /// `SUBCLASS_OF` + `EQUIVALENT_CLASS` + `DOMAIN` + `RANGE` edges.
    pub edges: usize,
}

/// Read the `owl:Ontology` header: the declared IRI (when exactly one)
/// and its version (`owl:versionIRI`, else `owl:versionInfo`).
pub fn ontology_header(triples: &[Triple]) -> (Option<String>, Option<String>) {
    let mut onts = BTreeSet::new();
    let mut version_iri = None;
    let mut version_info = None;
    for t in triples {
        let p = t.predicate.as_str();
        if p == RDF_TYPE && matches!(&t.object, Term::NamedNode(n) if n.as_str() == OWL_ONTOLOGY) {
            if let Some(s) = subj_iri(t) {
                onts.insert(s);
            }
        } else if p == OWL_VERSION_IRI && version_iri.is_none() {
            version_iri = iri_of(&t.object);
        } else if p == OWL_VERSION_INFO && version_info.is_none() {
            version_info = literal_of(&t.object);
        }
    }
    let iri = if onts.len() == 1 {
        onts.into_iter().next()
    } else {
        None
    };
    (iri, version_iri.or(version_info))
}

/// Project triples into `graph`: `CREATE GRAPH` (when missing), the
/// `Ontology*` schema, class/property nodes (with stubs for edge
/// endpoints no graph projected), the four edge kinds, the `Ontology`
/// metadata node, and the `OntologyGraph` registry row in `main`.
/// Never drops: re-importing into a graph that already holds an ontology
/// errors out instead of doubling nodes (callers implement `--replace`
/// by dropping the graph first).
pub fn import_triples(
    store: &Store,
    graph: &str,
    triples: &[Triple],
    meta: &OntologyMeta,
) -> Result<OntologyImport> {
    if meta.source_url.is_empty() {
        return Err(anyhow!("source_url is required"));
    }
    if meta.sha256.is_empty() {
        return Err(anyhow!("sha256 is required (download verifies it)"));
    }
    // Never drops: callers implement `--replace` by dropping the graph
    // first (see `lbm onto get --replace`). Re-importing into a graph
    // that already holds an ontology errors out instead of doubling
    // nodes — imports are keyed by stable ids, not MERGEd.
    store.ensure_graph(graph)?;
    let imported = store.with_graph(graph, |conn| {
        // A fresh graph has no `Ontology` table yet — that "does not
        // exist" error just means "nothing imported".
        let prior = match exec(
            conn,
            "MATCH (o:Ontology) RETURN o.sha256 AS sha LIMIT 1",
            vec![],
        ) {
            Ok(rows) => rows,
            Err(e) if e.to_string().contains("does not exist") => Vec::new(),
            Err(e) => return Err(e),
        };
        if !prior.is_empty() {
            return Err(anyhow!(
                "graph '{graph}' already holds an ontology; drop it first \
                 (`lbm onto drop {graph}`) or re-import with `--replace`"
            ));
        }
        import_on(conn, graph, triples, meta)
    })?;
    store.upsert_ontology_graph(
        &imported.graph,
        imported.ontology_iri.as_deref().unwrap_or(""),
        imported.version.as_deref().unwrap_or(""),
        &meta.source_url,
        &meta.sha256,
    )?;
    Ok(imported)
}

#[allow(clippy::too_many_lines)]
fn import_on(
    conn: &Connection,
    graph: &str,
    triples: &[Triple],
    meta: &OntologyMeta,
) -> Result<OntologyImport> {
    for ddl in ONTOLOGY_DDL {
        // `IF NOT EXISTS` covers engines that accept it; the fallback
        // covers the ones that only error on duplicates.
        if exec(conn, ddl, vec![]).is_err() {
            create_ignoring_exists(conn, &ddl.replace(" IF NOT EXISTS", ""))?;
        }
    }

    // Declarations first, so labels/comments only attach to declared terms.
    let mut classes: BTreeMap<String, (String, String)> = BTreeMap::new();
    let mut props: BTreeMap<String, (String, String, String)> = BTreeMap::new();
    let mut datatypes: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for t in triples {
        let Some(s) = subj_iri(t) else {
            continue;
        };
        if t.predicate.as_str() != RDF_TYPE {
            continue;
        }
        let Some(o) = iri_of(&t.object) else {
            continue;
        };
        match o.as_str() {
            RDFS_CLASS | OWL_CLASS => {
                classes.entry(s).or_default();
            }
            OWL_OBJECT_PROPERTY => {
                props
                    .entry(s)
                    .or_insert_with(|| ("object".into(), String::new(), String::new()));
            }
            OWL_DATATYPE_PROPERTY => {
                props
                    .entry(s)
                    .or_insert_with(|| ("datatype".into(), String::new(), String::new()));
            }
            OWL_ANNOTATION_PROPERTY => {
                props
                    .entry(s)
                    .or_insert_with(|| ("annotation".into(), String::new(), String::new()));
            }
            RDF_PROPERTY => {
                props
                    .entry(s)
                    .or_insert_with(|| ("property".into(), String::new(), String::new()));
            }
            _ => {}
        }
    }
    for t in triples {
        let (p, o) = (t.predicate.as_str(), &t.object);
        if p != RDFS_LABEL && p != RDFS_COMMENT {
            continue;
        }
        let (Some(s), Some(v)) = (subj_iri(t), literal_of(o)) else {
            continue;
        };
        if p == RDFS_LABEL {
            if let Some(c) = classes.get_mut(&s) {
                if c.0.is_empty() {
                    c.0 = v;
                }
            } else if let Some(pr) = props.get_mut(&s) {
                if pr.1.is_empty() {
                    pr.1 = v;
                }
            }
        } else if let Some(c) = classes.get_mut(&s) {
            if c.1.is_empty() {
                c.1 = v;
            }
        } else if let Some(pr) = props.get_mut(&s) {
            if pr.2.is_empty() {
                pr.2 = v;
            }
        }
    }

    // Edges: (predicate-group, from-iri, to-iri).
    let mut subclass = Vec::new();
    let mut equiv = Vec::new();
    let mut domain = Vec::new();
    let mut range = Vec::new();
    for t in triples {
        let (Some(s), p) = (subj_iri(t), t.predicate.as_str()) else {
            continue;
        };
        let is_edge = matches!(
            p,
            OWL_SUBCLASS_OF
                | OWL_EQUIVALENT_CLASS
                | RDFS_DOMAIN
                | RDFS_RANGE
                | SDO_DOMAIN_INCLUDES
                | SDO_RANGE_INCLUDES
        );
        if !is_edge {
            continue;
        }
        let Some(o) = iri_of(&t.object) else {
            continue;
        };
        match p {
            OWL_SUBCLASS_OF => subclass.push((s, o)),
            OWL_EQUIVALENT_CLASS => equiv.push((s, o)),
            RDFS_DOMAIN | SDO_DOMAIN_INCLUDES => domain.push((s, o)),
            _ if o.starts_with(XSD_NS) => {
                datatypes.entry(s).or_default().insert(o);
            }
            _ => range.push((s, o)),
        }
    }

    // Insert class nodes, plus stubs for edge endpoints nothing projected.
    let mut have_classes: BTreeSet<String> = BTreeSet::new();
    let mut stubs: Vec<String> = subclass
        .iter()
        .flat_map(|(a, b)| [a.clone(), b.clone()])
        .chain(equiv.iter().flat_map(|(a, b)| [a.clone(), b.clone()]))
        .chain(domain.iter().map(|(_, b)| b.clone()))
        .chain(range.iter().map(|(_, b)| b.clone()))
        .collect();
    stubs.sort();
    stubs.dedup();
    for iri in stubs {
        if !classes.contains_key(&iri) {
            classes.entry(iri).or_default();
        }
    }
    for (iri, (label, comment)) in &classes {
        let id = content_id(graph, iri);
        exec(
            conn,
            "CREATE (c:OntologyClass {id: $id, iri: $iri, label: $label, comment: $comment, namespace: $ns, graph: $graph})",
            vec![
                ("id", Value::String(id.clone())),
                ("iri", Value::String(iri.clone())),
                ("label", Value::String(label.clone())),
                ("comment", Value::String(comment.clone())),
                ("ns", Value::String(namespace_of(iri))),
                ("graph", Value::String(graph.to_string())),
            ],
        )?;
        have_classes.insert(id);
    }
    let class_count = classes.len();

    // Property nodes, plus stubs for properties only named by
    // domain/range triples.
    let mut have_props: BTreeSet<String> = BTreeSet::new();
    let mut pstubs: Vec<String> = domain
        .iter()
        .map(|(a, _)| a.clone())
        .chain(range.iter().map(|(a, _)| a.clone()))
        .chain(datatypes.keys().cloned())
        .collect();
    pstubs.sort();
    pstubs.dedup();
    for iri in pstubs {
        if !props.contains_key(&iri) {
            props
                .entry(iri)
                .or_insert_with(|| (String::new(), String::new(), String::new()));
        }
    }
    for (iri, (kind, label, comment)) in &props {
        let id = content_id(graph, iri);
        let dts = datatypes.get(iri).cloned().unwrap_or_default();
        exec(
            conn,
            "CREATE (p:OntologyProperty {id: $id, iri: $iri, kind: $kind, label: $label, comment: $comment, rangeDatatypes: $dts, namespace: $ns, graph: $graph})",
            vec![
                ("id", Value::String(id.clone())),
                ("iri", Value::String(iri.clone())),
                ("kind", Value::String(kind.clone())),
                ("label", Value::String(label.clone())),
                ("comment", Value::String(comment.clone())),
                (
                    "dts",
                    Value::String(serde_json::to_string(&dts).unwrap_or_else(|_| "[]".into())),
                ),
                ("ns", Value::String(namespace_of(iri))),
                ("graph", Value::String(graph.to_string())),
            ],
        )?;
        have_props.insert(id);
    }
    let prop_count = props.len();

    // Edges resolve to this graph's nodes (stubs guarantee every
    // endpoint exists).
    let mut edges = 0;
    for (rel, from_table, to_table, pairs) in [
        ("SUBCLASS_OF", "OntologyClass", "OntologyClass", &subclass),
        ("EQUIVALENT_CLASS", "OntologyClass", "OntologyClass", &equiv),
        ("DOMAIN", "OntologyProperty", "OntologyClass", &domain),
        ("RANGE", "OntologyProperty", "OntologyClass", &range),
    ] {
        for (a, b) in pairs {
            let (Some(from), Some(to)) = (
                have_classes_or_props(&have_classes, &have_props, from_table, graph, a),
                have_classes_or_props(&have_classes, &have_props, to_table, graph, b),
            ) else {
                continue;
            };
            let cypher = format!(
                "MATCH (a:{from_table} {{id: $from}}), (b:{to_table} {{id: $to}}) \
                 CREATE (a)-[:{rel}]->(b)"
            );
            exec(
                conn,
                &cypher,
                vec![("from", Value::String(from)), ("to", Value::String(to))],
            )?;
            edges += 1;
        }
    }

    // Metadata node: which artifact this projection came from. One per
    // graph: clear the previous one so re-imports converge.
    exec(conn, "MATCH (o:Ontology) DETACH DELETE o", vec![])?;
    let now = Value::Timestamp(time::OffsetDateTime::now_utc());
    exec(
        conn,
        "CREATE (o:Ontology {id: 'ontology', iri: $iri, version: $version, \
         sourceUrl: $url, sha256: $sha256, retrievedAt: $now})",
        vec![
            (
                "iri",
                Value::String(meta.ontology_iri.clone().unwrap_or_default()),
            ),
            (
                "version",
                Value::String(meta.version.clone().unwrap_or_default()),
            ),
            ("url", Value::String(meta.source_url.clone())),
            ("sha256", Value::String(meta.sha256.clone())),
            ("now", now),
        ],
    )?;

    Ok(OntologyImport {
        graph: graph.to_string(),
        ontology_iri: meta.ontology_iri.clone(),
        version: meta.version.clone(),
        classes: class_count,
        properties: prop_count,
        edges,
    })
}

fn have_classes_or_props(
    have_classes: &BTreeSet<String>,
    have_props: &BTreeSet<String>,
    table: &str,
    graph: &str,
    iri: &str,
) -> Option<String> {
    let id = content_id(graph, iri);
    let pool = if table == "OntologyClass" {
        have_classes
    } else {
        have_props
    };
    pool.contains(&id).then(|| id.clone())
}
