//! Auto-ontology over the memory graph, in the spirit of NVIDIA's
//! `auto-ontology`: draft a governed business-concept layer from existing
//! context (memory entities, relation inventory, imported OWL ontologies,
//! LinkML models, query history), reconcile definitions, ground questions
//! for text-to-SQL/Cypher, and certify what experts approve.
//!
//! Storage split mirrors the rest of the crate, with one deliberate
//! hybrid:
//!
//! - **LadybugDB (main graph)** holds the governed ontology itself *and*
//!   the primary semantic index: `AutoConcept` / `AutoMetric` nodes carry
//!   an `embedding FLOAT[768]` property behind a native HNSW vector index
//!   (`INSTALL vector`, cosine), queried with `QUERY_VECTOR_INDEX` —
//!   including filtered graph-vector queries.
//! - **SQLite** holds the *symbolic* index, where it is more compact and
//!   efficient: colloquial cue → canonical label maps ("runs" →
//!   `ceo of`, "brother" → `sibling` in `rel_canon.sqlite`), FTS over
//!   names/definitions, and the `auto_vec` fallback cache that keeps
//!   grounding working offline with zero extensions loaded.
//!   Vectors come from the GLiNER extractor's `embed` head when available,
//!   else a deterministic hashed fallback (same 768 dims, L2-normalized),
//!   so drafting/grounding work offline and in tests.
//!
//! - **Draft** from existing context (memory graph, ontologies, query history)
//! - **Ground** questions for text-to-SQL/Cypher
//! - **Certify** what experts approve, **eval** the lift
//!
//! ```text
//! draft   — scan memory graph + ontologies -> AutoConcept/AutoMetric (+vectors)
//! ground  — question -> ranked concepts (vector+lexical) + Cypher/SQL + steps
//! certify — experts promote draft -> certified (trust gating for agents)
//! eval    — recall@k of vector vs lexical grounding (the "lift" metric)
//! ```
//!
//! NOTE (prototype scope): the query sketches below are template-built
//! from the governed catalog — enough to ground an agent and to audit
//! what was retrieved. General text-to-Cypher/SQL is best left to a
//! specialized model; feed it the `Grounding` (hits + path + steps) as
//! context and keep the catalog check (`CONCEPT_RELATES` existence) as
//! the validator, exactly the NVIDIA split (ground → generate → validate).

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::{Context, Result};
use regex::Regex;
use rusqlite::{params, Connection as SqliteConn};

use crate::model::Extractor;
use crate::store::Store;

const EMBED_DIM: usize = 768;

/// Trust lifecycle of a governed entry. Experts certify; agents should
/// prefer `certified` over `draft` and ignore `deprecated`.
pub const TRUST_DRAFT: &str = "draft";
pub const TRUST_CERTIFIED: &str = "certified";
pub const TRUST_DEPRECATED: &str = "deprecated";

const AUTO_DDL: &[&str] = &[
    "CREATE NODE TABLE IF NOT EXISTS AutoConcept(id STRING PRIMARY KEY, name STRING, definition STRING, domain STRING, grain STRING, trust STRING, sources STRING, synonyms STRING, embedding FLOAT[768])",
    "CREATE NODE TABLE IF NOT EXISTS AutoMetric(id STRING PRIMARY KEY, name STRING, definition STRING, formula STRING, grain STRING, trust STRING, sources STRING, embedding FLOAT[768])",
    "CREATE REL TABLE IF NOT EXISTS CONCEPT_RELATES(FROM AutoConcept TO AutoConcept, relation_type STRING, confidence DOUBLE, sources STRING)",
    "CREATE REL TABLE IF NOT EXISTS METRIC_USES(FROM AutoMetric TO AutoConcept)",
    "CREATE REL TABLE IF NOT EXISTS CONCEPT_GROUNDS(FROM AutoConcept TO Entity, confidence DOUBLE)",
    "CREATE REL TABLE IF NOT EXISTS METRIC_EVIDENCE(FROM AutoMetric TO Memory, via STRING)",
];

/// Native HNSW index names (one per governed table, cosine metric).
const CONCEPT_VEC_INDEX: &str = "auto_concept_embedding_idx";
const METRIC_VEC_INDEX: &str = "auto_metric_embedding_idx";

/// Ensure the governed-ontology tables exist in the main graph.
/// Pre-embedding databases are migrated in place (`ADD COLUMN IF NOT
/// EXISTS` is a no-op when already present).
pub fn ensure_auto_schema(store: &Store) -> Result<()> {
    for stmt in AUTO_DDL {
        if let Err(e) = store.run_cypher(stmt) {
            let msg = e.to_string();
            if !msg.contains("already exists") {
                return Err(e);
            }
        }
    }
    // Pre-embedding databases: backfill the vector column in place.
    // (Syntax mirrors Store: `ADD IF NOT EXISTS`, no COLUMN keyword.)
    for table in ["AutoConcept", "AutoMetric"] {
        let _ = store.run_cypher(&format!(
            "ALTER TABLE {table} ADD IF NOT EXISTS embedding FLOAT[{EMBED_DIM}]"
        ));
    }
    // Verify before any draft DELETEs nodes: a failed migration must
    // abort here, not leave half-deleted graphs behind.
    if let Err(e) = store.run_cypher("MATCH (c:AutoConcept) RETURN c.embedding LIMIT 1") {
        let msg = e.to_string();
        if msg.contains("Cannot find property") || msg.contains("does not exist") {
            return Err(anyhow::anyhow!(
                "AutoConcept.embedding migration failed (is the LadybugDB version current?): {msg}"
            ));
        }
    }
    Ok(())
}

/// Load the native vector extension (`INSTALL vector` once, then `LOAD
/// EXTENSION vector` per process). Returns false when unavailable
/// (offline / minimal builds) — callers fall back to the SQLite cache.
/// Mirrors the FTS provisioning in [`Store::ensure_schema`].
pub fn ensure_vector_extension(store: &Store) -> bool {
    let _ = store.run_cypher("INSTALL vector");
    store.run_cypher("LOAD EXTENSION vector").is_ok()
}

/// Rebuild the native HNSW indexes over the governed tables. Drop-then-
/// create: drafts rewrite nodes (DETACH DELETE + CREATE), so a rebuild
/// compacts away the dead HNSW edges the extension docs warn about.
/// NOTE: exactly 3 positional args — the `metric := 'cosine'` named-param
/// form does not survive the Rust `prepare` path ("prepare multiple
/// statements"), and the index default metric is already cosine.
/// Returns false when the extension is unavailable.
pub fn ensure_vector_index(store: &Store) -> bool {
    if !ensure_vector_extension(store) {
        return false;
    }
    let mut ok = true;
    for (table, idx, col) in [
        ("AutoConcept", CONCEPT_VEC_INDEX, "embedding"),
        ("AutoMetric", METRIC_VEC_INDEX, "embedding"),
    ] {
        // Unprepared: CREATE_VECTOR_INDEX plans span multiple internal
        // pipelines, which the `prepare` path rejects.
        let _ = store.run_unprepared(&format!("CALL DROP_VECTOR_INDEX('{table}', '{idx}')"));
        if store
            .run_unprepared(&format!("CALL CREATE_VECTOR_INDEX('{table}', '{idx}', '{col}')"))
            .is_err()
        {
            ok = false;
        }
    }
    ok
}

/// Native kNN over one governed table: returns `(id, name, cosine_score)`
/// best-first. `distance` is cosine distance, so score is `1 - distance`.
/// Errors when the extension/index is missing — callers use the SQLite
/// fallback instead of failing the question.
pub fn query_native_vectors(
    store: &Store,
    table: &str,
    index: &str,
    query: &[f32],
    top_k: usize,
) -> Result<Vec<(String, String, f32)>> {
    let lit: Vec<String> = query.iter().map(|x| x.to_string()).collect();
    let rows = store.run_cypher(&format!(
        "CALL QUERY_VECTOR_INDEX('{table}', '{index}', CAST([{}], 'FLOAT[{EMBED_DIM}]'), {}) \
         RETURN node.id, node.name, distance ORDER BY distance",
        lit.join(","),
        top_k.max(1)
    ))?;
    rows
        .iter()
        .map(|r| {
            let dist = crate::store::as_f64(&r[2]).unwrap_or(1.0) as f32;
            Ok((
                crate::store::as_string(&r[0])?,
                crate::store::as_string(&r[1])?,
                1.0 - dist,
            ))
        })
        .collect()
}

/// One governed business concept: what a term means, where it lives,
/// how it connects, and whether to trust it.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AutoConcept {
    pub id: String,
    pub name: String,
    pub definition: String,
    pub domain: String,
    /// `type` (a class of things) or `instance` (one concrete entity).
    pub grain: String,
    pub trust: String,
    pub sources: Vec<String>,
    pub synonyms: Vec<String>,
}

/// One governed metric: a named calculation over concepts.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct AutoMetric {
    pub id: String,
    pub name: String,
    pub definition: String,
    pub formula: String,
    pub grain: String,
    pub trust: String,
    pub sources: Vec<String>,
}

/// What `draft` built (and what it merged away).
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct DraftReport {
    pub concepts: usize,
    pub metrics: usize,
    pub relationships: usize,
    pub groundings: usize,
    pub evidence: usize,
    /// Same normalized name, different domains — kept first, noted here.
    pub conflicts: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct DraftOptions {
    /// Top-N entities by mention count promoted to instance concepts.
    pub top_entities: usize,
    /// Whether to run the metric-cue heuristic over memory contents.
    pub include_metrics: bool,
}

impl Default for AutoConcept {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            definition: String::new(),
            domain: String::new(),
            grain: "type".into(),
            trust: TRUST_DRAFT.into(),
            sources: Vec::new(),
            synonyms: Vec::new(),
        }
    }
}

/// Stable id for a concept/metric node.
pub fn concept_id(name: &str) -> String {
    format!("concept:{}", slug(name))
}

pub fn metric_id(name: &str) -> String {
    format!("metric:{}", slug(name))
}

fn slug(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_us = true;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            prev_us = false;
        } else if !prev_us {
            out.push('_');
            prev_us = true;
        }
    }
    let out = out.trim_matches('_').to_string();
    if out.is_empty() {
        "unnamed".to_string()
    } else {
        out.chars().take(96).collect()
    }
}

pub fn normalize_name(s: &str) -> String {
    s.trim().to_lowercase()
}

// ---------------------------------------------------------------------------
// Embeddings (model head when present, hashed fallback otherwise)
// ---------------------------------------------------------------------------

/// Embed text: the extractor's 768-d head when it has one, else a
/// deterministic hashed bag-of-tokens vector (L2-normalized, 768-d).
/// Same dimensionality either way, so rows stay comparable. A missing or
/// unloadable model also falls back (offline `lbm auto-onto` keeps
/// working); re-draft after `lbm fetch-model` to get model-space vectors.
pub fn embed_text(extractor: &mut dyn Extractor, text: &str) -> Result<Vec<f32>> {
    match extractor.embed(text) {
        Ok(Some(v)) => Ok(l2_normalize(&v)),
        _ => Ok(hash_embed(text)),
    }
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let n: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if n < 1e-9 {
        return vec![0.0; v.len()];
    }
    v.iter().map(|x| x / n).collect()
}

/// Offline extractor for auto-ontology commands: no entity extraction,
/// no model vectors — [`embed_text`] hashes instead. The CLI uses this
/// when the GLiNER snapshot is not on disk, so reads (`ground`, `eval`)
/// and even `draft` never trigger a surprise ~780 MB download; re-draft
/// after `lbm fetch-model` to get model-space vectors.
#[derive(Debug, Default, Clone, Copy)]
pub struct HashExtractor;

impl Extractor for HashExtractor {
    fn extract(
        &mut self,
        _text: &str,
        _labels: &[String],
        _threshold: f32,
    ) -> Result<Vec<crate::types::ScoredMention>> {
        Ok(vec![])
    }
}

fn hash_embed(text: &str) -> Vec<f32> {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut v = vec![0.0f32; EMBED_DIM];
    for tok in text
        .to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() > 1)
    {
        let mut h = DefaultHasher::new();
        tok.hash(&mut h);
        let digest = h.finish();
        // Two projections per token (index + sign) for a bit more shape.
        let idx = (digest % EMBED_DIM as u64) as usize;
        let sign = if (digest >> 63) & 1 == 1 { 1.0 } else { -1.0 };
        v[idx] += sign;
        let idx2 = ((digest >> 32) % EMBED_DIM as u64) as usize;
        v[idx2] += 0.5 * sign;
    }
    l2_normalize(&v)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn decode_emb(blob: &[u8]) -> Option<Vec<f32>> {
    if blob.len() != EMBED_DIM * 4 {
        return None;
    }
    Some(
        blob.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

fn encode_emb(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

// ---------------------------------------------------------------------------
// SQLite vector index (the "sqlite for vector search" half)
// ---------------------------------------------------------------------------

/// SQLite-backed vector + lexical index for ontology grounding.
///
/// Tables live in their own file (sibling `<stem>.auto_vec.sqlite` of the
/// `.lbdb`, or in-memory for ephemeral stores / tests):
///
/// - `auto_vec(kind, id PK, name, definition, embedding BLOB, dim)`
/// - `auto_fts(id, name, definition)` — FTS5 when available, else LIKE.
pub struct AutoVecDb {
    conn: SqliteConn,
    fts: bool,
    pub path: String,
}

impl AutoVecDb {
    pub fn open(path: &str) -> Result<Self> {
        if path == ":memory:" {
            return Self::open_ephemeral();
        }
        if let Some(parent) = std::path::Path::new(path).parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let conn = SqliteConn::open(path)
            .with_context(|| format!("opening auto-onto vec db at {path}"))?;
        let mut db = Self {
            conn,
            fts: false,
            path: path.to_string(),
        };
        db.init()?;
        Ok(db)
    }

    pub fn open_ephemeral() -> Result<Self> {
        let conn = SqliteConn::open_in_memory()?;
        let mut db = Self {
            conn,
            fts: false,
            path: ":memory:".into(),
        };
        db.init()?;
        Ok(db)
    }

    /// Open the vec db belonging to `store`: sibling
    /// `<stem>.auto_vec.sqlite` for file-backed stores, in-memory else.
    pub fn open_for_store(store: &Store) -> Result<Self> {
        match store.db_path() {
            Some(p) => Self::open(&sibling_auto_vec_path(p)),
            None => Self::open_ephemeral(),
        }
    }

    fn init(&mut self) -> Result<()> {

        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS auto_vec(
               kind TEXT NOT NULL, id TEXT PRIMARY KEY, name TEXT NOT NULL,
               definition TEXT NOT NULL DEFAULT '', embedding BLOB NOT NULL, dim INTEGER NOT NULL
             );",
        )?;
        // FTS5 is bundled with most rusqlite builds; tolerate absence.
        self.fts = self
            .conn
            .execute_batch(
                "CREATE VIRTUAL TABLE IF NOT EXISTS auto_fts USING fts5(id, name, definition);",
            )
            .is_ok();
        // Phase-1 learning loop: grounding audit trail, fitted fusion
        // weights, and expert-registered cue -> concept aliases.
        self.conn.execute_batch(
            "CREATE TABLE IF NOT EXISTS ground_feedback(
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               question TEXT NOT NULL,
               hits TEXT NOT NULL DEFAULT '[]',
               vec_via TEXT NOT NULL DEFAULT '',
               weights TEXT NOT NULL DEFAULT '{}',
               outcome TEXT NOT NULL DEFAULT 'pending',
               accepted TEXT NOT NULL DEFAULT '[]',
               created_at TEXT NOT NULL DEFAULT ''
             );
             CREATE TABLE IF NOT EXISTS fusion_weights(
               name TEXT PRIMARY KEY, value REAL NOT NULL, updated_at TEXT NOT NULL DEFAULT ''
             );
             CREATE TABLE IF NOT EXISTS learned_aliases(
               alias TEXT PRIMARY KEY, concept_id TEXT NOT NULL,
               source TEXT NOT NULL DEFAULT 'expert', created_at TEXT NOT NULL DEFAULT ''
             );",
        )?;
        Ok(())
    }

    pub fn upsert(
        &self,
        kind: &str,
        id: &str,
        name: &str,
        definition: &str,
        embedding: &[f32],
    ) -> Result<()> {
        let blob = encode_emb(embedding);
        self.conn.execute(
            "INSERT INTO auto_vec(kind, id, name, definition, embedding, dim)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(id) DO UPDATE SET kind=excluded.kind, name=excluded.name,
               definition=excluded.definition, embedding=excluded.embedding, dim=excluded.dim",
            params![kind, id, name, definition, blob, embedding.len() as i64],
        )?;
        if self.fts {
            // FTS5 virtual tables predate UPSERT: REPLACE = delete + insert.
            self.conn.execute(
                "INSERT OR REPLACE INTO auto_fts(id, name, definition) VALUES (?1, ?2, ?3)",
                params![id, name, definition],
            )?;
        }
        Ok(())
    }

    pub fn len(&self) -> Result<i64> {
        Ok(self.conn.query_row("SELECT COUNT(*) FROM auto_vec", [], |r| {
            r.get(0)
        })?)
    }

    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    fn all_vecs(&self, kind: Option<&str>) -> Result<Vec<(String, String, String, Vec<f32>)>> {
        let (sql, param): (String, Option<String>) = match kind {
            Some(k) => (
                "SELECT id, name, definition, embedding FROM auto_vec WHERE kind = ?1".into(),
                Some(k.to_string()),
            ),
            None => (
                "SELECT id, name, definition, embedding FROM auto_vec".into(),
                None,
            ),
        };
        let mut stmt = self.conn.prepare(&sql)?;
        let raw: Vec<(String, String, String, Vec<u8>)> = match param {
            Some(k) => stmt
                .query_map([k], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get::<_, Vec<u8>>(3)?))
                })?
                .flatten()
                .collect(),
            None => stmt
                .query_map([], |r| {
                    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get::<_, Vec<u8>>(3)?))
                })?
                .flatten()
                .collect(),
        };
        let mut out = Vec::new();
        for r in raw {
            if let Some(v) = decode_emb(&r.3) {
                out.push((r.0, r.1, r.2, v));
            }
        }
        Ok(out)
    }

    /// Brute-force cosine over the SQLite-stored blobs (exact, no
    /// extension needed): returns `(id, name, score)` best-first.
    pub fn search_vector(
        &self,
        query: &[f32],
        kind: Option<&str>,
        top_k: usize,
    ) -> Result<Vec<(String, String, f32)>> {
        let mut scored: Vec<(String, String, f32)> = self
            .all_vecs(kind)?
            .into_iter()
            .map(|(id, name, _, v)| {
                let s = cosine(query, &v);
                (id, name, s)
            })
            .collect();
        scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        scored.truncate(top_k.max(1));
        Ok(scored)
    }

    /// Lexical grounding: FTS5 when available, else case-insensitive
    /// substring over name+definition. Returns `(id, name, score)`.
    pub fn search_lexical(
        &self,
        query: &str,
        kind: Option<&str>,
        top_k: usize,
    ) -> Result<Vec<(String, String, f32)>> {
        let words: Vec<String> = query
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() > 1)
            .map(str::to_string)
            .collect();
        if words.is_empty() {
            return Ok(vec![]);
        }
        if self.fts {
            let match_q = words.join(" OR ");
            let sql = match kind {
                Some(_) => "SELECT v.id, v.name, rank FROM auto_fts f JOIN auto_vec v ON v.id = f.id WHERE auto_fts MATCH ?1 AND v.kind = ?2 LIMIT ?3",
                None => "SELECT v.id, v.name, rank FROM auto_fts f JOIN auto_vec v ON v.id = f.id WHERE auto_fts MATCH ?1 LIMIT ?2",
            };
            let mut stmt = self.conn.prepare(sql)?;
            let rows: Vec<(String, String, f64)> = match kind {
                Some(k) => stmt
                    .query_map(params![match_q, k, top_k.max(1) as i64], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                    })?
                    .flatten()
                    .collect(),
                None => stmt
                    .query_map(params![match_q, top_k.max(1) as i64], |r| {
                        Ok((r.get(0)?, r.get(1)?, r.get(2)?))
                    })?
                    .flatten()
                    .collect(),
            };
            // FTS rank is negative-better; map to (0,1] scores preserving order.
            return Ok(rows
                .into_iter()
                .map(|(id, name, rank)| {
                    let s = (1.0 / (1.0 + (-rank).max(0.0))) as f32;
                    (id, name, s)
                })
                .collect());
        }
        // LIKE fallback: score = fraction of query words present.
        let mut all: Vec<(String, String, String)> = Vec::new();
        {
            let (sql, k): (String, Option<String>) = match kind {
                Some(k) => (
                    "SELECT id, name, definition FROM auto_vec WHERE kind = ?1".into(),
                    Some(k.to_string()),
                ),
                None => (
                    "SELECT id, name, definition FROM auto_vec".into(),
                    None,
                ),
            };
            let mut stmt = self.conn.prepare(&sql)?;
            let mapped: Vec<(String, String, String)> = match k {
                Some(k) => stmt
                    .query_map([k], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                    .flatten()
                    .collect(),
                None => stmt
                    .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                    .flatten()
                    .collect(),
            };
            for r in mapped {
                all.push(r);
            }
        }
        let mut scored: Vec<(String, String, f32)> = all
            .into_iter()
            .map(|(id, name, def)| {
                let hay = format!("{name} {def}").to_lowercase();
                let hit = words.iter().filter(|w| hay.contains(w.as_str())).count();
                (id, name, hit as f32 / words.len() as f32)
            })
            .filter(|(_, _, s)| *s > 0.0)
            .collect();
        scored.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        scored.truncate(top_k.max(1));
        Ok(scored)
    }
}

/// Default vec-db path for a Ladybug database file.
pub fn sibling_auto_vec_path(db_path: &str) -> String {
    if db_path == ":memory:" {
        return ":memory:".into();
    }
    let p = std::path::Path::new(db_path);
    match (p.parent(), p.file_stem()) {
        (Some(parent), Some(stem)) => {
            let mut sib = parent.to_path_buf();
            sib.push(format!("{}.auto_vec.sqlite", stem.to_string_lossy()));
            sib.display().to_string()
        }
        _ => format!("{db_path}.auto_vec.sqlite"),
    }
}

// ---------------------------------------------------------------------------
// Phase 1 — learned ontology: feedback log, fitted fusion, mined aliases
//
// The draft is heuristic; learning closes the loop. Every `ground` call
// appends an audit row (question, shown hits with per-source scores,
// weights used); experts adjudicate it (`accepted` / `rejected` /
// `corrected` + which hit ids were relevant); `learn_weights` fits the
// fusion on that log; `mine_candidates` turns uncovered query terms
// into draft proposals. Prototype scope throughout (see module docs).
// ---------------------------------------------------------------------------

/// Fusion weights: `score = w_vec*v + w_lex*l + w_cert*certified +
/// w_alias*alias - w_dep*deprecated`. Fitted by [`learn_weights`];
/// [`FusionWeights::defaults`] is the heuristic starting point.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FusionWeights {
    pub w_vec: f32,
    pub w_lex: f32,
    pub w_cert: f32,
    pub w_dep: f32,
    pub w_alias: f32,
}

impl Default for FusionWeights {
    fn default() -> Self {
        Self::defaults()
    }
}

impl FusionWeights {
    pub fn defaults() -> Self {
        Self {
            w_vec: 1.0,
            w_lex: 0.5,
            w_cert: 0.3,
            w_dep: 0.5,
            w_alias: 0.5,
        }
    }

    fn dot(&self, v: f32, l: f32, cert: f32, dep: f32, alias: f32) -> f32 {
        self.w_vec * v + self.w_lex * l + self.w_cert * cert - self.w_dep * dep
            + self.w_alias * alias
    }
}

/// One shown hit as logged: per-source components are kept so the fitter
/// can re-weight them later (a fused score alone would not be learnable).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct FeedbackHit {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub v: f32,
    pub l: f32,
    pub trust: String,
    /// 1.0 when a learned alias fired for this hit on this question.
    #[serde(default)]
    pub alias: f32,
}

/// One grounding audit row.
#[derive(Debug, Clone, serde::Serialize)]
pub struct FeedbackEntry {
    pub id: i64,
    pub question: String,
    pub hits: Vec<FeedbackHit>,
    pub vec_via: String,
    pub weights: FusionWeights,
    /// `pending` | `accepted` | `rejected` | `corrected`.
    pub outcome: String,
    /// Hit ids the expert judged relevant.
    pub accepted: Vec<String>,
}

fn weights_from_json(s: &str) -> FusionWeights {
    serde_json::from_str(s).unwrap_or_default()
}

/// Append a grounding audit row (outcome `pending`). Returns the row id
/// the expert adjudicates later.
pub fn log_feedback(
    vecdb: &AutoVecDb,
    question: &str,
    hits: &[FeedbackHit],
    vec_via: &str,
    weights: &FusionWeights,
) -> Result<i64> {
    vecdb.conn.execute(
        "INSERT INTO ground_feedback(question, hits, vec_via, weights, outcome, accepted, created_at)
         VALUES (?1, ?2, ?3, ?4, 'pending', '[]', datetime('now'))",
        params![
            question,
            serde_json::to_string(hits).unwrap_or_else(|_| "[]".into()),
            vec_via,
            serde_json::to_string(weights).unwrap_or_else(|_| "{}".into()),
        ],
    )?;
    Ok(vecdb.conn.last_insert_rowid())
}

/// Latest-first feedback rows.
pub fn list_feedback(vecdb: &AutoVecDb, limit: usize) -> Result<Vec<FeedbackEntry>> {
    let mut stmt = vecdb.conn.prepare(
        "SELECT id, question, hits, vec_via, weights, outcome, accepted
         FROM ground_feedback ORDER BY id DESC LIMIT ?1",
    )?;
    let rows = stmt.query_map([limit.max(1) as i64], |r| {
        Ok((
            r.get::<_, i64>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, String>(3)?,
            r.get::<_, String>(4)?,
            r.get::<_, String>(5)?,
            r.get::<_, String>(6)?,
        ))
    })?;
    let mut out = Vec::new();
    for r in rows.flatten() {
        out.push(FeedbackEntry {
            id: r.0,
            question: r.1,
            hits: serde_json::from_str(&r.2).unwrap_or_default(),
            vec_via: r.3,
            weights: weights_from_json(&r.4),
            outcome: r.5,
            accepted: serde_json::from_str(&r.6).unwrap_or_default(),
        });
    }
    Ok(out)
}

/// Adjudicate one audit row. `outcome` is `accepted` | `rejected` |
/// `corrected`; `accepted` lists the relevant hit ids (empty for
/// `rejected`). Returns false when the id does not exist.
pub fn adjudicate_feedback(
    vecdb: &AutoVecDb,
    id: i64,
    outcome: &str,
    accepted: &[String],
) -> Result<bool> {
    if !["accepted", "rejected", "corrected"].contains(&outcome) {
        return Err(anyhow::anyhow!(
            "outcome must be accepted|rejected|corrected (got '{outcome}')"
        ));
    }
    let n = vecdb.conn.execute(
        "UPDATE ground_feedback SET outcome = ?1, accepted = ?2 WHERE id = ?3",
        params![
            outcome,
            serde_json::to_string(accepted).unwrap_or_else(|_| "[]".into()),
            id
        ],
    )?;
    Ok(n > 0)
}

/// Currently fitted weights, or `None` when `learn_weights` never ran
/// (callers fall back to [`FusionWeights::defaults`]).
pub fn load_weights(vecdb: &AutoVecDb) -> Result<Option<FusionWeights>> {
    let mut w = FusionWeights::defaults();
    let mut any = false;
    for (name, slot) in [
        ("w_vec", &mut w.w_vec),
        ("w_lex", &mut w.w_lex),
        ("w_cert", &mut w.w_cert),
        ("w_dep", &mut w.w_dep),
        ("w_alias", &mut w.w_alias),
    ] {
        let v: Option<f64> = vecdb
            .conn
            .query_row("SELECT value FROM fusion_weights WHERE name = ?1", [name], |r| {
                r.get(0)
            })
            .ok();
        if let Some(v) = v {
            *slot = v as f32;
            any = true;
        }
    }
    Ok(any.then_some(w))
}

fn save_weights(vecdb: &AutoVecDb, w: &FusionWeights) -> Result<()> {
    for (name, v) in [
        ("w_vec", w.w_vec),
        ("w_lex", w.w_lex),
        ("w_cert", w.w_cert),
        ("w_dep", w.w_dep),
        ("w_alias", w.w_alias),
    ] {
        vecdb.conn.execute(
            "INSERT INTO fusion_weights(name, value, updated_at) VALUES (?1, ?2, datetime('now'))
             ON CONFLICT(name) DO UPDATE SET value = excluded.value, updated_at = datetime('now')",
            params![name, v as f64],
        )?;
    }
    Ok(())
}

/// What `learn_weights` fitted and how well it fits the log.
#[derive(Debug, Clone, serde::Serialize)]
pub struct LearnReport {
    pub n_feedback: usize,
    pub n_examples: usize,
    pub weights: FusionWeights,
    /// Fraction of training hits ranked correctly (accepted above the
    /// best rejected shown hit, per feedback row).
    pub train_accuracy: f32,
}

/// Fit the fusion on adjudicated feedback (logistic regression, batch
/// gradient descent, warm-started from the current weights —
/// deterministic). Needs at least 2 labeled rows with at least one
/// accepted and one rejected shown hit overall.
pub fn learn_weights(vecdb: &AutoVecDb) -> Result<LearnReport> {
    // (v, l, cert, dep, alias, label)
    let mut examples: Vec<(f32, f32, f32, f32, f32, f32)> = Vec::new();
    let mut n_feedback = 0;
    for fb in list_feedback(vecdb, 10_000)? {
        if fb.outcome == "pending" || fb.hits.is_empty() {
            continue;
        }
        n_feedback += 1;
        for h in &fb.hits {
            let label = if fb.accepted.iter().any(|a| a == &h.id) {
                1.0
            } else {
                0.0
            };
            examples.push((
                h.v,
                h.l,
                f32::from(h.trust == TRUST_CERTIFIED),
                f32::from(h.trust == TRUST_DEPRECATED),
                h.alias,
                label,
            ));
        }
    }
    let n_pos = examples.iter().filter(|e| e.5 > 0.5).count();
    if n_feedback < 2 || n_pos == 0 || n_pos == examples.len() {
        return Err(anyhow::anyhow!(
            "need at least 2 adjudicated feedback rows with mixed labels (have {n_feedback} rows, {n_pos} positives)"
        ));
    }
    let mut w = load_weights(vecdb)?.unwrap_or_default();
    let mut params = [w.w_vec, w.w_lex, w.w_cert, w.w_dep, w.w_alias, 0.0];
    // Batch GD on logistic loss + tiny L2. Small and deterministic.
    for _ in 0..500 {
        let mut grad = [0.0f32; 6];
        for (v, l, c, d, a, y) in &examples {
            let x = [*v, *l, *c, *d, *a, 1.0];
            let z: f32 = params.iter().zip(x.iter()).map(|(p, f)| p * f).sum();
            let p = 1.0 / (1.0 + (-z).exp());
            let err = p - y;
            for (g, f) in grad.iter_mut().zip(x.iter()) {
                *g += err * f / examples.len() as f32;
            }
        }
        for (p, g) in params.iter_mut().zip(grad.iter()) {
            *p -= 0.5 * (*g + 1e-3 * *p);
        }
    }
    w = FusionWeights {
        w_vec: params[0],
        w_lex: params[1],
        w_cert: params[2],
        w_dep: params[3],
        w_alias: params[4],
    };
    save_weights(vecdb, &w)?;
    // Train accuracy: per feedback row, every accepted hit must outscore
    // every rejected shown hit under the fitted weights.
    let mut rows_ok = 0;
    let mut rows_total = 0;
    for fb in list_feedback(vecdb, 10_000)? {
        if fb.outcome == "pending" || fb.hits.is_empty() || fb.accepted.is_empty() {
            continue;
        }
        rows_total += 1;
        let score = |h: &FeedbackHit| {
            w.dot(
                h.v,
                h.l,
                f32::from(h.trust == TRUST_CERTIFIED),
                f32::from(h.trust == TRUST_DEPRECATED),
                h.alias,
            )
        };
        let worst_acc = fb
            .hits
            .iter()
            .filter(|h| fb.accepted.iter().any(|a| a == &h.id))
            .map(score)
            .fold(f32::INFINITY, f32::min);
        let best_rej = fb
            .hits
            .iter()
            .filter(|h| !fb.accepted.iter().any(|a| a == &h.id))
            .map(score)
            .fold(f32::NEG_INFINITY, f32::max);
        if worst_acc > best_rej {
            rows_ok += 1;
        }
    }
    Ok(LearnReport {
        n_feedback,
        n_examples: examples.len(),
        weights: w,
        train_accuracy: if rows_total > 0 {
            rows_ok as f32 / rows_total as f32
        } else {
            0.0
        },
    })
}

/// Register an expert cue → concept mapping ("iphone maker" → Apple).
/// Consulted by [`ground_question`] as a bonus on top of the fitted
/// fusion; fully auditable in `learned_aliases`. Returns the concept id.
pub fn register_alias(store: &Store, vecdb: &AutoVecDb, alias: &str, concept: &str) -> Result<String> {
    let alias = alias.trim().to_lowercase();
    if alias.len() < 2 {
        return Err(anyhow::anyhow!("alias too short"));
    }
    let want = normalize_name(concept);
    let mut found: Option<(String, String)> = None;
    for c in list_concepts(store, None)? {
        if normalize_name(&c.name) == want || c.id == concept {
            found = Some((c.id.clone(), c.name.clone()));
            break;
        }
    }
    if found.is_none() {
        for m in list_metrics(store, None)? {
            if normalize_name(&m.name) == want || m.id == concept {
                found = Some((m.id.clone(), m.name.clone()));
                break;
            }
        }
    }
    let (id, _name) = found
        .ok_or_else(|| anyhow::anyhow!("no concept/metric named '{concept}' (draft first)"))?;
    vecdb.conn.execute(
        "INSERT INTO learned_aliases(alias, concept_id, source, created_at)
         VALUES (?1, ?2, 'expert', datetime('now'))
         ON CONFLICT(alias) DO UPDATE SET concept_id = excluded.concept_id",
        params![alias, id],
    )?;
    Ok(id)
}

/// Expert aliases whose cue appears in the question (word match).
/// Returns concept ids.
fn alias_hits(vecdb: &AutoVecDb, question: &str) -> Vec<String> {
    let q = format!(" {} ", question.to_lowercase());
    let mut stmt = match vecdb
        .conn
        .prepare("SELECT alias, concept_id FROM learned_aliases")
    {
        Ok(s) => s,
        Err(_) => return vec![],
    };
    let rows: Vec<(String, String)> = stmt
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))
        .map(|m| m.flatten().collect())
        .unwrap_or_default();
    rows
        .into_iter()
        .filter(|(alias, _)| q.contains(alias.as_str()))
        .map(|(_, id)| id)
        .collect()
}

/// What the query log teaches: frequently asked-about terms no concept
/// covers (draft proposals), certified concepts nothing ever retrieves
/// (stale — demote or ground better), and the alias count.
#[derive(Debug, Clone, serde::Serialize)]
pub struct CandidateReport {
    pub uncovered: Vec<(String, i64)>,
    pub stale_certified: Vec<String>,
    pub learned_aliases: usize,
    pub n_questions: usize,
}

const QUESTION_STOPWORDS: &[&str] = &[
    "who", "what", "where", "when", "why", "how", "which", "whom", "whose",
    "the", "and", "for", "are", "was", "were", "has", "have", "had",
    "does", "doing", "done", "our", "with", "from", "into", "about",
    "that", "this", "than", "then", "there", "their", "before", "after",
    "since", "under", "over", "between", "certified", "approved", "official",
];

/// Mine logged questions for draft candidates and stale entries.
pub fn mine_candidates(store: &Store, vecdb: &AutoVecDb, top_n: usize) -> Result<CandidateReport> {
    ensure_auto_schema(store)?;    // Vocabulary of the governed layer (names + synonyms, lowered).
    let mut vocab: Vec<String> = Vec::new();
    for c in list_concepts(store, None)? {
        vocab.push(c.name.to_lowercase());
        vocab.extend(c.synonyms.iter().map(|s| s.to_lowercase()));
    }
    for m in list_metrics(store, None)? {
        vocab.push(m.name.to_lowercase());
    }
    let covered = |tok: &str| vocab.iter().any(|v| v.contains(tok) || tok.contains(v.as_str()));
    let mut counts: std::collections::HashMap<String, i64> = std::collections::HashMap::new();
    let mut n_questions = 0;
    let mut seen_ids: std::collections::HashSet<String> = std::collections::HashSet::new();
    for fb in list_feedback(vecdb, 10_000)? {
        n_questions += 1;
        for h in &fb.hits {
            seen_ids.insert(h.id.clone());
        }
        for tok in fb
            .question
            .to_lowercase()
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| w.len() > 2)
            .filter(|w| !QUESTION_STOPWORDS.contains(w))
        {
            if !covered(tok) {
                *counts.entry(tok.to_string()).or_default() += 1;
            }
        }
    }
    let mut uncovered: Vec<(String, i64)> = counts.into_iter().collect();
    uncovered.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    uncovered.truncate(top_n.max(1));
    // Certified but never retrieved: stale (demote or ground better).
    let stale_certified: Vec<String> = list_concepts(store, Some(TRUST_CERTIFIED))?
        .into_iter()
        .filter(|c| !seen_ids.contains(&c.id))
        .map(|c| c.name)
        .collect();
    let learned_aliases: i64 = vecdb
        .conn
        .query_row("SELECT COUNT(*) FROM learned_aliases", [], |r| r.get(0))
        .unwrap_or(0);
    Ok(CandidateReport {
        uncovered,
        stale_certified,
        learned_aliases: learned_aliases.max(0) as usize,
        n_questions,
    })
}

// ---------------------------------------------------------------------------
// Draft: memory graph + ontologies -> governed concepts/metrics
// ---------------------------------------------------------------------------

/// Metric-cue heuristic: memories mentioning these draft a metric.
const METRIC_CUES: &[(&str, &str, &str)] = &[
    (
        "revenue",
        "Revenue",
        "SUM(amount) over orders scoped to the grain; finance-certified definition required",
    ),
    (
        "active customer",
        "Active customers",
        "COUNT(DISTINCT customer) WHERE status = 'active' in period",
    ),
    (
        "churn",
        "Churn rate",
        "COUNT(lost customers in period) / COUNT(customers at period start)",
    ),
    ("cost", "Cost", "SUM(cost) scoped to the grain"),
    ("profit", "Profit", "Revenue - Cost at the same grain"),
    ("headcount", "Headcount", "COUNT(employees) WHERE status = 'active'"),
];

/// Encode an embedding for a `FLOAT[768]` node property. Fails fast on
/// dimension mismatch rather than corrupting the HNSW index.
fn embedding_value(emb: &[f32]) -> Result<lbug::Value> {
    if emb.len() != EMBED_DIM {
        return Err(anyhow::anyhow!(
            "embedding dim {} != FLOAT[{EMBED_DIM}] (re-draft with a matching model)",
            emb.len()
        ));
    }
    Ok(lbug::Value::Array(
        lbug::LogicalType::Float,
        emb.iter().map(|x| lbug::Value::Float(*x)).collect(),
    ))
}

fn upsert_concept_node(store: &Store, c: &AutoConcept, embedding: &[f32]) -> Result<()> {
    // Never demote expert judgment: a re-draft keeps the stored trust
    // (certified/deprecated) and only refreshes the derived fields.
    let trust = store
        .run_params(
            "MATCH (c:AutoConcept) WHERE c.id = $id RETURN c.trust LIMIT 1",
            vec![("id", lbug::Value::String(c.id.clone()))],
        )
        .ok()
        .and_then(|r| r.into_iter().next())
        .and_then(|r| crate::store::as_string(&r[0]).ok())
        .unwrap_or_else(|| c.trust.clone());
    store.run_params(
        "MATCH (c:AutoConcept) WHERE c.id = $id DETACH DELETE c",
        vec![("id", lbug::Value::String(c.id.clone()))],
    )?;
    store.run_params(
        "CREATE (c:AutoConcept {id: $id, name: $name, definition: $defn, domain: $domain, grain: $grain, trust: $trust, sources: $sources, synonyms: $syns, embedding: $emb})",
        vec![
            ("id", lbug::Value::String(c.id.clone())),
            ("name", lbug::Value::String(c.name.clone())),
            ("defn", lbug::Value::String(c.definition.clone())),
            ("domain", lbug::Value::String(c.domain.clone())),
            ("grain", lbug::Value::String(c.grain.clone())),
            ("trust", lbug::Value::String(trust)),
            (
                "sources",
                lbug::Value::Json(serde_json::to_value(&c.sources).unwrap_or_default()),
            ),
            (
                "syns",
                lbug::Value::Json(serde_json::to_value(&c.synonyms).unwrap_or_default()),
            ),
            ("emb", embedding_value(embedding)?),
        ],
    )?;
    Ok(())
}

fn upsert_metric_node(store: &Store, m: &AutoMetric, embedding: &[f32]) -> Result<()> {
    // Same no-demotion rule as concepts (see above).
    let trust = store
        .run_params(
            "MATCH (m:AutoMetric) WHERE m.id = $id RETURN m.trust LIMIT 1",
            vec![("id", lbug::Value::String(m.id.clone()))],
        )
        .ok()
        .and_then(|r| r.into_iter().next())
        .and_then(|r| crate::store::as_string(&r[0]).ok())
        .unwrap_or_else(|| m.trust.clone());
    store.run_params(
        "MATCH (m:AutoMetric) WHERE m.id = $id DETACH DELETE m",
        vec![("id", lbug::Value::String(m.id.clone()))],
    )?;
    store.run_params(
        "CREATE (m:AutoMetric {id: $id, name: $name, definition: $defn, formula: $formula, grain: $grain, trust: $trust, sources: $sources, embedding: $emb})",
        vec![
            ("id", lbug::Value::String(m.id.clone())),
            ("name", lbug::Value::String(m.name.clone())),
            ("defn", lbug::Value::String(m.definition.clone())),
            ("formula", lbug::Value::String(m.formula.clone())),
            ("grain", lbug::Value::String("per period".to_string())),
            ("trust", lbug::Value::String(trust)),
            (
                "sources",
                lbug::Value::Json(serde_json::to_value(&m.sources).unwrap_or_default()),
            ),
            ("emb", embedding_value(embedding)?),
        ],
    )?;
    Ok(())
}

/// Draft the governed layer from everything already in the database.
///
/// Sources, in order: entity types + top entities (memory graph),
/// `RelatesTo` inventory (typed edges), imported OWL ontologies
/// (`DOMAIN`/`RANGE` edges) and LinkML models, then the metric-cue
/// heuristic over memory contents. Re-running is idempotent: concepts
/// merge by normalized name (synonyms grow), metrics by cue.
pub fn draft_ontology(
    store: &Store,
    vecdb: &AutoVecDb,
    extractor: &mut dyn Extractor,
    opts: &DraftOptions,
) -> Result<DraftReport> {
    ensure_auto_schema(store)?;
    let mut report = DraftReport::default();
    // normalized name -> (domain, id): reconciliation map.
    let mut seen: HashMap<String, (String, String)> = HashMap::new();
    let mut concept_rows: BTreeMap<String, AutoConcept> = BTreeMap::new();

    let emit = |c: AutoConcept,
                    seen: &mut HashMap<String, (String, String)>,
                    rows: &mut BTreeMap<String, AutoConcept>,
                    report: &mut DraftReport| {
        let norm = normalize_name(&c.name);
        if let Some((dom, _)) = seen.get(&norm) {
            if *dom != c.domain {
                report.conflicts.push(format!(
                    "'{}': domain '{dom}' vs '{}' (kept first)",
                    c.name, c.domain
                ));
                return None;
            }
            // Same concept re-seen: merge synonyms/sources into the row.
            if let Some(prior_norm) = rows.keys().find(|k| normalize_name(k) == norm).cloned() {
                let prior = rows.get_mut(&prior_norm).unwrap();
                for s in &c.synonyms {
                    if !prior.synonyms.iter().any(|x| x == s) {
                        prior.synonyms.push(s.clone());
                    }
                }
                for s in &c.sources {
                    if !prior.sources.iter().any(|x| x == s) {
                        prior.sources.push(s.clone());
                    }
                }
                return None;
            }
            return None;
        }
        seen.insert(norm, (c.domain.clone(), c.id.clone()));
        rows.insert(c.name.clone(), c.clone());
        Some(c)
    };

    // 1. Entity types -> type-level concepts.
    let mut type_counts: HashMap<String, i64> = HashMap::new();
    for e in store.list_entities().unwrap_or_default() {
        *type_counts.entry(e.entity_type.clone()).or_default() += 1;
    }
    for (ty, n) in &type_counts {
        let c = AutoConcept {
            id: concept_id(ty),
            name: title_case(ty),
            definition: format!(
                "Entity type '{ty}' observed in the memory graph ({n} instances)"
            ),
            domain: ty.clone(),
            grain: "type".into(),
            trust: TRUST_DRAFT.into(),
            sources: vec!["memory:entity_types".into()],
            synonyms: vec![ty.clone()],
        };
        emit(c, &mut seen, &mut concept_rows, &mut report);
    }

    // 2. Top entities by mention count -> instance concepts.
    let top_n = opts.top_entities.clamp(1, 500) as i64;
    let top: Vec<(String, String, String, i64)> = store
        .run_cypher(&format!(
            "MATCH (e:Entity)-[r:MentionedIn]->(:Memory) WITH e, count(r) AS n \
             RETURN e.canonical_name, e.entity_type, CAST(e.aliases AS STRING), n \
             ORDER BY n DESC LIMIT {top_n}"
        ))
        .unwrap_or_default()
        .into_iter()
        .map(|r| {
            (
                crate::store::as_string(&r[0]).unwrap_or_default(),
                crate::store::as_string(&r[1]).unwrap_or_default(),
                crate::store::as_string(&r[2]).unwrap_or_default(),
                crate::store::as_i64(&r[3]).unwrap_or(0),
            )
        })
        .collect();
    // concept name -> native entity id, for CONCEPT_GROUNDS edges.
    let mut entity_ids: HashMap<String, i64> = HashMap::new();
    for e in store.list_entities().unwrap_or_default() {
        entity_ids.insert(e.canonical.clone(), e.id);
    }
    let mut groundings: Vec<(String, i64)> = Vec::new();
    for (canonical, ty, aliases_json, n) in &top {
        if canonical.is_empty() {
            continue;
        }
        let aliases: Vec<String> = serde_json::from_str(aliases_json).unwrap_or_default();
        let c = AutoConcept {
            id: concept_id(canonical),
            name: canonical.clone(),
            definition: format!(
                "Instance of '{ty}' mentioned {n} times in memory"
            ),
            domain: ty.clone(),
            grain: "instance".into(),
            trust: TRUST_DRAFT.into(),
            sources: vec!["memory:top_entities".into()],
            synonyms: aliases,
        };
        if let Some(emitted) = emit(c, &mut seen, &mut concept_rows, &mut report) {
            if let Some(eid) = entity_ids.get(canonical) {
                groundings.push((emitted.id.clone(), *eid));
            }
        }
    }

    // 3. RelatesTo inventory -> CONCEPT_RELATES between type concepts.
    let mut rel_pairs: BTreeMap<(String, String, String), i64> = BTreeMap::new();
    let rel_rows = store
        .run_cypher(
            "MATCH (a:Entity)-[r:RelatesTo]->(b:Entity) \
             RETURN a.entity_type, r.relation_type, b.entity_type, count(*)",
        )
        .unwrap_or_default();
    for r in &rel_rows {
        let (a, rel, b) = (
            crate::store::as_string(&r[0]).unwrap_or_default(),
            crate::store::as_string(&r[1]).unwrap_or_default(),
            crate::store::as_string(&r[2]).unwrap_or_default(),
        );
        if a.is_empty() || b.is_empty() || rel.is_empty() {
            continue;
        }
        let n = crate::store::as_i64(&r[3]).unwrap_or(1);
        *rel_pairs.entry((a, rel, b)).or_default() += n;
    }
    // Constraint suites (OWL DOMAIN/RANGE + LinkML) join the same inventory.
    for g in store.ontology_graphs().unwrap_or_default() {
        if let Ok(suite) = crate::constraints::suite_from_ontology(store, &g.graph) {
            for e in suite.edge {
                let src = e.src_types.first().cloned().unwrap_or_default();
                let dst = e.dst_types.first().cloned().unwrap_or_default();
                if src.is_empty() || dst.is_empty() {
                    continue;
                }
                *rel_pairs.entry((src, e.relation.clone(), dst)).or_default() += 1;
            }
        }
    }
    for m in store.constraint_models().unwrap_or_default() {
        if let Ok(suite) = crate::constraints::suite_from_linkml(&m.graph, &m.content) {
            for e in suite.edge {
                let src = e.src_types.first().cloned().unwrap_or_default();
                let dst = e.dst_types.first().cloned().unwrap_or_default();
                if src.is_empty() || dst.is_empty() {
                    continue;
                }
                *rel_pairs.entry((src, e.relation.clone(), dst)).or_default() += 1;
            }
        }
    }
    // Ensure endpoint type-concepts exist, then record typed pairs.
    let mut typed_rels: Vec<(String, String, String, f64)> = Vec::new();
    let max_count = rel_pairs.values().copied().max().unwrap_or(1).max(1) as f64;
    // Collect endpoint insertions first to satisfy the borrow checker.
    let mut endpoints: BTreeSet<String> = BTreeSet::new();
    for (a, _, b) in rel_pairs.keys() {
        endpoints.insert(a.clone());
        endpoints.insert(b.clone());
    }
    for ep in endpoints {
        if ep.is_empty() {
            continue;
        }
        let c = AutoConcept {
            id: concept_id(&ep),
            name: title_case(&ep),
            definition: format!("Entity type '{ep}' (relation endpoint)"),
            domain: ep.clone(),
            grain: "type".into(),
            trust: TRUST_DRAFT.into(),
            sources: vec!["memory:rel_inventory".into()],
            synonyms: vec![ep.clone()],
        };
        emit(c, &mut seen, &mut concept_rows, &mut report);
    }
    for ((a, rel, b), n) in &rel_pairs {
        typed_rels.push((
            concept_id(a),
            concept_id(b),
            rel.clone(),
            (*n as f64 / max_count).clamp(0.05, 1.0),
        ));
    }

    // 4. Metric cues over memory contents.
    let mut metrics: Vec<AutoMetric> = Vec::new();
    if opts.include_metrics {
        let mem_rows = store
            .run_cypher("MATCH (m:Memory) RETURN m.id, m.content LIMIT 2000")
            .unwrap_or_default();
        let mut cue_hits: BTreeMap<&str, Vec<i64>> = BTreeMap::new();
        for r in &mem_rows {
            let (id, content) = (
                crate::store::as_i64(&r[0]).unwrap_or(-1),
                crate::store::as_string(&r[1]).unwrap_or_default(),
            );
            let lower = content.to_lowercase();
            for (cue, _, _) in METRIC_CUES {
                if lower.contains(*cue) {
                    cue_hits.entry(*cue).or_default().push(id);
                }
            }
        }
        for (cue, name, formula) in METRIC_CUES {
            if let Some(ids) = cue_hits.get(*cue) {
                if ids.is_empty() {
                    continue;
                }
                metrics.push(AutoMetric {
                    id: metric_id(name),
                    name: name.to_string(),
                    definition: format!(
                        "Business metric '{name}' grounded in {} memories (cue '{cue}')",
                        ids.len()
                    ),
                    formula: formula.to_string(),
                    grain: "per period".into(),
                    trust: TRUST_DRAFT.into(),
                    sources: vec!["memory:metric_cues".into()],
                });
            }
        }
    }

    // 5. Persist: concept/metric nodes (embeddings live on the node for
    // the native HNSW index, plus a copy in the SQLite fallback cache),
    // relations, grounding edges. Rebuild the native index last so it
    // compacts the delete+insert churn of the refresh.
    for c in concept_rows.values() {
        let emb = embed_text(extractor, &format!("{}: {}", c.name, c.definition))?;
        upsert_concept_node(store, c, &emb)?;
        vecdb.upsert("concept", &c.id, &c.name, &c.definition, &emb)?;
    }
    report.concepts = concept_rows.len();
    for m in &metrics {
        let emb = embed_text(extractor, &format!("{}: {} {}", m.name, m.definition, m.formula))?;
        upsert_metric_node(store, m, &emb)?;
        vecdb.upsert("metric", &m.id, &m.name, &m.definition, &emb)?;
    }
    report.metrics = metrics.len();
    for (src, dst, rel, conf) in &typed_rels {
        store.run_params(
            "MATCH (a:AutoConcept), (b:AutoConcept) WHERE a.id = $src AND b.id = $dst \
             CREATE (a)-[:CONCEPT_RELATES {relation_type: $rel, confidence: $conf, sources: $sources}]->(b)",
            vec![
                ("src", lbug::Value::String(src.clone())),
                ("dst", lbug::Value::String(dst.clone())),
                ("rel", lbug::Value::String(rel.clone())),
                ("conf", lbug::Value::Double(*conf)),
                (
                    "sources",
                    lbug::Value::Json(serde_json::json!(["memory:rel_inventory"])),
                ),
            ],
        )?;
        report.relationships += 1;
    }
    for (cid, eid) in &groundings {
        store.run_params(
            "MATCH (c:AutoConcept), (e:Entity) WHERE c.id = $cid AND e.id = $eid \
             CREATE (c)-[:CONCEPT_GROUNDS {confidence: $conf}]->(e)",
            vec![
                ("cid", lbug::Value::String(cid.clone())),
                ("eid", lbug::Value::Int64(*eid)),
                ("conf", lbug::Value::Double(0.9)),
            ],
        )?;
        report.groundings += 1;
    }
    // Metric evidence: cue memories.
    if !metrics.is_empty() {
        let mem_rows = store
            .run_cypher("MATCH (m:Memory) RETURN m.id, m.content LIMIT 2000")
            .unwrap_or_default();
        for m in &metrics {
            let cue = METRIC_CUES
                .iter()
                .find(|(_, name, _)| name == &m.name)
                .map(|(c, _, _)| *c)
                .unwrap_or("");
            for r in &mem_rows {
                let (id, content) = (
                    crate::store::as_i64(&r[0]).unwrap_or(-1),
                    crate::store::as_string(&r[1]).unwrap_or_default(),
                );
                if !cue.is_empty() && content.to_lowercase().contains(cue) {
                    store.run_params(
                        "MATCH (m:AutoMetric), (x:Memory) WHERE m.id = $mid AND x.id = $xid \
                         CREATE (m)-[:METRIC_EVIDENCE {via: $via}]->(x)",
                        vec![
                            ("mid", lbug::Value::String(m.id.clone())),
                            ("xid", lbug::Value::Int64(id)),
                            ("via", lbug::Value::String(format!("cue:{cue}"))),
                        ],
                    )?;
                    report.evidence += 1;
                }
            }
        }
    }
    // Native HNSW over the fresh embeddings (no-op offline: the SQLite
    // cache above keeps grounding working with zero extensions).
    ensure_vector_index(store);
    Ok(report)
}

fn title_case(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(c) => c.to_ascii_uppercase().to_string() + chars.as_str(),
        None => String::new(),
    }
}

// ---------------------------------------------------------------------------
// Reads: list / certify / deprecate
// ---------------------------------------------------------------------------

pub fn list_concepts(store: &Store, trust: Option<&str>) -> Result<Vec<AutoConcept>> {
    let rows = match trust {
        Some(t) => store.run_params(
            "MATCH (c:AutoConcept) WHERE c.trust = $t RETURN c.id, c.name, c.definition, c.domain, c.grain, c.trust, CAST(c.sources AS STRING), CAST(c.synonyms AS STRING) ORDER BY c.name",
            vec![("t", lbug::Value::String(t.to_string()))],
        )?,
        None => store.run_cypher(
            "MATCH (c:AutoConcept) RETURN c.id, c.name, c.definition, c.domain, c.grain, c.trust, CAST(c.sources AS STRING), CAST(c.synonyms AS STRING) ORDER BY c.name",
        )?,
    };
    rows.iter().map(|r| row_to_concept(r)).collect()
}

pub fn list_metrics(store: &Store, trust: Option<&str>) -> Result<Vec<AutoMetric>> {
    let rows = match trust {
        Some(t) => store.run_params(
            "MATCH (m:AutoMetric) WHERE m.trust = $t RETURN m.id, m.name, m.definition, m.formula, m.grain, m.trust, CAST(m.sources AS STRING) ORDER BY m.name",
            vec![("t", lbug::Value::String(t.to_string()))],
        )?,
        None => store.run_cypher(
            "MATCH (m:AutoMetric) RETURN m.id, m.name, m.definition, m.formula, m.grain, m.trust, CAST(m.sources AS STRING) ORDER BY m.name",
        )?,
    };
    rows.iter().map(|r| row_to_metric(r)).collect()
}

fn str_list_cell(v: &lbug::Value) -> Vec<String> {
    match v {
        lbug::Value::Json(serde_json::Value::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_str().map(str::to_string))
            .collect(),
        lbug::Value::Json(other) => serde_json::from_str::<Vec<String>>(&other.to_string())
            .unwrap_or_default(),
        lbug::Value::String(s) => serde_json::from_str::<Vec<String>>(s).unwrap_or_default(),
        _ => vec![],
    }
}

fn row_to_concept(r: &[lbug::Value]) -> Result<AutoConcept> {
    Ok(AutoConcept {
        id: crate::store::as_string(&r[0])?,
        name: crate::store::as_string(&r[1])?,
        definition: crate::store::as_string(&r[2]).unwrap_or_default(),
        domain: crate::store::as_string(&r[3]).unwrap_or_default(),
        grain: crate::store::as_string(&r[4]).unwrap_or_else(|_| "type".into()),
        trust: crate::store::as_string(&r[5]).unwrap_or_else(|_| TRUST_DRAFT.into()),
        sources: str_list_cell(&r[6]),
        synonyms: str_list_cell(&r[7]),
    })
}

fn row_to_metric(r: &[lbug::Value]) -> Result<AutoMetric> {
    Ok(AutoMetric {
        id: crate::store::as_string(&r[0])?,
        name: crate::store::as_string(&r[1])?,
        definition: crate::store::as_string(&r[2]).unwrap_or_default(),
        formula: crate::store::as_string(&r[3]).unwrap_or_default(),
        grain: crate::store::as_string(&r[4]).unwrap_or_default(),
        trust: crate::store::as_string(&r[5]).unwrap_or_else(|_| TRUST_DRAFT.into()),
        sources: str_list_cell(&r[6]),
    })
}

/// Expert judgment: promote a concept or metric to `certified`.
/// Returns true when a row was updated.
pub fn certify(store: &Store, name_or_id: &str) -> Result<bool> {
    Ok(set_trust(store, name_or_id, TRUST_CERTIFIED)? > 0)
}

/// Retire a concept or metric.
pub fn deprecate(store: &Store, name_or_id: &str) -> Result<bool> {
    Ok(set_trust(store, name_or_id, TRUST_DEPRECATED)? > 0)
}

fn set_trust(store: &Store, name_or_id: &str, trust: &str) -> Result<usize> {
    let mut n = 0;
    for label in ["AutoConcept", "AutoMetric"] {
        let rows = store.run_params(
            &format!(
                "MATCH (n:{label}) WHERE n.id = $q OR n.name = $q SET n.trust = $t RETURN n.id"
            ),
            vec![
                ("q", lbug::Value::String(name_or_id.to_string())),
                ("t", lbug::Value::String(trust.to_string())),
            ],
        )?;
        n += rows.len();
    }
    Ok(n)
}

// ---------------------------------------------------------------------------
// Ground: question -> trusted context + query sketches + steps
// ---------------------------------------------------------------------------

/// One grounded hit: a concept or metric with its fused score.
#[derive(Debug, Clone, serde::Serialize)]
pub struct GroundHit {
    pub kind: String,
    pub id: String,
    pub name: String,
    pub score: f32,
    pub trust: String,
    pub definition: String,
}

/// Grounded answer context for one question: what each business term
/// means, where it lives, how it connects, and how to calculate it —
/// plus the retrieval steps so agents (and reviewers) can audit them.
///
/// NOTE: `cypher`/`sql` are prototype sketches from templates, not a
/// text-to-query engine. In production, hand `hits` + the planned path
/// to a specialized text-to-Cypher/SQL model and validate its output
/// against the catalog before running it.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Grounding {
    pub question: String,
    pub hits: Vec<GroundHit>,
    /// Parameterized Cypher over the memory graph (prototype sketch —
    /// production text-to-Cypher belongs to a specialized model).
    pub cypher: String,
    /// SQLite sketch over the intake staging tables.
    pub sql: String,
    pub steps: Vec<String>,
    pub warnings: Vec<String>,
    /// Audit row id for this grounding (`auto-onto feedback <id> ...`).
    /// -1 when the log write failed.
    pub feedback_id: i64,
}

pub fn ground_question(
    store: &Store,
    vecdb: &AutoVecDb,
    extractor: &mut dyn Extractor,
    question: &str,
    top_k: usize,
) -> Result<Grounding> {
    let top_k = top_k.clamp(1, 25);
    let qemb = embed_text(extractor, question)?;
    // Semantic kNN: native HNSW first, SQLite brute-force cache when the
    // extension is unavailable. Lexical (FTS/cues) always stays SQLite —
    // the compact symbolic index ("runs" -> `ceo of`).
    let mut vec_hits: Vec<(String, String, f32)> = Vec::new();
    let mut vec_via = "sqlite-fallback";
    if ensure_vector_extension(store) {
        let mut native = Vec::new();
        for (table, idx) in [
            ("AutoConcept", CONCEPT_VEC_INDEX),
            ("AutoMetric", METRIC_VEC_INDEX),
        ] {
            match query_native_vectors(store, table, idx, &qemb, top_k * 2) {
                Ok(rows) => native.extend(rows),
                Err(_) => {
                    native.clear();
                    break;
                }
            }
        }
        if !native.is_empty() {
            native.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
            native.truncate(top_k * 2);
            vec_hits = native;
            vec_via = "native-hnsw";
        }
    }
    if vec_hits.is_empty() {
        vec_hits = vecdb.search_vector(&qemb, None, top_k * 2).unwrap_or_default();
    }
    let lex_hits = vecdb
        .search_lexical(question, None, top_k * 2)
        .unwrap_or_default();

    // Fuse: learned linear model (or heuristic defaults before the
    // first `learn`): score = w_vec*v + w_lex*l + w_cert*certified +
    // w_alias*alias - w_dep*deprecated. Lexical always stays SQLite —
    // the compact symbolic index ("runs" -> `ceo of`).
    let weights = load_weights(vecdb).ok().flatten().unwrap_or_default();
    let weights_learned = load_weights(vecdb).ok().flatten().is_some();
    let alias_ids = alias_hits(vecdb, question);
    let trust_of = |id: &str| -> String {
        store
            .run_params(
                "MATCH (c:AutoConcept) WHERE c.id = $id RETURN c.trust LIMIT 1",
                vec![("id", lbug::Value::String(id.to_string()))],
            )
            .ok()
            .and_then(|r| r.into_iter().next())
            .and_then(|r| crate::store::as_string(&r[0]).ok())
            .unwrap_or_else(|| {
                store
                    .run_params(
                        "MATCH (m:AutoMetric) WHERE m.id = $id RETURN m.trust LIMIT 1",
                        vec![("id", lbug::Value::String(id.to_string()))],
                    )
                    .ok()
                    .and_then(|r| r.into_iter().next())
                    .and_then(|r| crate::store::as_string(&r[0]).ok())
                    .unwrap_or_else(|| TRUST_DRAFT.into())
            })
    };
    let def_of = |id: &str| -> (String, String) {
        if let Some(r) = store
            .run_params(
                "MATCH (c:AutoConcept) WHERE c.id = $id RETURN c.name, c.definition LIMIT 1",
                vec![("id", lbug::Value::String(id.to_string()))],
            )
            .ok()
            .and_then(|r| r.into_iter().next())
        {
            return (
                "concept".into(),
                crate::store::as_string(&r[1]).unwrap_or_default(),
            );
        }
        if let Some(r) = store
            .run_params(
                "MATCH (m:AutoMetric) WHERE m.id = $id RETURN m.name, m.definition LIMIT 1",
                vec![("id", lbug::Value::String(id.to_string()))],
            )
            .ok()
            .and_then(|r| r.into_iter().next())
        {
            return (
                "metric".into(),
                crate::store::as_string(&r[1]).unwrap_or_default(),
            );
        }
        (String::new(), String::new())
    };
    let mut fused: HashMap<String, (String, f32, f32)> = HashMap::new();
    for (id, name, s) in &vec_hits {
        let e = fused.entry(id.clone()).or_insert_with(|| (name.clone(), 0.0, 0.0));
        e.1 = *s;
    }
    for (id, name, s) in &lex_hits {
        let e = fused.entry(id.clone()).or_insert_with(|| (name.clone(), 0.0, 0.0));
        e.2 = *s;
    }
    let mut scored: Vec<(GroundHit, f32, f32, f32)> = fused
        .into_iter()
        .map(|(id, (name, v, l))| {
            let trust = trust_of(&id);
            let alias = f32::from(alias_ids.iter().any(|a| a == &id));
            let score = weights.dot(
                v,
                l,
                f32::from(trust == TRUST_CERTIFIED),
                f32::from(trust == TRUST_DEPRECATED),
                alias,
            );
            let (kind, definition) = def_of(&id);
            (
                GroundHit {
                    kind,
                    id,
                    name,
                    score,
                    trust,
                    definition,
                },
                v,
                l,
                alias,
            )
        })
        .collect();
    scored.sort_by(|a, b| b.0.score.partial_cmp(&a.0.score).unwrap());
    scored.truncate(top_k);
    // A "certified"-style question hard-filters grounding to certified
    // entries (never silently) — before logging, so the audit trail
    // records what was actually shown.
    let mut warnings: Vec<String> = Vec::new();
    if cert_only(question) {
        if scored.iter().any(|(h, _, _, _)| h.trust == TRUST_CERTIFIED) {
            scored.retain(|(h, _, _, _)| h.trust == TRUST_CERTIFIED);
        } else {
            warnings.push(
                "question asks for certified context but none matched; showing drafts".into(),
            );
        }
    }
    // What the agent saw, with per-source components for the fitter.
    let fb_hits: Vec<FeedbackHit> = scored
        .iter()
        .map(|(h, v, l, a)| FeedbackHit {
            id: h.id.clone(),
            name: h.name.clone(),
            kind: h.kind.clone(),
            v: *v,
            l: *l,
            trust: h.trust.clone(),
            alias: *a,
        })
        .collect();
    let hits: Vec<GroundHit> = scored.into_iter().map(|(h, _, _, _)| h).collect();

    // Query sketches from the top hits.
    let (cypher, sql, mut sketch_warnings, mut sketch_steps) = sketches(store, question, &hits);
    warnings.append(&mut sketch_warnings);
    // Audit trail for the learning loop: what was shown, under which
    // weights. Experts adjudicate with `auto-onto feedback <id>`.
    let feedback_id = log_feedback(vecdb, question, &fb_hits, vec_via, &weights).unwrap_or(-1);
    let mut steps = vec![format!(
        "retrieved {} ontology entries (vector via {vec_via} + SQLite FTS/lexical, {}; {})",
        hits.len(),
        if weights_learned {
            "learned fusion"
        } else {
            "heuristic fusion (no fitted weights yet — run `auto-onto learn`)"
        },
        if feedback_id >= 0 {
            format!("feedback #{feedback_id}")
        } else {
            "feedback log unavailable".to_string()
        },
    )];
    if let Some(h) = hits.first() {
        steps.push(format!(
            "ground '{}' -> {} '{}' [trust={}] (score {:.2})",
            question
                .split_whitespace()
                .take(8)
                .collect::<Vec<_>>()
                .join(" "),
            h.kind,
            h.name,
            h.trust,
            h.score
        ));
    }
    for id in &alias_ids {
        let name = vec_hits
            .iter()
            .find(|(i, _, _)| i == id)
            .map(|(_, n, _)| n.clone())
            .or_else(|| {
                lex_hits
                    .iter()
                    .find(|(i, _, _)| i == id)
                    .map(|(_, n, _)| n.clone())
            })
            .unwrap_or_else(|| id.clone());
        steps.push(format!(
            "alias cue grounded '{name}' (+{:.2})",
            weights.w_alias
        ));
    }
    steps.push("checked generated query against the catalog (concepts + relations exist)".into());
    steps.append(&mut sketch_steps);
    steps.push("returned SQL/Cypher with steps for audit".into());

    Ok(Grounding {
        question: question.to_string(),
        hits,
        cypher,
        sql,
        steps,
        warnings,
        feedback_id,
    })
}

fn sketches(store: &Store, question: &str, hits: &[GroundHit]) -> (String, String, Vec<String>, Vec<String>) {
    let mut warnings = Vec::new();
    let concepts: Vec<&GroundHit> = hits.iter().filter(|h| h.kind == "concept").collect();
    let metrics: Vec<&GroundHit> = hits.iter().filter(|h| h.kind == "metric").collect();
    let time = extract_time(question);
    let status_pred = status_filter(question);

    // ---- multi-hop path planning (up to MAX_HOPS) ----
    // Concepts ground to instances, but relations live at type level, so
    // each hit is anchored to its type concept and BFS runs over
    // CONCEPT_RELATES between consecutive anchors in score order.
    let plan = plan_path(store, &concepts);
    for w in &plan.unreached {
        warnings.push(format!("no governed path to '{w}' within {MAX_HOPS} hops; left out of the sketch"));
    }
    if plan.hops.is_empty() {
        warnings.push(
            "no governed CONCEPT_RELATES edge between the top concepts; \
             Cypher falls back to co-occurrence (RelatesTo/coOccurs)"
                .into(),
        );
    }

    let status_active = status_pred;
    let mem_pred = if status_active { "m.status = 'active'" } else { "true" };
    let mem_pred_sql = if status_active { "m.status = 'active'" } else { "1 = 1" };

    let cypher = if concepts.is_empty() {
        format!("MATCH (m:Memory) WHERE {mem_pred} RETURN m.content LIMIT 10")
    } else if concepts.len() == 1 || plan.hops.is_empty() {
        if concepts.len() == 1 {
            format!(
                "MATCH (e:Entity)-[:MentionedIn]->(m:Memory) WHERE e.canonical_name = '{}' \
                 AND {mem_pred} RETURN m.content ORDER BY m.importance DESC LIMIT 10",
                escape_lit(&concepts[0].name)
            )
        } else {
            // Hits share no governed path: pin the top concepts and fall
            // back to co-occurrence, still catalog-checked.
            let names: Vec<String> = concepts
                .iter()
                .take(3)
                .map(|c| format!("'{}'", escape_lit(&c.name)))
                .collect();
            format!(
                "MATCH (a:Entity)-[r:RelatesTo]->(b:Entity), (a)-[:MentionedIn]->(m:Memory) \
                 WHERE a.canonical_name IN [{}] AND r.relation_type = 'coOccurs' \
                 AND {mem_pred} RETURN a.canonical_name, r.relation_type, \
                 b.canonical_name, m.content LIMIT 25",
                names.join(", "),
            )
        }
    } else {
        cypher_for_path(&plan, &time, mem_pred)
    };

    let sql = if metrics.is_empty() && concepts.is_empty() {
        format!("SELECT content FROM node_Memory WHERE {mem_pred_sql} LIMIT 10;")
    } else if plan.hops.is_empty() {
        if let Some(m) = metrics.first() {
            format!(
                "-- metric '{}': {}\nSELECT m.content FROM node_Memory m \
                 JOIN rel_MentionedIn r ON r.dst_id = m.id JOIN node_Entity e ON e.id = r.src_id \
                 WHERE {mem_pred_sql} AND e.canonical_name LIKE '%{}%' LIMIT 25;",
                m.name,
                m.definition,
                escape_like(&concepts.first().map(|c| c.name.clone()).unwrap_or_default())
            )
        } else {
            let like = concepts
                .first()
                .map(|c| format!("e.canonical_name LIKE '%{}%'", escape_like(&c.name)))
                .unwrap_or_default();
            format!(
                "SELECT m.content, e.canonical_name FROM node_Memory m \
                 JOIN rel_MentionedIn r ON r.dst_id = m.id JOIN node_Entity e ON e.id = r.src_id \
                 WHERE {mem_pred_sql} AND {like} LIMIT 25;"
            )
        }
    } else {
        sql_for_path(&plan, &time, mem_pred_sql, metrics.first().copied())
    };
    // Auditable planner steps: path, time window, status mode.
    let mut planner_steps = Vec::new();
    if !plan.hops.is_empty() {
        let mut desc = String::new();
        for (i, node) in plan.nodes.iter().enumerate() {
            if i > 0 {
                desc.push_str(&format!(" -[{}]-> ", plan.hops[i - 1]));
            }
            desc.push_str(&node.instance.clone().unwrap_or_else(|| node.domain.clone()));
        }
        planner_steps.push(format!("planned {}-hop governed path: {}", plan.hops.len(), desc));
    }
    if !time.from.is_empty() || !time.to.is_empty() {
        planner_steps.push(format!(
            "applied time filter from '{}' to '{}' (tense '{}') on every hop",
            if time.from.is_empty() { "-∞" } else { &time.from },
            if time.to.is_empty() { "+∞" } else { &time.to },
            if time.tense.is_empty() { "unknown" } else { &time.tense },
        ));
    }
    if !status_active {
        planner_steps.push("status filter off per question (any lifecycle status)".into());
    } else {
        planner_steps.push("filtered to active memories".into());
    }
    (cypher, sql, warnings, planner_steps)
}

/// Max governed hops in one sketch: bounds the Cypher/SQL fan-out and
/// keeps the question answerable in a single auditable query.
const MAX_HOPS: usize = 3;

/// One planned node: a type-level ontology stop plus how to bind it to
/// the memory graph (an instance name when a hit grounds there, else the
/// entity type from the concept's domain).
#[derive(Debug, Clone)]
struct PlanNode {
    /// `Some(name)` pins an instance; `None` matches the whole type.
    instance: Option<String>,
    domain: String,
}

/// A governed multi-hop path: `nodes[i] -hops[i]-> nodes[i+1]`.
#[derive(Debug, Clone, Default)]
struct PathPlan {
    nodes: Vec<PlanNode>,
    hops: Vec<String>,
    unreached: Vec<String>,
}

/// BFS shortest path over CONCEPT_RELATES (directed), capped at
/// [`MAX_HOPS`]. Returns the relation labels along the path, or `None`
/// when unreachable in budget.
fn bfs_path(
    adj: &std::collections::HashMap<String, Vec<(String, String)>>,
    from: &str,
    to: &str,
) -> Option<Vec<(String, String)>> {
    if from == to {
        return Some(vec![]);
    }
    let mut prev: std::collections::HashMap<String, (String, String)> =
        std::collections::HashMap::new();
    let mut queue = std::collections::VecDeque::from([from.to_string()]);
    prev.insert(from.to_string(), (String::new(), String::new()));
    while let Some(cur) = queue.pop_front() {
        // Depth of `cur` = hops from `from`; never expand past budget.
        let mut depth = 0;
        let mut probe = cur.as_str();
        while let Some((par, _)) = prev.get(probe) {
            if par.is_empty() {
                break;
            }
            depth += 1;
            probe = par;
        }
        if depth >= MAX_HOPS {
            continue;
        }
        if let Some(nexts) = adj.get(&cur) {
            for (rel, nxt) in nexts {
                if prev.contains_key(nxt) {
                    continue;
                }
                prev.insert(nxt.clone(), (cur.clone(), rel.clone()));
                if nxt == to {
                    let mut path = vec![];
                    let mut at = to.to_string();
                    while at != from {
                        let (par, rel) = prev.get(&at).cloned().unwrap_or_default();
                        path.push((rel, at.clone()));
                        at = par;
                    }
                    path.reverse();
                    return Some(path);
                }
                queue.push_back(nxt.clone());
            }
        }
    }
    None
}

/// Plan a governed path through the hit concepts in score order.
/// Instance hits anchor to their type concept; type hits anchor to
/// themselves. Consecutive anchors join by BFS; the first unreachable
/// leg stops the chain (the rest is reported via `unreached`).
fn plan_path(store: &Store, concepts: &[&GroundHit]) -> PathPlan {
    let mut plan = PathPlan::default();
    if concepts.is_empty() {
        return plan;
    }
    // Concept metadata + full CONCEPT_RELATES adjacency in two queries.
    let mut meta: std::collections::HashMap<String, (String, String, String)> =
        std::collections::HashMap::new();
    for r in store
        .run_cypher("MATCH (c:AutoConcept) RETURN c.id, c.name, c.domain, c.grain")
        .unwrap_or_default()
    {
        if let (Ok(id), Ok(name), Ok(domain), Ok(grain)) = (
            crate::store::as_string(&r[0]),
            crate::store::as_string(&r[1]),
            crate::store::as_string(&r[2]),
            crate::store::as_string(&r[3]),
        ) {
            meta.insert(id, (name, domain, grain));
        }
    }
    let mut adj: std::collections::HashMap<String, Vec<(String, String)>> =
        std::collections::HashMap::new();
    for r in store
        .run_cypher(
            "MATCH (u:AutoConcept)-[e:CONCEPT_RELATES]->(v:AutoConcept) \
             RETURN u.id, e.relation_type, v.id",
        )
        .unwrap_or_default()
    {
        if let (Ok(a), Ok(rel), Ok(b)) = (
            crate::store::as_string(&r[0]),
            crate::store::as_string(&r[1]),
            crate::store::as_string(&r[2]),
        ) {
            adj.entry(a).or_default().push((rel, b));
        }
    }
    let anchor_of = |h: &GroundHit| -> String {
        let dom = meta
            .get(&h.id)
            .map(|(_, d, _)| d.clone())
            .unwrap_or_default();
        let grain = meta
            .get(&h.id)
            .map(|(_, _, g)| g.clone())
            .unwrap_or_default();
        if grain == "instance" && !dom.is_empty() {
            concept_id(&dom)
        } else {
            h.id.clone()
        }
    };
    // Anchors in score order, consecutive duplicates collapsed.
    let mut anchors: Vec<(String, &GroundHit)> = Vec::new();
    for h in concepts {
        let a = anchor_of(h);
        if anchors.last().map(|(id, _)| id) != Some(&a) {
            anchors.push((a, h));
        }
    }
    // Chain greedily from every start; keep the cover-most run so hit
    // order (score) never dictates path direction on a directed graph.
    // Each run: repeatedly jump to the nearest reachable anchor.
    let mut best: Vec<(String, String, String)> = vec![]; // (node_id, rel, node_id)...
    let mut best_covered: Vec<bool> = vec![];
    for start in 0..anchors.len() {
        let mut covered = vec![false; anchors.len()];
        covered[start] = true;
        let mut legs: Vec<(String, String, String)> = vec![]; // (from, rel, to)
        let mut cur = start;
        loop {
            if legs.len() >= MAX_HOPS {
                break;
            }
            let mut hop_to: Option<(usize, Vec<(String, String)>)> = None;
            for (j, (aid, _)) in anchors.iter().enumerate() {
                if covered[j] {
                    continue;
                }
                if let Some(path) = bfs_path(&adj, &anchors[cur].0, aid) {
                    if legs.len() + path.len() > MAX_HOPS {
                        continue;
                    }
                    let take = hop_to.as_ref().map(|(_, p): &(_, Vec<(String,String)>)| p.len()).unwrap_or(usize::MAX);
                    if path.len() < take {
                        hop_to = Some((j, path));
                    }
                }
            }
            match hop_to {
                Some((j, path)) => {
                    let mut from = anchors[cur].0.clone();
                    for (rel, to) in path {
                        legs.push((from, rel, to.clone()));
                        from = to;
                    }
                    covered[j] = true;
                    cur = j;
                }
                None => break,
            }
        }
        let n_covered: usize = covered.iter().filter(|c| **c).count();
        let best_n: usize = best_covered.iter().filter(|c| **c).count();
        if n_covered > best_n || (n_covered == best_n && legs.len() < best.len()) {
            best = legs;
            best_covered = covered;
        }
    }
    if best.is_empty() {
        return plan; // single anchor or nothing reachable: callers fall back.
    }
    // Materialize nodes/hops from the winning run.
    plan.nodes.push(node_for(&best[0].0, &meta, concepts));
    for (_, rel, to) in &best {
        plan.hops.push(rel.clone());
        plan.nodes.push(node_for(to, &meta, concepts));
    }
    for (j, (.., hit)) in anchors.iter().enumerate() {
        if !best_covered[j] {
            plan.unreached.push(hit.name.clone());
        }
    }
    plan
}

/// Bind one type-level stop to the memory graph: prefer an instance hit
/// grounded at this type, else match the whole entity type.
fn node_for(
    type_id: &str,
    meta: &std::collections::HashMap<String, (String, String, String)>,
    concepts: &[&GroundHit],
) -> PlanNode {
    let domain = meta
        .get(type_id)
        .map(|(_, d, _)| d.clone())
        .unwrap_or_default();
    let instance = concepts
        .iter()
        .filter(|h| {
            meta.get(&h.id).map(|(_, d, g)| (d.clone(), g.clone()))
                == Some((domain.clone(), "instance".to_string()))
        })
        .map(|h| h.name.clone())
        .next();
    // A type hit pins the type explicitly (same binding, clearer audit).
    PlanNode { instance, domain }
}

/// Cypher for a planned path: one RelatesTo pattern per governed hop,
/// node predicates from instance/type bindings, temporal predicates per
/// hop from the question's time filter, evidence via MentionedIn.
///
/// Prototype template — production text-to-Cypher belongs to a
/// specialized model; this sketch shows the model what the catalog
/// supports and gives reviewers something auditable.
fn cypher_for_path(plan: &PathPlan, time: &TimeFilter, mem_pred: &str) -> String {
    let n = plan.nodes.len();
    let mut patt = String::new();
    for i in 0..n {
        if i > 0 {
            patt.push_str(&format!("-[r{i}:RelatesTo]->"));
        }
        patt.push_str(&format!("(n{i}:Entity)"));
    }
    patt.push_str(&format!(", (n{}:Entity)-[:MentionedIn]->(m:Memory)", n - 1));
    let mut conds: Vec<String> = Vec::new();
    for (i, node) in plan.nodes.iter().enumerate() {
        if let Some(name) = &node.instance {
            conds.push(format!("n{i}.canonical_name = '{}'", escape_lit(name)));
        } else if !node.domain.is_empty() {
            conds.push(format!(
                "toLower(n{i}.entity_type) = '{}'",
                escape_lit(&node.domain.to_lowercase())
            ));
        }
    }
    for (i, rel) in plan.hops.iter().enumerate() {
        conds.push(format!("r{}.relation_type = '{}'", i + 1, escape_lit(rel)));
    }
    for i in 1..=plan.hops.len() {
        conds.extend(temporal_pred_cypher(&format!("r{i}"), time));
    }
    conds.push(mem_pred.to_string());
    let mut ret: Vec<String> = Vec::new();
    for i in 0..n {
        ret.push(format!("n{i}.canonical_name AS n{i}"));
    }
    for i in 1..=plan.hops.len() {
        ret.push(format!("r{i}.relation_type AS r{i}"));
    }
    ret.push("m.content AS evidence".to_string());
    format!("MATCH {} WHERE {} RETURN {} LIMIT 25", patt, conds.join(" AND "), ret.join(", "))
}

/// SQLite sketch of the same path over the staging tables
/// (`node_Entity` / `rel_RelatesTo` / `rel_MentionedIn` / `node_Memory`).
/// Same prototype caveat as [`cypher_for_path`].
fn sql_for_path(
    plan: &PathPlan,
    time: &TimeFilter,
    mem_pred_sql: &str,
    metric: Option<&GroundHit>,
) -> String {
    let mut from = "node_Entity e0".to_string();
    for i in 1..plan.nodes.len() {
        from.push_str(&format!(
            " JOIN rel_RelatesTo r{i} ON r{i}.src_id = e{} JOIN node_Entity e{i} ON e{i}.id = r{i}.dst_id",
            i - 1
        ));
    }
    let last = plan.nodes.len() - 1;
    from.push_str(&format!(
        " JOIN rel_MentionedIn men ON men.src_id = e{last} JOIN node_Memory m ON m.id = men.dst_id"
    ));
    let mut conds: Vec<String> = Vec::new();
    for (i, node) in plan.nodes.iter().enumerate() {
        if let Some(name) = &node.instance {
            conds.push(format!("e{i}.canonical_name = '{}'", escape_like(name)));
        } else if !node.domain.is_empty() {
            conds.push(format!(
                "LOWER(e{i}.entity_type) = '{}'",
                escape_like(&node.domain.to_lowercase())
            ));
        }
    }
    for (i, rel) in plan.hops.iter().enumerate() {
        conds.push(format!("r{}.relation_type = '{}'", i + 1, escape_like(rel)));
    }
    for i in 1..=plan.hops.len() {
        conds.extend(temporal_pred_sql(&format!("r{i}"), time));
    }
    conds.push(mem_pred_sql.to_string());
    let mut sel = vec!["m.content".to_string()];
    for i in 0..plan.nodes.len() {
        sel.push(format!("e{i}.canonical_name AS e{i}"));
    }
    let mut out = format!("SELECT {} FROM {} WHERE {} LIMIT 25;", sel.join(", "), from, conds.join(" AND "));
    if let Some(m) = metric {
        out = format!("-- metric '{}': {}\n{}", m.name, m.definition, out);
    }
    out
}

fn escape_lit(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\'', "\\'")
}

fn escape_like(s: &str) -> String {
    s.replace('\'', "''")
}

// ---------------------------------------------------------------------------
// Time + status filters: timestamps and trust pushdown for multi-hop sketches
// ---------------------------------------------------------------------------

/// Known-true window parsed from the question ("before 2020", "since
/// April 2021", "between 2018 and 2020"); "" means unbounded — the
/// same open-world convention as [`crate::store::EdgeMeta`].
#[derive(Debug, Clone, Default)]
struct TimeFilter {
    from: String,
    to: String,
    tense: String,
}

/// Whether the question asks for governed context only
/// ("certified ...", "approved ...", "official ...").
fn cert_only(question: &str) -> bool {
    let q = format!(" {q} ", q = question.to_lowercase());
    [" certified ", " approved ", " governed ", " trusted ", " official "]
        .iter()
        .any(|cue| q.contains(cue))
}

/// Whether memory-status filtering stays on. Explicit "include the
/// history" phrasing (any status) turns the default `active`-only
/// predicate off; temporal words like "former"/"ex-" do NOT — they
/// are time filters, handled by [`extract_time`].
fn status_filter(question: &str) -> bool {
    let q = question.to_lowercase();
    !q.contains("any status")
        && !q.contains("all statuses")
        && !q.contains("including superseded")
        && !q.contains("including quarantined")
        && !q.contains("needs review")
}

fn month_len(month: u32, year: i32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        _ => 30,
    }
}

fn month_num(name: &str) -> Option<u32> {
    [
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    ]
    .iter()
    .position(|m| *m == name)
    .map(|i| i as u32 + 1)
}

/// Parse an explicit time window plus tense out of a question. Mirrors
/// the pipeline's `resolve_time_range` cue sets, minus the statement
/// date (a question has none — past tense alone narrows nothing).
fn extract_time(question: &str) -> TimeFilter {
    let q = question.to_lowercase();
    let words: Vec<&str> = q
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .collect();
    let has = |cues: &[&str]| words.iter().any(|w| cues.contains(w));
    let tense = if has(&["will", "shall"]) {
        "future"
    } else if has(&["was", "were", "had", "did", "formerly", "former", "previously", "ex"]) {
        "past"
    } else if has(&["is", "are", "now", "currently", "today"]) {
        "present"
    } else {
        ""
    }
    .to_string();
    let mut out = TimeFilter {
        tense,
        ..Default::default()
    };
    let year = |s: &str| s.parse::<i32>().ok().filter(|y| (1900..2100).contains(y));
    let find_year = |re: &Regex| -> Option<i32> {
        re.captures(&q).and_then(|c| c.get(1)?.as_str().parse::<i32>().ok()).filter(|y| (1900..2100).contains(y))
    };
    let _ = year;
    // "between 2018 and 2020" pins both ends.
    if let Some(c) = Regex::new(r"\bbetween\s+((?:19|20)\d{2})\s+and\s+((?:19|20)\d{2})\b")
        .ok()
        .and_then(|re| re.captures(&q))
    {
        let (mut a, mut b): (i32, i32) = (
            c.get(1).and_then(|m| m.as_str().parse().ok()).unwrap_or(0),
            c.get(2).and_then(|m| m.as_str().parse().ok()).unwrap_or(0),
        );
        if a > 0 && b > 0 {
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            out.from = format!("{a:04}-01-01");
            out.to = format!("{b:04}-12-31");
            return out;
        }
    }
    // Directed cues around an explicit year.
    let directed = [
        (r"\bbefore\s+((?:19|20)\d{2})\b", true, false),
        (r"\buntil\s+((?:19|20)\d{2})\b", true, false),
        (r"\btill\s+((?:19|20)\d{2})\b", true, false),
        (r"\bby\s+((?:19|20)\d{2})\b", true, false),
        (r"\bafter\s+((?:19|20)\d{2})\b", false, true),
        (r"\bsince\s+((?:19|20)\d{2})\b", false, true),
        (r"\bfrom\s+((?:19|20)\d{2})\b", false, true),
    ];
    for (pat, is_to, is_from) in directed {
        if let Some(y) = Regex::new(pat).ok().and_then(|re| find_year(&re)) {
            if is_to {
                out.to = format!("{y:04}-01-01");
            }
            if is_from {
                out.from = format!("{y:04}-01-01");
            }
            return out;
        }
    }
    // Full month dates ("since April 2021", "April 22, 1904") pin the
    // month; a bare year ("in 2020") pins the calendar year.
    if let Some(c) = Regex::new(
        r"(?i)\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+(\d{1,2},\s*)?((?:19|20)\d{2})\b",
    )
    .ok()
    .and_then(|re| re.captures(&q))
    {
        let month = month_num(&c.get(1).map(|m| m.as_str().to_lowercase()).unwrap_or_default())
            .unwrap_or(1);
        let y: i32 = c.get(3).and_then(|m| m.as_str().parse().ok()).unwrap_or(0);
        if (1900..2100).contains(&y) {
            let last = month_len(month, y);
            let dom: u32 = c
                .get(2)
                .map(|m| {
                    m.as_str()
                        .trim_end_matches(|cc| cc == ',' || cc == ' ')
                        .trim()
                        .parse()
                        .unwrap_or(1)
                })
                .unwrap_or(1)
                .clamp(1, last);
            out.from = format!("{y:04}-{month:02}-{dom:02}");
            // A bare month+year covers the month; an exact day pins it.
            if c.get(2).is_some() {
                out.to = format!("{y:04}-{month:02}-{dom:02}");
            } else {
                out.to = format!("{y:04}-{month:02}-{last:02}");
            }
            return out;
        }
    }
    if let Some(c) = Regex::new(r"\bin\s+((?:19|20)\d{2})\b")
        .ok()
        .and_then(|re| re.captures(&q))
    {
        if let Some(y) = c.get(1).and_then(|m| year(m.as_str())) {
            out.from = format!("{y:04}-01-01");
            out.to = format!("{y:04}-12-31");
        }
    }
    out
}

/// Cypher overlap predicates for one RelatesTo edge alias: the edge's
/// known-true window must overlap the question window; unknown bounds
/// ("") stay open-world and pass.
fn temporal_pred_cypher(alias: &str, t: &TimeFilter) -> Vec<String> {
    let mut out = Vec::new();
    if !t.from.is_empty() {
        out.push(format!(
            "({a}.valid_to = '' OR {a}.valid_to >= '{f}')",
            a = alias,
            f = t.from
        ));
    }
    if !t.to.is_empty() {
        out.push(format!(
            "({a}.valid_from = '' OR {a}.valid_from <= '{t}')",
            a = alias,
            t = t.to
        ));
    }
    out
}

/// Same overlap logic over the SQLite staging columns.
fn temporal_pred_sql(alias: &str, t: &TimeFilter) -> Vec<String> {
    let mut out = Vec::new();
    if !t.from.is_empty() {
        out.push(format!(
            "({a}.valid_to = '' OR {a}.valid_to >= '{f}')",
            a = alias,
            f = t.from
        ));
    }
    if !t.to.is_empty() {
        out.push(format!(
            "({a}.valid_from = '' OR {a}.valid_from <= '{t}')",
            a = alias,
            t = t.to
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// Eval: lift of vector grounding over the lexical baseline
// ---------------------------------------------------------------------------

/// Recall@k over `(query, expected_concept_or_metric_id)` pairs, for the
/// SQLite vector path vs the lexical baseline. `lift = vector - lexical`.
#[derive(Debug, Clone, serde::Serialize)]
pub struct EvalReport {
    pub k: usize,
    pub n: usize,
    pub vector_recall: f64,
    pub lexical_recall: f64,
    pub lift: f64,
    pub misses: Vec<String>,
}

pub fn eval_grounding(
    vecdb: &AutoVecDb,
    extractor: &mut dyn Extractor,
    cases: &[(String, String)],
    k: usize,
) -> Result<EvalReport> {
    let k = k.max(1);
    let mut v_hit = 0;
    let mut l_hit = 0;
    let mut misses = Vec::new();
    for (q, expected) in cases {
        let qemb = embed_text(extractor, q)?;
        let v = vecdb.search_vector(&qemb, None, k)?;
        let l = vecdb.search_lexical(q, None, k)?;
        let vh = v.iter().any(|(id, _, _)| id == expected);
        let lh = l.iter().any(|(id, _, _)| id == expected);
        v_hit += vh as usize;
        l_hit += lh as usize;
        if !vh {
            misses.push(q.clone());
        }
    }
    let n = cases.len().max(1) as f64;
    let (vr, lr) = (v_hit as f64 / n, l_hit as f64 / n);
    Ok(EvalReport {
        k,
        n: cases.len(),
        vector_recall: vr,
        lexical_recall: lr,
        lift: vr - lr,
        misses,
    })
}
