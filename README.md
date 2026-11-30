# ladybug-memory-rs

Rust port of [ladybug-memory](https://github.com/Ladybug-Memory/ladybug-memory): agent long-term memory on
LadybugDB, with knowledge-graph extraction running **ONNX-only** — no Python,
no torch at inference.

## Crates

| crate | what |
|---|---|
| `gliner-onnx` | GLiNER2.5 entity extraction on the `nicolasembleton/gliner2.5-base-v1-onnx` single-graph export (ORT + `tokenizers`, parity-tested vs the python ONNX baseline; ships the `SparseRelationScorer` graph for typed relations) |
| `lb-memory` | Memory API: 5-step pipeline over a LadybugDB entity graph (embedded, via the `lbug` crate) |
| `lbm` | CLI with JSON I/O (`remember/search/forget/tour/status/review/sync`) — what pi extensions spawn |

Plus `pi-plugin/`: a thin pi extension (`lb_memory` tool, `/lb-*` commands,
auto-capture) mirroring `@mem0/pi-agent-plugin`'s surface.

See `crates/gliner-onnx` README notes below for why `gliner25-rs` wasn't used.

## The pipeline (`lbm remember`)

```
1. extract   GLiNER2.5 per logical chunk (H-GLUE chunking, ephemeral)
2. compare   mentions vs. the stored Entity schema (canonical + aliases)
3. resolve   merge onto canonical nodes (spelling variants become aliases)
4. decide    duplicate (strengthen) / conflict (needs_review + cues)
             / low-confidence (quarantined) / new (active)
5. write     Memory node + MentionedIn + co-occurrence + provenance
```

Only **distilled facts** are stored. Session transcripts stay in pi's sqlite;
provenance keeps `message_refs` (opaque ids), never message text.

## Build / run (always `--release` — debug artifacts are ~0.5 GB)

```sh
cargo test --release -p lb-memory --features test-support
cargo test --release -p gliner-onnx   # needs the model snapshot + ORT lib below
cargo build --release -p lbm
lbm fetch-model                        # first run only: provisions both (no env setup)
```

No `ORT_DYLIB_PATH` wrapper needed: the ONNX Runtime dylib (`1.31.0`, the
build the compiled `ort` crate links against) is downloaded once from the
PyPI `onnxruntime` wheel into `~/.cache/ladybug-memory/lib/` and opened by
absolute path — no `PATH` / `LD_LIBRARY_PATH` / `DYLD_*` / shell-profile
setup on macOS, Linux, or Windows. Resolution is `$GLINER_ORT_DYLIB` >
`$ORT_DYLIB_PATH` (kept for venv/system copies) > the cache. Overrides:
`LB_MEMORY_ORT_DIR`, `LB_MEMORY_ORT_VERSION`, `LB_MEMORY_ORT_INDEX`,
`LB_MEMORY_ORT_URL` (pin one wheel/archive URL, for mirrors/air-gap).

The GLiNER snapshot resolves to `~/.cache/ladybug-memory/models/gliner2.5-base-v1-nico-onnx`
(override with `LB_MEMORY_SNAPSHOT` / `--snapshot`): the `nicolasembleton`
single-graph export of `fastino/gliner2.5-base-v1` (`onnx/model.onnx` —
encoder + entity pair path + classifier + text/candidate/role states — plus
`onnx/heads.onnx`, the `SparseRelationScorer`). The loader auto-detects the
layout, so either export works, but the DanKau 3-graph split has no relation
head. `extract_relations` (typed edges via `heads.onnx`, zero-shot relation
types) is implemented and smoke-tested; pipeline wiring (typed `RelatesTo`
instead of `coOccurs`) is next.

A fresh machine has no snapshot and no ORT lib: the first `remember`/`demo`
downloads both automatically (model ~780 MB via the `hf` CLI when present,
else `curl` against `https://huggingface.co`; ORT lib ~35 MB from PyPI),
or pre-warm explicitly with `lbm fetch-model`. `lbm status` reports
`model:` / `ort: <path> (ready|missing)`. Opt out of network with
`HF_HUB_OFFLINE=1` (commands needing the model or the lib then fail with
manual-download instructions). Model overrides: `LB_MEMORY_MODEL_REPO`,
`LB_MEMORY_MODEL_REVISION`, `LB_MEMORY_MODEL_FILES` (different export
layout), `HF_ENDPOINT`, `HF_TOKEN`.

The `lbug` crate (crates.io, `0.22.3`) links the **shared** prebuilt
`liblbug.dylib` from a persistent cache (`~/.cache/lbug-shared-0.22.3`,
pinned via `.cargo/config.toml` so `cargo clean` never forces a
re-download). Shared linking is load-bearing: extensions (FTS, sqlite, …)
resolve their symbols from the host's dylib, while a statically linked
binary dead-strips them and `LOAD EXTENSION` fails with missing-symbol
errors. The GLiNER model resolves from the shared HF cache.

## CLI quickstart

```sh
export LB_MEMORY_DB=~/.pi/agent/lb-memory/memory.lbdb   # default location
lbm fetch-model                        # first run only: GLiNER snapshot (~780 MB) + ORT lib (~35 MB)
                                       # (both also auto-provisioned on first remember/demo)
lbm remember "User prefers Python for scripting" --scope project
lbm remember "Tim Cook runs Apple." --via-sqlite --scope project
lbm sync                                   # drain pending intake (no-op when caught up)
lbm search "python" --json
lbm review                                   # conflicts + quarantined + cues
lbm review --accept 3 --supersede 1          # agent adjudicates, old retires
echo "long message…" | lbm remember --auto   # auto-capture: distills sentences
```

Scopes mirror the mem0 plugin: `project` (git root, default), `session`
(requires `--session`/`PI_SESSION_ID`), `global` (cross-project). Project and
global recall deliberately ignore `PI_SESSION_ID` (it is set inside agent
shells and would otherwise filter everything out); the session is still
*recorded* in provenance.

## Ontologies (`lbm onto`)

Search [ohi.dev](https://ohi.dev) and project an ontology into its own
native property graph (`CREATE GRAPH <ontology>`), with the same
class/property/subclass/domain projection as
[ontobug](https://github.com/Volland/ontobug) — but in a native graph per
ontology instead of shared triple tables:

```sh
lbm onto search sensors
lbm onto get w3c/sosa@2017              # -> graph `w3c_sosa` (345 triples, 16 classes, 37 properties)
lbm onto get w3c/sosa@2017 --graph sosa # explicit graph name
lbm onto get w3c/sosa@2017 --format owl-rdfxml
lbm onto list                             # graphs + ontology IRI/version/source
lbm onto get w3c/sosa@2017 --replace     # re-import (drop + refresh)
lbm onto drop sosa
```

`get` inspects the publication, downloads the preferred RDF artifact
(turtle first, SHA-256-verified against the catalog), parses it, and
writes `OntologyClass` / `OntologyProperty` / `Ontology` nodes with
`SUBCLASS_OF` / `EQUIVALENT_CLASS` / `DOMAIN` / `RANGE` edges. The
`OntologyGraph` registry in `main` records which graph holds which
artifact (`onto list` reads it — one query, no graph switching).
Re-importing without `--replace` errors instead of doubling nodes.

LinkML models (`--format linkml-yaml`) store as text instead of
projecting — no graph is created. They compile to Cypher-native
constraint checks over the memory graph (domain/range, required
participation, at-most-one cardinality), with the same checks derivable
from an imported OWL ontology's `DOMAIN` / `RANGE` edges. Validation
runs on LadybugDB directly; there is no RDF export. Stored models show
up under `onto list` as `models:`.

## Auto-ontology (`lbm auto-onto`)

A governed business-concept layer drafted from the context already in
the database — the same job as [NVIDIA's auto-ontology](https://github.com/NVIDIA/auto-ontology):
what each business concept means, where it lives, how it connects, how
to calculate it, and whether to trust it. The ontology itself lives in
LadybugDB (`AutoConcept` / `AutoMetric` nodes with `CONCEPT_RELATES`,
`METRIC_USES`, `CONCEPT_GROUNDS`, `METRIC_EVIDENCE` edges) — and so does
the primary semantic index: each node carries an `embedding FLOAT[768]`
property behind a native HNSW vector index (`INSTALL vector`, cosine),
queried with `QUERY_VECTOR_INDEX` (multi-hop path planning, temporal
predicates, and trust/status pushdown included in the sketches).
SQLite keeps the *symbolic* index, where it stays more compact and
efficient: cue → canonical-label maps ("runs" → `ceo of`),
FTS over names/definitions, plus an `auto_vec` fallback cache
(`<stem>.auto_vec.sqlite` sibling of the `.lbdb`) that keeps grounding
working offline with zero extensions loaded:

```sh
lbm auto-onto draft            # entity types + top entities + RelatesTo inventory
                               # + OWL/LinkML suites + metric cues -> concepts/metrics
lbm auto-onto list --metrics   # human review of the draft
lbm auto-onto ground "Who runs Apple?"   # ranked concepts + Cypher/SQL + steps
lbm auto-onto certify Apple    # expert judgment: draft -> certified (re-draft keeps it)
lbm auto-onto deprecate "Old name"     # retire without deleting history
lbm auto-onto eval --k 3       # recall@k: native-vector vs lexical (the lift metric)
```

Phase 1 of the learned ontology (the heuristic draft above is the
starting point; expert use teaches the fusion):

```sh
lbm auto-onto ground "Who runs Apple?"   # also writes feedback #N (pending)
lbm auto-onto feedback N --accept <hit-id>  # or --reject / --correct <hit-id>
lbm auto-onto learn                         # fit fusion weights on adjudicated rows
lbm auto-onto candidates                    # uncovered query terms (draft proposals) +
                                            # certified-but-never-retrieved (stale) +
                                            # alias count
lbm auto-onto alias "iphone maker" Apple   # expert cue -> concept mapping (+bonus at grounding)
```

`learn` fits `score = w_vec·v + w_lex·l + w_cert·certified +
w_alias·alias − w_dep·deprecated` by batch gradient descent over the
adjudicated log (deterministic, warm-started); `ground` uses the fitted
weights when present and says so in its steps. SQLite holds the audit
rows, the weights, and the alias map — the symbolic side stays compact
while the native HNSW index serves the semantic kNN.

`draft` is idempotent (concepts merge by normalized name, synonyms
grow, conflicts are reported instead of forked) and never demotes a
certified entry. `ground` answers with the retrieval steps and checks
every referenced concept/relation against the catalog before returning
the query sketches, so agents (and reviewers) can audit them.
The sketches are prototype templates — general text-to-Cypher/SQL is
best left to a specialized model, with this grounding as its context
and the catalog check as its validator.
Embeddings come from the GLiNER head when the snapshot is on disk,
else a deterministic hashed fallback — auto-onto commands never trigger
a model download; re-draft after `lbm fetch-model` for model-space vectors.

## SQLite-first ingestion (`--via-sqlite`)

Every `remember` is first a **SQLite row**. The intake database lives next
to the graph (`<stem>.intake.sqlite` sibling of the `.lbdb`, or
`--sqlite-path` to override), and the flow is intake -> GLiNER -> stage ->
sync:

```
remember(text):
  1. append   raw text lands in the SQLite `memory_intake` log (WAL mode)
  2. extract  GLiNER2.5 mentions (same extractor as the direct path)
  3. stage    distilled fact staged into `node_*` / `rel_*` tables
  4. sync     staged rows replicated into the native Ladybug graph
```

The staging schema follows the mapping conventions of the `sqlite`
extension (`~/src/ladybug/extension/sqlite`, `docs/cdc_design.md`):
`node_*` tables carry the single-column PK, `rel_*` tables carry `src_*` /
`dst_*` foreign keys into mapped node tables. Mapped tables mirror the
native `Memory` / `Entity` / `MentionedIn` / `RelatesTo` / `ConflictsWith`
schema exactly (the extension `SET`s every column on upsert, so extra
columns would fail to bind); intake linkage, provenance, outcomes, and the
replication cursor live in unprefixed side tables the extension skips.

Two appliers, same staged rows:

- **embedded** (fallback): `replicate_to_store` applies nodes-before-edges
  through `Store`, idempotently (per-intake cursor + `lb_id` backfill, plus
  content/edge guards that converge partial ticks).
- **extension** (default): `INSTALL sqlite` (official repo, latest 0.22.x,
  cached under `~/.lbdb/extension`, idempotent) + `LOAD sqlite` by name
  (production form; `LOAD EXTENSION '<path>'` is testing-only) + explicit label remapping (`sqlite_register_node/edge` onto
  `Memory`/`Entity`/`MentionedIn`/`RelatesTo`/`ConflictsWith`) + `CALL
  sqlite_sync`. Engine errors fall back to embedded with `via` reporting
  the detour, so a failed INSTALL/LOAD/sync never loses a remember
  (verified live: repo 0.22.0 build loads, nodes replicate, edges hit P1
  below, fallback converges to exactly one memory).

Local build override for extension hacking (`--extension <path>`):

```sh
cmake -B /tmp/lbug-sqlite-ext -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_EXTENSIONS="sqlite" -DBUILD_LBUG=FALSE -DBUILD_SHELL=FALSE -DBUILD_TESTS=FALSE ~/src/ladybug
cmake --build /tmp/lbug-sqlite-ext --config Release -j8
# -> ~/src/ladybug/extension/sqlite/build/libsqlite.lbug_extension (git-ignored)
```

Or drive the repo extension by hand against an intake file:

```sql
INSTALL sqlite;
LOAD sqlite;
CALL sqlite_register_node('/abs/mem.intake.sqlite', 'node_Memory', 'Memory', 'id');
CALL sqlite_register_edge('/abs/mem.intake.sqlite', 'rel_MentionedIn', 'MentionedIn', 'src_id', 'dst_id');
CALL sqlite_sync('/abs/mem.intake.sqlite') RETURN *;
```

Caveats: use **one ingestion mode per DB file** — the extension maps staged
ids via MERGE-by-PK while the direct path uses the native SERIAL sequence,
so mixing modes on one file can collide identities. The embedded applier
always uses the native sequence and is safe to mix.

## Demo (`lbm demo`)

A GPUI window with the memory agent on the left and the live entity graph on
the right (graph view only — no treemap/sunburst):

```sh
lbm demo [--db PATH] [--snapshot PATH]   # defaults to ~/.pi/agent/lb-memory/demo.lbdb
```

Type anything to remember it: each message goes through GLiNER on a worker
thread, distilled facts land in the graph, and the canvas merges the new
snapshot in place (drag nodes, drag empty space to pan, wheel to zoom,
double-click empty space to refit). `/search <q>` recalls and rings the
matching memory nodes; `/reload` re-reads the graph; `/help` lists commands.

## Pi wiring

```
pi --extension ladybug-memory-rs/pi-plugin/index.ts
# needs `lbm` on PATH (or LB_MEMORY_BIN); first run provisions model + ORT lib itself
```

Tool `lb_memory` (`remember`/`search`), commands `/lb-remember`, `/lb-search`,
`/lb-forget`, `/lb-tour`, `/lb-status`, plus `message_end` auto-capture
(entity-less sentences are dropped by `--auto`, so transcripts are never
copied) and `skills/lb-memory/SKILL.md`.

## Roadmap (rest of the python port)

- [x] Entity extraction (graph nodes)
- [x] Classification head (`[L]` tasks: topic/category + argmax decode,
      parity-tested; worthiness judgments do *not* zero-shot — a dedicated
      “worth remembering vs chit-chat” probe scored greetings highest, so
      auto-capture uses a deterministic acknowledgment filter instead)
- [x] LogicalChunker, entity resolution, conflict/low-confidence gating
- [x] LadybugDB storage with provenance, FTS search (porter stemmer)
- [x] Hybrid fact categorization (rule cues, classifier fallback for `General`)
- [x] SQLite-first ingestion (intake log -> GLiNER -> `node_*`/`rel_*` staging -> sync tick)
- [x] `lbug` 0.22.3
- [x] Extension-driven replication without fallback
- [ ] Typed relations (export scorer or LLM fallback)
- [ ] Embeddings + vector index (recall upgrade)
- [ ] Dynamic per-type schema tables + schema discovery
