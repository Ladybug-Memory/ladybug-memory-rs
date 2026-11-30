//! `lbm` — the CLI pi extensions shell out to.
//!
//! Memory-only surface: distilled facts plus the entity graph. (The
//! database shell lives in a separate binary.)
//!
//! Human-readable text by default; `--json` for machine consumption.
//! Exit code is nonzero only on operational failure (not on empty results).
//!
//! ```sh
//! lbm remember "User prefers Python for scripting" --scope project
//! lbm remember "Fact" --via-sqlite    # sqlite-first: intake -> GLiNER -> stage -> sync
//! lbm sync                             # drain any pending sqlite intake (crash recovery)
//! lbm fetch-model                      # first-run setup: download the GLiNER snapshot (~780 MB)
//! lbm demo [--db PATH] [--snapshot PATH]  # GPUI demo: chat left, live graph right
//! lbm search "python" --json
//! lbm onto search sensors
//! lbm onto get w3c/sosa@2017 --graph sosa
//! lbm auto-onto draft                    # governed concepts/metrics from the memory graph
//! lbm auto-onto ground "Who runs Apple?" # trusted context + Cypher/SQL + steps
//! lbm forget "python"            # lists matches; --apply deletes
//! lbm tour --json
//! lbm status
//! lbm review                     # lists needs_review + quarantined
//! echo "text" | lbm remember --auto   # auto-capture path (distills facts)
//! ```

use std::io::IsTerminal;

use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use lb_memory::model::GlinerExtractor;
use lb_memory::pipeline::{Pipeline, PipelineOptions};
use lb_memory::store::Store;
use lb_memory::types::{Provenance, Scope};

const DEFAULT_LABELS_NOTE: &str = "person,organization,location,product,event,technology,concept";

/// Pi-agent long-term memory over LadybugDB: distilled facts plus an entity
/// graph. Human text by default, `--json` for machines.
#[derive(Parser)]
#[command(name = "lbm", version, about, arg_required_else_help = true)]
struct Cli {
    /// Path to the memory database. Defaults to LB_MEMORY_DB,
    /// else ~/.pi/agent/lb-memory/memory.lbdb (demo: demo.lbdb).
    #[arg(long, value_name = "PATH", global = true, env = "LB_MEMORY_DB")]
    db: Option<String>,

    /// Machine consumption: one JSON object per command on stdout.
    /// Pretty-printed on a terminal, compact when piped (see --pretty).
    #[arg(long, global = true)]
    json: bool,

    /// Indent JSON output even when stdout is not a terminal.
    #[arg(long, global = true)]
    pretty: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Store a fact (GLiNER extraction, dedup, conflict gating included).
    /// TEXT may be given as positionals or piped on stdin.
    Remember(RememberArgs),
    /// Drain any pending SQLite intake into the graph (crash recovery).
    Sync(SyncArgs),
    /// First-run setup: download the GLiNER snapshot + ONNX Runtime lib.
    /// Also provisioned automatically on the first `remember`/`demo` that
    /// needs them; this subcommand just pre-warms without running inference.
    FetchModel(FetchModelArgs),
    /// Open the GPUI demo: chat on the left, live entity graph on the right.
    Demo(DemoArgs),
    /// Recall matching facts and entities by topic.
    Search(SearchArgs),
    /// List memories matching a query; --apply deletes them.
    Forget(ForgetArgs),
    /// Browse stored memories by category.
    Tour(TourArgs),
    /// Counts, database path, and pending intake.
    Status(StatusArgs),
    /// List the needs_review + quarantined queue, or adjudicate one entry.
    Review(ReviewArgs),
    /// Search ohi.dev and import ontologies as native property graphs.
    Onto(OntoCli),
    /// Drafted business ontology over the memory graph (Auto-Ontology style):
    /// concepts/metrics in LadybugDB, vectors in SQLite.
    #[command(name = "auto-onto")]
    AutoOnto(AutoOntoCli),
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ScopeArg {
    Project,
    Session,
    Global,
}

#[derive(clap::Args)]
struct RememberArgs {
    /// Fact text (joined with spaces). Empty reads stdin instead.
    #[arg(value_name = "TEXT")]
    text: Vec<String>,

    /// Memory scope (default project).
    #[arg(long, value_enum, default_value = "project")]
    scope: ScopeArg,
    /// Session id (session scope needs --session or PI_SESSION_ID).
    #[arg(long, value_name = "ID")]
    session: Option<String>,
    /// User id (default LB_MEMORY_USER, else USER, else "default").
    #[arg(long, value_name = "USER")]
    user: Option<String>,
    /// Project slug (default: git root basename, else cwd slug).
    #[arg(long, value_name = "SLUG")]
    project: Option<String>,
    /// Path to the GLiNER model snapshot (default LB_MEMORY_SNAPSHOT, else cache).
    #[arg(long, value_name = "PATH")]
    snapshot: Option<String>,
    /// Extraction confidence threshold.
    #[arg(long, default_value_t = 0.7)]
    threshold: f32,
    /// Optional importance override for the stored fact.
    #[arg(long, value_name = "INT")]
    importance: Option<i64>,
    /// Provenance refs, comma-separated (opaque "<role>:<hash>" ids).
    #[arg(long, value_name = "REFS")]
    message_ref: Option<String>,
    /// SQLite-first intake: intake -> GLiNER -> stage -> sync tick.
    #[arg(long)]
    via_sqlite: bool,
    /// Intake file override (default: <stem>.intake.sqlite sibling of the db).
    #[arg(long, value_name = "PATH")]
    sqlite_path: Option<String>,
    /// Local extension build override for the sync tick.
    #[arg(long, value_name = "PATH")]
    extension: Option<String>,
    /// Auto-capture path: distill per-sentence facts, drop entity-less ones.
    #[arg(long)]
    auto: bool,
}

#[derive(clap::Args)]
struct SearchArgs {
    /// Query text (joined with spaces). Empty reads stdin instead.
    #[arg(value_name = "QUERY")]
    query: Vec<String>,

    /// Memory scope (default project).
    #[arg(long, value_enum, default_value = "project")]
    scope: ScopeArg,
    /// Session id (session scope needs --session or PI_SESSION_ID).
    #[arg(long, value_name = "ID")]
    session: Option<String>,
    /// User id (default LB_MEMORY_USER, else USER, else "default").
    #[arg(long, value_name = "USER")]
    user: Option<String>,
    /// Project slug (default: git root basename, else cwd slug).
    #[arg(long, value_name = "SLUG")]
    project: Option<String>,
    /// Max hits to print.
    #[arg(long, default_value_t = 10)]
    limit: usize,
}

#[derive(clap::Args)]
struct ForgetArgs {
    /// Query text (joined with spaces). Empty reads stdin instead.
    #[arg(value_name = "QUERY")]
    query: Vec<String>,

    /// Memory scope (default project).
    #[arg(long, value_enum, default_value = "project")]
    scope: ScopeArg,
    /// Session id (session scope needs --session or PI_SESSION_ID).
    #[arg(long, value_name = "ID")]
    session: Option<String>,
    /// User id (default LB_MEMORY_USER, else USER, else "default").
    #[arg(long, value_name = "USER")]
    user: Option<String>,
    /// Project slug (default: git root basename, else cwd slug).
    #[arg(long, value_name = "SLUG")]
    project: Option<String>,
    /// Max matches to consider.
    #[arg(long, default_value_t = 10)]
    limit: usize,
    /// Actually delete the matches (default: list only).
    #[arg(long)]
    apply: bool,
}

#[derive(clap::Args)]
struct TourArgs {
    /// Memory scope (default project).
    #[arg(long, value_enum, default_value = "project")]
    scope: ScopeArg,
    /// Session id (session scope needs --session or PI_SESSION_ID).
    #[arg(long, value_name = "ID")]
    session: Option<String>,
    /// User id (default LB_MEMORY_USER, else USER, else "default").
    #[arg(long, value_name = "USER")]
    user: Option<String>,
    /// Project slug (default: git root basename, else cwd slug).
    #[arg(long, value_name = "SLUG")]
    project: Option<String>,
    /// Max entries per section to list.
    #[arg(long, default_value_t = 100)]
    limit: usize,
}

#[derive(clap::Args)]
struct ReviewArgs {
    /// Accept a queued entry back to active.
    #[arg(long, value_name = "ID")]
    accept: Option<i64>,
    /// When accepting, retire this older entry it supersedes.
    #[arg(long, value_name = "ID")]
    supersede: Option<i64>,
    /// Discard a queued entry.
    #[arg(long, value_name = "ID")]
    drop: Option<i64>,
    #[arg(long, default_value_t = 20)]
    limit: usize,
}

#[derive(clap::Args)]
struct StatusArgs {
    /// Intake file override (default: <stem>.intake.sqlite sibling of the db).
    #[arg(long, value_name = "PATH")]
    sqlite_path: Option<String>,
}

#[derive(clap::Args)]
struct SyncArgs {
    #[arg(long, value_name = "PATH")]
    sqlite_path: Option<String>,
    #[arg(long, value_name = "PATH")]
    extension: Option<String>,
}

#[derive(clap::Args)]
struct FetchModelArgs {
    /// Path to the GLiNER model snapshot (default LB_MEMORY_SNAPSHOT, else cache).
    #[arg(long, value_name = "PATH")]
    snapshot: Option<String>,
}

#[derive(clap::Args)]
struct DemoArgs {
    /// Path to the GLiNER model snapshot (default LB_MEMORY_SNAPSHOT, else cache).
    #[arg(long, value_name = "PATH")]
    snapshot: Option<String>,
}

#[derive(clap::Args)]
struct OntoCli {
    #[command(subcommand)]
    command: OntoCommands,
}

#[derive(Subcommand)]
enum OntoCommands {
    /// Search ohi.dev for ontologies by keyword.
    Search(OntoSearchArgs),
    /// Download an ontology and project it into a native graph
    /// (`CREATE GRAPH <name>`). REFERENCE is `namespace/name[@version]`
    /// (or a publication URL); the graph defaults to `{namespace}_{name}`.
    Get(OntoGetArgs),
    /// List native graphs in the database.
    List,
    /// Drop a native graph and everything in it.
    Drop(OntoDropArgs),
}

#[derive(clap::Args)]
struct OntoSearchArgs {
    /// Query text (joined with spaces). Empty reads stdin instead.
    #[arg(value_name = "QUERY")]
    query: Vec<String>,

    /// Max hits to print.
    #[arg(long, default_value_t = 10)]
    limit: usize,
    /// Page number (1-based).
    #[arg(long, default_value_t = 1)]
    page: i64,
}

#[derive(Clone, Copy, PartialEq, Eq, ValueEnum)]
enum OntoFormatArg {
    /// OWL in Turtle syntax.
    OwlTurtle,
    /// OWL in RDF/XML syntax.
    OwlRdfxml,
    /// RDFS in Turtle syntax.
    RdfsTurtle,
    /// SHACL shapes in Turtle syntax.
    ShaclTurtle,
    /// LinkML model in YAML syntax (stored, not projected).
    LinkmlYaml,
}

impl OntoFormatArg {
    fn as_ohi(self) -> lb_memory::onto::Format {
        use lb_memory::onto::Format as F;
        match self {
            Self::OwlTurtle => F::OwlTurtle,
            Self::OwlRdfxml => F::OwlRdfxml,
            Self::RdfsTurtle => F::RdfsTurtle,
            Self::ShaclTurtle => F::ShaclTurtle,
            Self::LinkmlYaml => F::LinkmlYaml,
        }
    }
}

#[derive(clap::Args)]
struct OntoGetArgs {
    /// Ontology reference: `namespace/name[@version]`, or a publication URL.
    #[arg(value_name = "REFERENCE")]
    reference: String,

    /// Artifact format to download (default: most faithful RDF artifact).
    #[arg(long, value_enum)]
    format: Option<OntoFormatArg>,
    /// Native graph name (default: `{namespace}_{name}`, sanitized).
    #[arg(long, value_name = "NAME")]
    graph: Option<String>,
    /// Drop the graph first when it already holds an ontology.
    #[arg(long)]
    replace: bool,
}

#[derive(clap::Args)]
struct OntoDropArgs {
    /// Native graph name to drop.
    #[arg(value_name = "GRAPH")]
    graph: String,
}

#[derive(clap::Args)]
struct AutoOntoCli {
    #[command(subcommand)]
    command: AutoOntoCommands,
}

#[derive(Subcommand)]
enum AutoOntoCommands {
    /// Draft AutoConcepts/AutoMetrics from the memory graph, relation
    /// inventory, imported ontologies and LinkML models (idempotent).
    Draft(AutoDraftArgs),
    /// List governed concepts/metrics, optionally filtered by trust.
    List(AutoListArgs),
    /// Ground a business question: ranked concepts + prototype Cypher/SQL sketches + steps.
    /// (General text-to-query is best left to a specialized model fed with this grounding.)
    Ground(AutoGroundArgs),
    /// Promote a concept/metric to certified (expert judgment).
    Certify(AutoNameArgs),
    /// Retire a concept/metric.
    Deprecate(AutoNameArgs),
    /// Recall@k of native-vector grounding vs the lexical baseline.
    Eval(AutoEvalArgs),
    /// Adjudicate one grounding audit row (feeds the learner).
    Feedback(AutoFeedbackArgs),
    /// Fit the fusion weights on adjudicated feedback.
    Learn(AutoLearnArgs),
    /// Mine the question log for draft candidates and stale entries.
    Candidates(AutoCandidatesArgs),
    /// Register an expert cue -> concept alias ("iphone maker" -> Apple).
    Alias(AutoAliasArgs),
}

#[derive(clap::Args)]
struct AutoDraftArgs {
    /// Top-N entities by mentions promoted to instance concepts.
    #[arg(long, default_value_t = 50)]
    top: usize,
    /// Skip the metric-cue heuristic over memory contents.
    #[arg(long)]
    no_metrics: bool,
    /// Path to the GLiNER model snapshot (default LB_MEMORY_SNAPSHOT, else cache).
    #[arg(long, value_name = "PATH")]
    snapshot: Option<String>,
    /// Vec-db override (default: <stem>.auto_vec.sqlite sibling of the db).
    #[arg(long, value_name = "PATH")]
    vec_db: Option<String>,
}

#[derive(clap::Args)]
struct AutoListArgs {
    /// Filter by trust: draft|certified|deprecated (default: all).
    #[arg(long, value_name = "TRUST")]
    trust: Option<String>,
    /// Include metrics as well as concepts.
    #[arg(long)]
    metrics: bool,
}

#[derive(clap::Args)]
struct AutoGroundArgs {
    /// Business question (joined with spaces). Empty reads stdin instead.
    #[arg(value_name = "QUESTION")]
    question: Vec<String>,
    /// Max ontology entries to return.
    #[arg(long, default_value_t = 5)]
    top: usize,
    /// Path to the GLiNER model snapshot (default LB_MEMORY_SNAPSHOT, else cache).
    #[arg(long, value_name = "PATH")]
    snapshot: Option<String>,
    /// Vec-db override (default: <stem>.auto_vec.sqlite sibling of the db).
    #[arg(long, value_name = "PATH")]
    vec_db: Option<String>,
}

#[derive(clap::Args)]
struct AutoNameArgs {
    /// Concept/metric name or id.
    #[arg(value_name = "NAME")]
    name: String,
}

#[derive(clap::Args)]
struct AutoEvalArgs {
    /// Recall depth.
    #[arg(long, default_value_t = 3)]
    k: usize,
    /// Path to the GLiNER model snapshot (default LB_MEMORY_SNAPSHOT, else cache).
    #[arg(long, value_name = "PATH")]
    snapshot: Option<String>,
    /// Vec-db override (default: <stem>.auto_vec.sqlite sibling of the db).
    #[arg(long, value_name = "PATH")]
    vec_db: Option<String>,
}

#[derive(clap::Args)]
struct AutoFeedbackArgs {
    /// Audit row id (from `ground` steps).
    #[arg(value_name = "ID")]
    id: i64,
    /// These hit ids were relevant (also marks accepted; repeatable).
    /// Bare `--accept` endorses the top shown hit.
    #[arg(long, value_name = "HIT", num_args = 0..)]
    accept: Vec<String>,
    /// No shown hit was relevant.
    #[arg(long, conflicts_with_all = ["accept", "correct"])]
    reject: bool,
    /// These hit ids were relevant, and the showing needed fixing.
    #[arg(long, value_name = "HIT", num_args = 0..)]
    correct: Vec<String>,
    /// Vec-db override (default: <stem>.auto_vec.sqlite sibling of the db).
    #[arg(long, value_name = "PATH")]
    vec_db: Option<String>,
}

#[derive(clap::Args)]
struct AutoLearnArgs {
    /// Vec-db override (default: <stem>.auto_vec.sqlite sibling of the db).
    #[arg(long, value_name = "PATH")]
    vec_db: Option<String>,
}

#[derive(clap::Args)]
struct AutoCandidatesArgs {
    /// Max uncovered terms to propose.
    #[arg(long, default_value_t = 20)]
    top: usize,
    /// Vec-db override (default: <stem>.auto_vec.sqlite sibling of the db).
    #[arg(long, value_name = "PATH")]
    vec_db: Option<String>,
}

#[derive(clap::Args)]
struct AutoAliasArgs {
    /// Colloquial cue (word match, case-insensitive).
    #[arg(value_name = "ALIAS")]
    alias: String,
    /// Concept/metric name or id it means.
    #[arg(value_name = "NAME")]
    concept: String,
    /// Vec-db override (default: <stem>.auto_vec.sqlite sibling of the db).
    #[arg(long, value_name = "PATH")]
    vec_db: Option<String>,
}

/// Output flags threaded through every command.
#[derive(Clone, Copy)]
struct Out {
    json: bool,
    pretty: bool,
}

fn home() -> String {
    std::env::var("HOME").unwrap_or_else(|_| "/tmp".into())
}

fn default_db() -> String {
    std::env::var("LB_MEMORY_DB")
        .unwrap_or_else(|_| format!("{}/.pi/agent/lb-memory/memory.lbdb", home()))
}

fn default_snapshot() -> String {
    std::env::var("LB_MEMORY_SNAPSHOT").unwrap_or_else(|_| {
        format!(
            "{}/.cache/ladybug-memory/models/gliner2.5-base-v1-nico-onnx",
            home()
        )
    })
}

fn user_id(arg: Option<&str>) -> String {
    arg.map(str::to_string)
        .or_else(|| std::env::var("LB_MEMORY_USER").ok())
        .or_else(|| std::env::var("USER").ok())
        .unwrap_or_else(|| "default".into())
}

/// Project slug: git root basename when inside a repo, else cwd slug.
/// Mirrors the mem0 plugin (monorepo subdirs share one pool).
fn project_slug() -> String {
    if let Ok(root) = git_root() {
        return slug(&root);
    }
    slug(
        &std::env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "default".into()),
    )
}

fn git_root() -> Result<String> {
    let out = std::process::Command::new("git")
        .args(["rev-parse", "--show-toplevel"])
        .output()?;
    if !out.status.success() {
        return Err(anyhow!("not a git repo"));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn slug(s: &str) -> String {
    let base = s.rsplit('/').next().unwrap_or(s);
    let slug: String = base
        .chars()
        .map(|c| {
            if c.is_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let slug = slug.trim_matches('-').to_string();
    if slug.is_empty() {
        "default".into()
    } else {
        slug
    }
}

fn resolve_scope(
    scope: ScopeArg,
    session: Option<&str>,
    user: Option<&str>,
    project: Option<&str>,
) -> Result<(Scope, ScopeMode)> {
    let mode = match scope {
        ScopeArg::Session => ScopeMode::Session,
        ScopeArg::Global => ScopeMode::Global,
        ScopeArg::Project => ScopeMode::Project,
    };
    let session_id = session
        .map(str::to_string)
        .or_else(|| std::env::var("LB_MEMORY_SESSION").ok())
        .or_else(|| std::env::var("PI_SESSION_ID").ok());
    if mode == ScopeMode::Session && session_id.is_none() {
        return Err(anyhow!(
            "--scope session needs --session <id> or PI_SESSION_ID"
        ));
    }
    Ok((
        Scope {
            user_id: user_id(user),
            project: project.map(str::to_string).unwrap_or_else(project_slug),
            // Session filters recall only in session scope (mem0 semantics:
            // project = user+project). It is still *recorded* in provenance.
            // NB: PI_SESSION_ID is set inside agent shells — never let it
            // leak into project/global recall or everything misses.
            session_id: if mode == ScopeMode::Session {
                session_id
            } else {
                None
            },
        },
        mode,
    ))
}

#[derive(PartialEq, Eq)]
enum ScopeMode {
    Project,
    Session,
    Global,
}

fn read_text(parts: &[String]) -> Result<String> {
    if !parts.is_empty() {
        return Ok(parts.join(" "));
    }
    // Piped stdin (auto-capture path).
    use std::io::Read;
    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf)?;
    Ok(buf.trim().to_string())
}

/// JSON output: indented on a terminal, compact when piped; `--pretty`
/// forces indentation either way.
fn print_json(v: &serde_json::Value, out: Out) {
    if out.pretty || std::io::stdout().is_terminal() {
        println!("{}", serde_json::to_string_pretty(v).unwrap());
    } else {
        println!("{}", serde_json::to_string(v).unwrap());
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let out = Out {
        json: cli.json,
        pretty: cli.pretty,
    };
    // `--db` is global: `lbm --db P <cmd>` and `lbm <cmd> --db P` agree.
    let db = cli.db.clone();
    match cli.command {
        Commands::Remember(a) => cmd_remember(a, db, out),
        Commands::Sync(a) => cmd_sync(a, db, out),
        Commands::FetchModel(a) => cmd_fetch_model(a, out),
        Commands::Demo(a) => cmd_demo(a, db),
        Commands::Search(a) => cmd_search(a, db, out),
        Commands::Forget(a) => cmd_forget(a, db, out),
        Commands::Tour(a) => cmd_tour(a, db, out),
        Commands::Status(a) => cmd_status(a, db, out),
        Commands::Review(a) => cmd_review(a, db, out),
        Commands::Onto(a) => cmd_onto(a, db, out),
        Commands::AutoOnto(a) => cmd_auto_onto(a, db, out),
    }
}

fn open_store(db: Option<String>) -> Result<Store> {
    let path = db.unwrap_or_else(default_db);
    Store::open(&path).with_context(|| format!("opening {path}"))
}

/// GPUI demo: chat with the agent on the left, watch the entity graph
/// update on the right (graph view only — no treemap/sunburst).
fn cmd_demo(args: DemoArgs, db: Option<String>) -> Result<()> {
    // The demo keeps its own default database; an explicit --db overrides it.
    let db_path = db.unwrap_or_else(demo::default_db);
    let snapshot = args.snapshot.unwrap_or_else(default_snapshot);
    demo::run(demo::DemoConfig { db_path, snapshot })
}

fn open_intake(
    store: &Store,
    sqlite_path: Option<String>,
) -> Result<lb_memory::sqlite_sync::IntakeDb> {
    if let Some(p) = sqlite_path {
        lb_memory::sqlite_sync::IntakeDb::open(&p).with_context(|| format!("opening {p}"))
    } else {
        store.intake_db()
    }
}

fn cmd_remember(args: RememberArgs, db: Option<String>, out: Out) -> Result<()> {
    let text = read_text(&args.text)?;
    if text.trim().is_empty() {
        return Err(anyhow!("nothing to remember (empty text)"));
    }
    let (scope, _mode) = resolve_scope(
        args.scope,
        args.session.as_deref(),
        args.user.as_deref(),
        args.project.as_deref(),
    )?;
    let store = open_store(db)?;
    let pipe = Pipeline::new(
        &store,
        PipelineOptions {
            extract_threshold: args.threshold,
            ..Default::default()
        },
    );
    let mut extractor = GlinerExtractor::new(args.snapshot.unwrap_or_else(default_snapshot));
    let mut prov = Provenance {
        // Record the session for provenance even when it isn't a recall
        // filter (project/global modes): explicit flag wins, then env.
        session_id: args
            .session
            .clone()
            .or_else(|| std::env::var("LB_MEMORY_SESSION").ok())
            .or_else(|| std::env::var("PI_SESSION_ID").ok()),
        message_refs: args
            .message_ref
            .as_deref()
            .map(|s| {
                s.split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect()
            })
            .unwrap_or_default(),
        extractor: "gliner2.5".into(),
        model: "nicolasembleton/gliner2.5-base-v1-onnx".into(),
        auto_captured: false,
    };
    // SQLite-first: intake -> GLiNER -> stage -> sync tick. The tick uses
    // the `sqlite` extension via INSTALL + LOAD (`--extension <path>`
    // overrides with a local build), falling back to the embedded applier.
    if args.via_sqlite {
        let intake = open_intake(&store, args.sqlite_path)?;
        let ext = match args.extension.as_deref() {
            Some(p) => Some(lb_memory::sqlite_sync::ExtensionSource::File(p)),
            None => Some(lb_memory::sqlite_sync::ExtensionSource::Repo),
        };
        let (reports, stats) = if args.auto {
            prov.auto_captured = true;
            pipe.remember_auto_via_sqlite(&mut extractor, &intake, &text, &scope, prov, ext)?
        } else {
            pipe.remember_via_sqlite(
                &mut extractor,
                &intake,
                &text,
                &scope,
                args.importance,
                prov,
                ext,
            )?
        };
        if out.json {
            print_json(
                &serde_json::json!({
                    "reports": reports,
                    "sync": { "via": stats.via, "applied_intake": stats.applied_intake,
                              "rows_upserted": stats.rows_upserted, "status": stats.status },
                    "intake": intake.path(),
                }),
                out,
            );
            return Ok(());
        }
        for r in &reports {
            print_report(r);
        }
        println!(
            "sync via {}: applied {} intake, {} rows upserted ({}) [{}]",
            stats.via,
            stats.applied_intake,
            stats.rows_upserted,
            stats.status,
            intake.path()
        );
        return Ok(());
    }
    let reports = if args.auto {
        prov.auto_captured = true;
        pipe.remember_auto(&mut extractor, &text, &scope, prov)?
    } else {
        pipe.remember(&mut extractor, &text, &scope, args.importance, prov)?
    };

    if out.json {
        print_json(&serde_json::json!({ "reports": reports }), out);
        return Ok(());
    }
    for r in &reports {
        print_report(r);
    }
    Ok(())
}

fn print_report(r: &lb_memory::types::RememberReport) {
    let step1: Vec<String> = r
        .extracted
        .iter()
        .map(|m| format!("{}[{:.2}]", m.text, m.confidence))
        .collect();
    println!("extract: {}", step1.join(", "));
    let step3: Vec<String> = r
        .resolved
        .iter()
        .map(|e| format!("{}{}", e.canonical, if e.created { " (new)" } else { "" }))
        .collect();
    println!("resolve: {}", step3.join(", "));
    match &r.decision {
        lb_memory::types::FactDecision::New { .. } => println!("decision: new"),
        lb_memory::types::FactDecision::Duplicate { of, similarity } => {
            println!("decision: duplicate of #{of} (sim {similarity:.2}) — strengthened")
        }
        lb_memory::types::FactDecision::Conflict { with, cues } => {
            println!(
                "decision: conflict with {with:?} [{}] — needs review",
                cues.join("; ")
            )
        }
        lb_memory::types::FactDecision::LowConfidence { reason } => {
            println!("decision: low confidence ({reason}) — quarantined")
        }
    }
    match &r.written {
        Some(w) => println!(
            "stored #{} [{}|{}]: {}",
            w.id,
            w.category.as_str(),
            w.status.as_str(),
            w.content
        ),
        None => println!("stored: nothing"),
    }
}

/// First-run setup / pre-warm: download the GLiNER snapshot (~780 MB) and
/// the ONNX Runtime dylib (~35 MB) without running inference. Inference
/// commands (`remember`, `demo`) provision both automatically on first
/// use; this is the explicit, scriptable form. Afterwards no
/// `ORT_DYLIB_PATH` is needed — the dylib is opened from its cache path.
fn cmd_fetch_model(args: FetchModelArgs, out: Out) -> Result<()> {
    let snapshot = args.snapshot.unwrap_or_else(default_snapshot);
    let extractor = GlinerExtractor::new(snapshot.clone());
    extractor.ensure_model()?;
    let ort = extractor.ensure_runtime()?;
    if out.json {
        print_json(&serde_json::json!({ "snapshot": snapshot, "ort": ort, "ready": true }), out);
        return Ok(());
    }
    println!("model ready at {snapshot}");
    println!("ort lib ready at {}", ort.display());
    Ok(())
}

/// Drain any pending SQLite intake into the graph (crash recovery,
/// daemon-less tick). Uses the `sqlite` extension via INSTALL + LOAD
/// (`--extension <path>` overrides with a local build), falling back to the
/// embedded applier on any engine error.
fn cmd_sync(args: SyncArgs, db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    let intake = open_intake(&store, args.sqlite_path)?;
    let pipe = Pipeline::new(&store, PipelineOptions::default());
    let ext = match args.extension.as_deref() {
        Some(p) => Some(lb_memory::sqlite_sync::ExtensionSource::File(p)),
        None => Some(lb_memory::sqlite_sync::ExtensionSource::Repo),
    };
    let stats = pipe.sync_intake(&intake, ext)?;
    if out.json {
        print_json(
            &serde_json::json!({
                "intake": intake.path(),
                "via": stats.via, "applied_intake": stats.applied_intake,
                "rows_upserted": stats.rows_upserted, "status": stats.status,
            }),
            out,
        );
        return Ok(());
    }
    println!("intake: {}", intake.path());
    println!(
        "sync via {}: applied {} intake, {} rows upserted ({})",
        stats.via, stats.applied_intake, stats.rows_upserted, stats.status
    );
    Ok(())
}

fn cmd_search(args: SearchArgs, db: Option<String>, out: Out) -> Result<()> {
    let query = read_text(&args.query)?;
    let (scope, mode) = resolve_scope(
        args.scope,
        args.session.as_deref(),
        args.user.as_deref(),
        args.project.as_deref(),
    )?;
    let store = open_store(db)?;
    let limit = args.limit.max(1);
    // Global scope searches across projects.
    let hits = if mode == ScopeMode::Global {
        global_recall(&store, &query, &scope.user_id, limit)?
    } else {
        Pipeline::new(&store, PipelineOptions::default()).recall(&query, &scope, limit)?
    };
    if out.json {
        print_json(&serde_json::json!({ "hits": hits }), out);
        return Ok(());
    }
    if hits.is_empty() {
        println!("(no matches)");
        return Ok(());
    }
    for h in &hits {
        println!(
            "#{} [{:.2}] [{}] {}",
            h.entry.id,
            h.score,
            h.entry.category.as_str(),
            h.entry.content
        );
        if !h.entities.is_empty() {
            println!("    entities: {}", h.entities.join(", "));
        }
        if !h.relations.is_empty() {
            println!("    relations: {}", h.relations.join("; "));
        }
    }
    Ok(())
}

/// Global recall: user-scoped, cross-project.
fn global_recall(
    store: &Store,
    query: &str,
    user: &str,
    limit: usize,
) -> Result<Vec<lb_memory::types::SearchHit>> {
    use lb_memory::types::SearchHit;
    use std::collections::HashSet;
    let mut hits: Vec<SearchHit> = Vec::new();
    let mut seen: HashSet<i64> = HashSet::new();
    let pipe = Pipeline::new(store, PipelineOptions::default());
    for (canonical, _, _) in store.entities_matching(query, 5)? {
        // entities_matching is global already (no scope columns on Entity).
        for (entry, conf) in store.memories_for_entity_global(&canonical, user, 3)? {
            if seen.insert(entry.id) {
                let entities = vec![canonical.clone()];
                let (boost, relations) = pipe.relations_for(&entities, query).unwrap_or_default();
                hits.push(SearchHit {
                    entry,
                    score: conf as f32 + 0.1 + boost,
                    entities,
                    relations,
                });
            }
        }
    }
    for (entry, score) in store.search_content_global(query, user, limit)? {
        if seen.insert(entry.id) {
            let entities = store.entities_for_memory(entry.id).unwrap_or_default();
            let (boost, relations) = pipe.relations_for(&entities, query).unwrap_or_default();
            hits.push(SearchHit {
                entry,
                score: score as f32 + boost,
                entities,
                relations,
            });
        }
    }
    hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap());
    hits.truncate(limit.max(1));
    Ok(hits)
}

fn cmd_forget(args: ForgetArgs, db: Option<String>, out: Out) -> Result<()> {
    let query = read_text(&args.query)?;
    let (scope, mode) = resolve_scope(
        args.scope,
        args.session.as_deref(),
        args.user.as_deref(),
        args.project.as_deref(),
    )?;
    let store = open_store(db)?;
    let limit = args.limit.max(1);
    let hits = if mode == ScopeMode::Global {
        global_recall(&store, &query, &scope.user_id, limit)?
    } else {
        Pipeline::new(&store, PipelineOptions::default()).recall(&query, &scope, limit)?
    };
    if args.apply {
        let mut deleted = 0;
        for h in &hits {
            store.delete_memory(h.entry.id)?;
            deleted += 1;
        }
        if out.json {
            print_json(&serde_json::json!({ "deleted": deleted }), out);
        } else {
            println!("deleted {deleted} memories");
        }
        return Ok(());
    }
    if out.json {
        print_json(
            &serde_json::json!({ "matches": hits, "hint": "re-run with --apply to delete" }),
            out,
        );
        return Ok(());
    }
    if hits.is_empty() {
        println!("(no matches)");
        return Ok(());
    }
    for h in &hits {
        println!(
            "#{} [{}] {}",
            h.entry.id,
            h.entry.category.as_str(),
            h.entry.content
        );
    }
    println!("re-run with --apply to delete these");
    Ok(())
}

fn cmd_tour(args: TourArgs, db: Option<String>, out: Out) -> Result<()> {
    let (scope, mode) = resolve_scope(
        args.scope,
        args.session.as_deref(),
        args.user.as_deref(),
        args.project.as_deref(),
    )?;
    let store = open_store(db)?;
    let limit = args.limit.max(1);
    let session = scope.session_id.as_deref();
    // Memories stay scope-filtered exactly as before; entities and every
    // relationship kind are drawn from the same scope so a project tour
    // never leaks another project's graph.
    let (entries, entities, mentions, relations, conflicts, supersedes) = match mode {
        ScopeMode::Global => (
            store.list_global(&scope.user_id, limit)?,
            store.tour_entities_global(&scope.user_id, limit)?,
            store.tour_mentions_global(&scope.user_id, limit)?,
            store.tour_relations_global(&scope.user_id, limit)?,
            store.tour_conflicts_global(&scope.user_id, limit)?,
            store.tour_supersedes_global(&scope.user_id, limit)?,
        ),
        _ => (
            Pipeline::new(&store, PipelineOptions::default()).tour(&scope, limit)?,
            store.tour_entities(&scope.user_id, &scope.project, session, limit)?,
            store.tour_mentions(&scope.user_id, &scope.project, session, limit)?,
            store.tour_relations(&scope.user_id, &scope.project, session, limit)?,
            store.tour_conflicts(&scope.user_id, &scope.project, session, limit)?,
            store.tour_supersedes(&scope.user_id, &scope.project, session, limit)?,
        ),
    };
    if out.json {
        print_json(
            &serde_json::json!({
                "entries": entries,
                "entities": entities,
                "mentions": mentions,
                "relationships": relations,
                "conflicts": conflicts,
                "supersedes": supersedes,
            }),
            out,
        );
        return Ok(());
    }
    let mut current = String::new();
    for e in &entries {
        if e.category.as_str() != current {
            current = e.category.as_str().to_string();
            println!("## {current}");
        }
        println!("#{} [{}] {}", e.id, e.status.as_str(), e.content);
    }
    if entries.is_empty() {
        println!("(no memories)");
    }
    println!("\n## entities ({})", entities.len());
    if entities.is_empty() {
        println!("(none)");
    }
    for ent in &entities {
        let aliases = ent
            .aliases
            .iter()
            .filter(|a| *a != &ent.canonical)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ");
        if aliases.is_empty() {
            println!(
                "- {} [{}] (#{}; {} mentions)",
                ent.canonical, ent.entity_type, ent.id, ent.mentions
            );
        } else {
            println!(
                "- {} [{}] (#{}; aliases: {}; {} mentions)",
                ent.canonical, ent.entity_type, ent.id, aliases, ent.mentions
            );
        }
    }
    println!("\n## relationships ({})", relations.len());
    if relations.is_empty() {
        println!("(none)");
    }
    for r in &relations {
        println!(
            "- {} -[{}]-> {} (memory #{}, {:.2})",
            r.src, r.relation_type, r.dst, r.memory_id, r.confidence
        );
    }
    println!("\n## mentions ({})", mentions.len());
    if mentions.is_empty() {
        println!("(none)");
    }
    for m in &mentions {
        println!(
            "- {} mentioned in #{} as \"{}\" [{:.2}]",
            m.entity, m.memory_id, m.mention_text, m.confidence
        );
    }
    if !conflicts.is_empty() {
        println!("\n## conflicts ({})", conflicts.len());
        for c in &conflicts {
            let cues = if c.cues.is_empty() {
                String::new()
            } else {
                format!(" [{}]", c.cues.join("; "))
            };
            println!("- #{} conflicts #{} {}", c.src, c.dst, cues);
        }
    }
    if !supersedes.is_empty() {
        println!("\n## supersedes ({})", supersedes.len());
        for s in &supersedes {
            if s.reason.is_empty() {
                println!("- #{} supersedes #{}", s.src, s.dst);
            } else {
                println!("- #{} supersedes #{} ({})", s.src, s.dst, s.reason);
            }
        }
    }
    Ok(())
}

fn cmd_status(args: StatusArgs, db: Option<String>, out: Out) -> Result<()> {
    let path = db.clone().unwrap_or_else(default_db);
    let store = open_store(db)?;
    let (mem, ent, men, rev) = store.counts()?;
    // SQLite intake (first-class write path): report pending work when the
    // intake file exists; missing file just means the direct path is in use.
    let (intake_path, pending) = match open_intake(&store, args.sqlite_path) {
        Ok(db) => (db.path().to_string(), db.pending_count().unwrap_or(0)),
        Err(_) => ("-".to_string(), 0),
    };
    // Model snapshot + ORT lib: a fresh machine has neither until the
    // first `remember`/`demo` (auto-provision) or an explicit `fetch-model`.
    let model_path = std::env::var("LB_MEMORY_SNAPSHOT").unwrap_or_else(|_| default_snapshot());
    let model_ready = lb_memory::fetch::is_loadable(std::path::Path::new(&model_path));
    let (ort_path, ort_ready) = lb_memory::runtime::status();
    if out.json {
        print_json(
            &serde_json::json!({
                "db": path, "memories": mem, "entities": ent,
                "mentions": men, "needs_review": rev,
                "labels": DEFAULT_LABELS_NOTE,
                "intake": intake_path, "intake_pending": pending,
                "model": model_path, "model_ready": model_ready,
                "ort": ort_path, "ort_ready": ort_ready,
            }),
            out,
        );
        return Ok(());
    }
    println!("db: {path}");
    println!("memories: {mem}, entities: {ent}, mentions: {men}, needs_review: {rev}");
    println!("intake: {intake_path} (pending: {pending})");
    println!(
        "model: {model_path} ({})",
        if model_ready { "ready" } else { "missing — run `lbm fetch-model`" }
    );
    println!(
        "ort: {ort_path} ({})",
        if ort_ready { "ready" } else { "missing — run `lbm fetch-model`" }
    );
    Ok(())
}

fn cmd_review(args: ReviewArgs, db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    if let Some(id) = args.accept {
        let pipe = Pipeline::new(&store, PipelineOptions::default());
        match pipe.review(id, true, args.supersede) {
            Ok(entry) => {
                if out.json {
                    print_json(&serde_json::json!({ "accepted": entry }), out);
                } else {
                    println!("accepted #{}: {}", entry.id, entry.content);
                }
                return Ok(());
            }
            Err(e) => return Err(e),
        }
    }
    if let Some(id) = args.drop {
        store.delete_memory(id)?;
        if out.json {
            print_json(&serde_json::json!({ "dropped": id }), out);
        } else {
            println!("dropped #{id}");
        }
        return Ok(());
    }
    let limit = args.limit.max(1);
    let queue = store.needs_review(limit)?;
    if out.json {
        let items: Vec<serde_json::Value> = queue
            .iter()
            .map(|e| {
                let conflicts = store.conflicts_of(e.id).unwrap_or_default();
                serde_json::json!({ "entry": e, "conflicts": conflicts })
            })
            .collect();
        print_json(&serde_json::json!({ "queue": items }), out);
        return Ok(());
    }
    if queue.is_empty() {
        println!("review queue empty");
        return Ok(());
    }
    for e in &queue {
        println!(
            "#{} [{}|{}] {}",
            e.id,
            e.category.as_str(),
            e.status.as_str(),
            e.content
        );
        for (other, cues) in store.conflicts_of(e.id).unwrap_or_default() {
            println!("    conflicts #{other}: {}", cues.join("; "));
        }
    }
    Ok(())
}
fn cmd_onto(args: OntoCli, db: Option<String>, out: Out) -> Result<()> {
    match args.command {
        OntoCommands::Search(a) => cmd_onto_search(a, out),
        OntoCommands::Get(a) => cmd_onto_get(a, db, out),
        OntoCommands::List => cmd_onto_list(db, out),
        OntoCommands::Drop(a) => cmd_onto_drop(a, db, out),
    }
}

fn cmd_onto_search(args: OntoSearchArgs, out: Out) -> Result<()> {
    let query = read_text(&args.query)?;
    if query.trim().is_empty() {
        return Err(anyhow!("nothing to search for (empty query)"));
    }
    let limit = args.limit.clamp(1, 250) as i64;
    let result = lb_memory::onto::search(&query, args.page, limit)?;
    if out.json {
        print_json(&serde_json::to_value(&result)?, out);
        return Ok(());
    }
    println!(
        "{} hits (page {}, {} per page)",
        result.total, result.page, result.per_page
    );
    for h in &result.hits {
        println!("{}/{}@{}  {}", h.namespace, h.name, h.version, h.title);
        if !h.description.is_empty() {
            println!("    {}", truncate(&h.description, 160));
        }
        println!(
            "    formats: {}",
            h.formats
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
    }
    Ok(())
}

fn truncate(s: &str, max: usize) -> String {
    // Char-boundary-safe truncation with an ellipsis marker.
    let mut out: String = s.chars().take(max).collect();
    if s.chars().count() > max {
        out.push('\u{2026}');
    }
    out
}

fn cmd_onto_get(args: OntoGetArgs, db: Option<String>, out: Out) -> Result<()> {
    use lb_memory::onto;
    // Resolve the graph first: `--graph` wins, else `{namespace}_{name}`.
    let graph = match args.graph {
        Some(g) => {
            // Validate the charset up front (`CREATE GRAPH` would fail anyway).
            onto::sanitize_graph_name(&g);
            if g != onto::sanitize_graph_name(&g) {
                return Err(anyhow!(
                    "invalid --graph '{g}' (want [A-Za-z_][A-Za-z0-9_]*, e.g. {})",
                    onto::graph_name_for_reference(&args.reference)
                ));
            }
            g
        }
        None => onto::graph_name_for_reference(&args.reference),
    };
    let store = open_store(db)?;
    if args.replace {
        lb_memory::onto::drop_ontology_graph(&store, &graph)?;
    }
    // Inspect (metadata) -> pick artifact -> download (SHA-256 checked).
    let pub_ = onto::inspect(&args.reference)?;
    let artifact = onto::select_artifact(&pub_, args.format.map(|f| f.as_ohi()))?.clone();
    let bytes = onto::download(&artifact)?;
    // LinkML models store as text (no graph is created); everything RDF
    // projects into the graph.
    if artifact.format == lb_memory::onto::Format::LinkmlYaml {
        let text =
            String::from_utf8(bytes).map_err(|e| anyhow!("linkml artifact is not UTF-8: {e}"))?;
        let checks = lb_memory::constraints::suite_from_linkml(&graph, &text)?.len();
        onto::store_model(
            &store,
            &graph,
            &artifact.format.to_string(),
            &text,
            &artifact.url,
            &artifact.sha256,
        )?;
        if out.json {
            print_json(
                &serde_json::json!({
                    "model": graph,
                    "media_type": artifact.format.to_string(),
                    "source": artifact.url,
                    "sha256": artifact.sha256,
                    "checks": checks,
                }),
                out,
            );
            return Ok(());
        }
        println!("model: {graph} (linkml-yaml, {checks} checks)");
        println!("source: {}", artifact.url);
        return Ok(());
    }
    let triples = onto::parse_triples(&bytes, artifact.format, Some(artifact.url.as_str()))?;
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
    )?;
    if out.json {
        print_json(
            &serde_json::json!({
                "graph": imported.graph,
                "ontology": imported.ontology_iri,
                "version": imported.version,
                "source": artifact.url,
                "sha256": artifact.sha256,
                "triples": triples.len(),
                "classes": imported.classes,
                "properties": imported.properties,
                "edges": imported.edges,
            }),
            out,
        );
        return Ok(());
    }
    println!("graph: {} (CREATE GRAPH)", imported.graph);
    if let Some(iri) = &imported.ontology_iri {
        println!("ontology: {iri}");
    }
    println!("version: {}", imported.version.as_deref().unwrap_or("-"));
    println!("source: {}", artifact.url);
    println!(
        "triples: {} -> classes: {}, properties: {}, edges: {}",
        triples.len(),
        imported.classes,
        imported.properties,
        imported.edges
    );
    Ok(())
}

fn cmd_onto_list(db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    let graphs = lb_memory::onto::list_ontologies(&store)?;
    let models = lb_memory::onto::list_models(&store)?;
    if out.json {
        print_json(&serde_json::json!({ "graphs": graphs, "models": models }), out);
        return Ok(());
    }
    if graphs.is_empty() && models.is_empty() {
        println!("(no graphs)");
        return Ok(());
    }
    for g in &graphs {
        match (&g.ontology_iri, &g.version) {
            (Some(iri), Some(v)) => println!("{}  {iri} @ {v}", g.graph),
            (Some(iri), None) => println!("{}  {iri}", g.graph),
            (None, _) => println!("{}", g.graph),
        }
        println!("    source: {}", g.source_url);
    }
    if !models.is_empty() {
        println!("models:");
        for m in &models {
            println!("{}  {} ({})", m.graph, m.media_type, m.source_url);
        }
    }
    Ok(())
}

fn cmd_onto_drop(args: OntoDropArgs, db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    lb_memory::onto::drop_ontology_graph(&store, &args.graph)?;
    if out.json {
        print_json(&serde_json::json!({ "dropped": args.graph }), out);
    } else {
        println!("dropped graph {}", args.graph);
    }
    Ok(())
}
fn auto_extractor(snapshot: Option<String>) -> Result<Box<dyn lb_memory::model::Extractor>> {
    let path = snapshot.unwrap_or_else(default_snapshot);
    if lb_memory::fetch::is_loadable(std::path::Path::new(&path)) {
        Ok(Box::new(GlinerExtractor::new(path)))
    } else {
        Ok(Box::new(lb_memory::auto_onto::HashExtractor))
    }
}

fn open_auto_vec(store: &Store, override_path: Option<String>) -> Result<lb_memory::auto_onto::AutoVecDb> {    if let Some(p) = override_path {
        lb_memory::auto_onto::AutoVecDb::open(&p)
            .with_context(|| format!("opening {p}"))
    } else {
        lb_memory::auto_onto::AutoVecDb::open_for_store(store)
    }
}

fn cmd_auto_onto(args: AutoOntoCli, db: Option<String>, out: Out) -> Result<()> {
    match args.command {
        AutoOntoCommands::Draft(a) => cmd_auto_draft(a, db, out),
        AutoOntoCommands::List(a) => cmd_auto_list(a, db, out),
        AutoOntoCommands::Ground(a) => cmd_auto_ground(a, db, out),
        AutoOntoCommands::Certify(a) => cmd_auto_certify(a, db, out, false),
        AutoOntoCommands::Deprecate(a) => cmd_auto_certify(a, db, out, true),
        AutoOntoCommands::Eval(a) => cmd_auto_eval(a, db, out),
        AutoOntoCommands::Feedback(a) => cmd_auto_feedback(a, db, out),
        AutoOntoCommands::Learn(a) => cmd_auto_learn(a, db, out),
        AutoOntoCommands::Candidates(a) => cmd_auto_candidates(a, db, out),
        AutoOntoCommands::Alias(a) => cmd_auto_alias(a, db, out),
    }
}

fn cmd_auto_draft(args: AutoDraftArgs, db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    let vecdb = open_auto_vec(&store, args.vec_db)?;
    let mut extractor = auto_extractor(args.snapshot)?;
    let report = lb_memory::auto_onto::draft_ontology(
        &store,
        &vecdb,
        extractor.as_mut(),
        &lb_memory::auto_onto::DraftOptions {
            top_entities: args.top,
            include_metrics: !args.no_metrics,
        },
    )?;
    if out.json {
        print_json(
            &serde_json::json!({
                "concepts": report.concepts, "metrics": report.metrics,
                "relationships": report.relationships, "groundings": report.groundings,
                "evidence": report.evidence, "conflicts": report.conflicts,
                "vec_db": vecdb.path,
            }),
            out,
        );
        return Ok(());
    }
    println!(
        "drafted {} concepts, {} metrics, {} relationships ({} grounded, {} evidence)",
        report.concepts, report.metrics, report.relationships, report.groundings, report.evidence
    );
    println!("vectors: {}", vecdb.path);
    for c in &report.conflicts {
        println!("conflict: {c}");
    }
    Ok(())
}

fn cmd_auto_list(args: AutoListArgs, db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    lb_memory::auto_onto::ensure_auto_schema(&store)?;
    let trust = args.trust.as_deref();
    let concepts = lb_memory::auto_onto::list_concepts(&store, trust)?;
    let metrics = if args.metrics {
        lb_memory::auto_onto::list_metrics(&store, trust)?
    } else {
        vec![]
    };
    if out.json {
        print_json(&serde_json::json!({ "concepts": concepts, "metrics": metrics }), out);
        return Ok(());
    }
    if concepts.is_empty() && metrics.is_empty() {
        println!("(empty — run `lbm auto-onto draft` first)");
        return Ok(());
    }
    for c in &concepts {
        println!("{} [{}|{}] — {}", c.name, c.domain, c.trust, c.definition);
    }
    for m in &metrics {
        println!("metric {} [{}] — {} ({})", m.name, m.trust, m.definition, m.formula);
    }
    Ok(())
}

fn cmd_auto_ground(args: AutoGroundArgs, db: Option<String>, out: Out) -> Result<()> {
    let question = read_text(&args.question)?;
    if question.trim().is_empty() {
        return Err(anyhow!("nothing to ground (empty question)"));
    }
    let store = open_store(db)?;
    lb_memory::auto_onto::ensure_auto_schema(&store)?;
    let vecdb = open_auto_vec(&store, args.vec_db)?;
    let mut extractor = auto_extractor(args.snapshot)?;
    let g = lb_memory::auto_onto::ground_question(&store, &vecdb, extractor.as_mut(), &question, args.top)?;
    if out.json {
        print_json(&serde_json::to_value(&g)?, out);
        return Ok(());
    }
    if g.hits.is_empty() {
        println!("(no ontology entries — run `lbm auto-onto draft` first)");
        return Ok(());
    }
    for h in &g.hits {
        println!("{} '{}' [{:.2}|{}]: {}", h.kind, h.name, h.score, h.trust, h.definition);
    }
    println!("\n-- cypher\n{}", g.cypher);
    println!("\n-- sql\n{}", g.sql);
    println!("\nsteps:");
    for s in &g.steps {
        println!("  - {s}");
    }
    for w in &g.warnings {
        println!("warning: {w}");
    }
    Ok(())
}

fn cmd_auto_certify(args: AutoNameArgs, db: Option<String>, out: Out, retire: bool) -> Result<()> {
    let store = open_store(db)?;
    lb_memory::auto_onto::ensure_auto_schema(&store)?;
    let ok = if retire {
        lb_memory::auto_onto::deprecate(&store, &args.name)?
    } else {
        lb_memory::auto_onto::certify(&store, &args.name)?
    };
    if !ok {
        return Err(anyhow!("no concept/metric named '{}'", args.name));
    }
    if out.json {
        print_json(
            &serde_json::json!({ "name": args.name, "trust": if retire { "deprecated" } else { "certified" } }),
            out,
        );
    } else {
        println!("{} -> {}", args.name, if retire { "deprecated" } else { "certified" });
    }
    Ok(())
}

fn cmd_auto_eval(args: AutoEvalArgs, db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    lb_memory::auto_onto::ensure_auto_schema(&store)?;
    let vecdb = open_auto_vec(&store, args.vec_db)?;
    // Self-consistency golden set: each governed entry should retrieve
    // itself by name. Measures the SQLite-vector lift over lexical.
    let mut cases: Vec<(String, String)> = Vec::new();
    for c in lb_memory::auto_onto::list_concepts(&store, None)? {
        cases.push((c.name.clone(), c.id.clone()));
    }
    for m in lb_memory::auto_onto::list_metrics(&store, None)? {
        cases.push((m.name.clone(), m.id.clone()));
    }
    if cases.is_empty() {
        return Err(anyhow!("empty ontology — run `lbm auto-onto draft` first"));
    }
    let mut extractor = auto_extractor(args.snapshot)?;
    let report =
        lb_memory::auto_onto::eval_grounding(&vecdb, extractor.as_mut(), &cases, args.k)?;
    if out.json {
        print_json(&serde_json::to_value(&report)?, out);
        return Ok(());
    }
    println!(
        "recall@{} over {} entries: vector {:.2} vs lexical {:.2} (lift {:+.2})",
        report.k, report.n, report.vector_recall, report.lexical_recall, report.lift
    );
    for m in report.misses.iter().take(10) {
        println!("miss: {m}");
    }
    Ok(())
}

fn cmd_auto_feedback(args: AutoFeedbackArgs, db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    lb_memory::auto_onto::ensure_auto_schema(&store)?;
    let vecdb = open_auto_vec(&store, args.vec_db)?;
    let (outcome, mut accepted): (&str, Vec<String>) = if args.reject {
        ("rejected", vec![])
    } else if !args.correct.is_empty() {
        ("corrected", args.correct.clone())
    } else {
        ("accepted", args.accept.clone())
    };
    // Bare `--accept` endorses the top shown hit.
    if (outcome == "accepted" || outcome == "corrected") && accepted.is_empty() {
        let top = lb_memory::auto_onto::list_feedback(&vecdb, 10_000)?
            .into_iter()
            .find(|e| e.id == args.id)
            .and_then(|e| e.hits.into_iter().next().map(|h| h.id));
        if let Some(id) = top {
            accepted = vec![id];
        } else {
            return Err(anyhow!("no such feedback row #{}", args.id));
        }
    }
    if !lb_memory::auto_onto::adjudicate_feedback(&vecdb, args.id, outcome, &accepted)? {
        return Err(anyhow!("no such feedback row #{}", args.id));
    }
    if out.json {
        print_json(
            &serde_json::json!({ "id": args.id, "outcome": outcome, "accepted": accepted }),
            out,
        );
    } else {
        println!("feedback #{} -> {outcome} ({})", args.id, accepted.join(", "));
    }
    Ok(())
}

fn cmd_auto_learn(args: AutoLearnArgs, db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    lb_memory::auto_onto::ensure_auto_schema(&store)?;
    let vecdb = open_auto_vec(&store, args.vec_db)?;
    let report = lb_memory::auto_onto::learn_weights(&vecdb)?;
    if out.json {
        print_json(&serde_json::to_value(&report)?, out);
        return Ok(());
    }
    let w = &report.weights;
    println!(
        "fitted on {} rows ({} shown hits): train accuracy {:.2}",
        report.n_feedback, report.n_examples, report.train_accuracy
    );
    println!(
        "w_vec={:.3} w_lex={:.3} w_cert={:.3} w_dep={:.3} w_alias={:.3}",
        w.w_vec, w.w_lex, w.w_cert, w.w_dep, w.w_alias
    );
    Ok(())
}

fn cmd_auto_candidates(args: AutoCandidatesArgs, db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    lb_memory::auto_onto::ensure_auto_schema(&store)?;
    let vecdb = open_auto_vec(&store, args.vec_db)?;
    let report = lb_memory::auto_onto::mine_candidates(&store, &vecdb, args.top)?;
    if out.json {
        print_json(&serde_json::to_value(&report)?, out);
        return Ok(());
    }
    println!("mined {} questions", report.n_questions);
    if report.uncovered.is_empty() {
        println!("uncovered terms: (none — the log is covered)");
    } else {
        println!("uncovered terms (draft proposals):");
        for (tok, n) in &report.uncovered {
            println!("  - {tok} (×{n})");
        }
    }
    if report.stale_certified.is_empty() {
        println!("stale certified: (none)");
    } else {
        println!("stale certified (never retrieved — demote or ground better):");
        for name in &report.stale_certified {
            println!("  - {name}");
        }
    }
    println!("learned aliases: {}", report.learned_aliases);
    Ok(())
}

fn cmd_auto_alias(args: AutoAliasArgs, db: Option<String>, out: Out) -> Result<()> {
    let store = open_store(db)?;
    lb_memory::auto_onto::ensure_auto_schema(&store)?;
    let vecdb = open_auto_vec(&store, args.vec_db)?;
    let id = lb_memory::auto_onto::register_alias(&store, &vecdb, &args.alias, &args.concept)?;
    if out.json {
        print_json(&serde_json::json!({ "alias": args.alias, "concept_id": id }), out);
    } else {
        println!("'{}' -> {id} (bonus on word match at grounding)", args.alias);
    }
    Ok(())
}
