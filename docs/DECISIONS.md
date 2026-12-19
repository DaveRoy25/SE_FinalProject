# Architectural decisions and review notes

Status: the principles below were endorsed in the implementation review; detailed choices marked **Proposed** or **Deferred** are not finalized. Record future decisions here with date, rationale, alternatives and consequences. Do not treat examples as normative schemas.

## Agreed principles

| ID | Decision | Rationale / consequence |
|---|---|---|
| ADR-001 | Preserve the project book's core architecture, including both named AI agents, pre-execution validation and approval, execution planning and runtime evidence pipeline. | Avoid scope drift into a mere test generator. |
| ADR-002 | Approved requirements are authoritative for expected behavior; source code and system context help exercise/observe it. | A software bug must not become the expected result. Report contradictions and ambiguities; do not silently rewrite requirements. |
| ADR-003 | Use formal, validated, versioned JSON/Pydantic contracts with stable IDs and cross-reference checks. | Enables independent components and traceability. Define data contracts incrementally as required by each feature rather than upfront. |
| ADR-004 | Generated tests perform actions but cannot determine the requirement verdict or fabricate trusted evidence. | Independent observers and validation engine establish outcomes. |
| ADR-005 | Combine deterministic pre-execution checks with AI semantic review and explicit human approval. | Model self-review alone is insufficient. Changes to approved artifacts require revalidation and reapproval; failed checks block execution. |
| ADR-006 | Treat generated code as untrusted; use controlled fixtures initially and genuine isolation for arbitrary code. | Approval is not a sandbox. Restrict paths, credentials, network and resources; enforce timeouts and cleanup. A subprocess alone is not security isolation. |
| ADR-007 | Collect observations concurrently with test execution and evaluate at runtime checkpoints. | Preserve online validation contribution; measure latency rather than claim hard real-time guarantees. |
| ADR-008 | Correlate evidence using run/action context, observer/interface IDs, sequence and timestamps; preserve raw references. | Avoid mixing unrelated observations or treating fabricated output as proof. |
| ADR-009 | Distinguish PASS, FAIL, INCONCLUSIVE and ERROR. | PASS requires sufficient confirming evidence; FAIL requires evidence of a violation; INCONCLUSIVE means insufficient evidence; ERROR means infrastructure/execution failure. Define precedence and pending states before runtime implementation. |
| ADR-010 | Prefer deterministic validation for objective rules; use AI only where semantic/visual judgment is needed. | Reduces cost, latency and nondeterminism; retain provenance and uncertainty. |
| ADR-011 | Keep framework LLM providers interchangeable and independent of the development agent. | Nemotron is the initial coding agent, not a mandatory runtime provider. Track model, prompt/configuration and provider capabilities; support mock responses. |
| ADR-012 | Develop and evaluate deterministic and AI-assisted mechanisms incrementally within each functional component. | Isolate infrastructure failures from model failures. Build foundations and integrate AI where it adds measurable value. |
| ADR-013 | Separate automated software tests from academic evaluation datasets and metrics. | Reference labels measure AI accuracy; users need not supply labels on every run. Evaluate correct and faulty systems and invalid tests. |
| ADR-014 | Work one milestone at a time, review and test before committing, and keep docs synchronized. | Optimize time to successful implementation, not model throughput or amount of generated code. |

| ADR-015 | Develop the desktop GUI alongside application functionality while keeping the core logic independent of the GUI. | The GUI is part of the product, not an afterthought; it evolves with the features it presents. Core logic remains reusable and testable. |
| ADR-016 | Build a hybrid AI/algorithmic framework with substantive independent engineering, not a prompt/API wrapper. | Implement and test meaningful analysis, selection, execution, evidence and validation logic; evaluate AI assistance against independent baselines. Hosting a model locally alone is not sufficient. |
| ADR-017 | Investigate specialized local models and evaluation-driven fine-tuning where justified. | Start from pretrained baselines; assess data availability, feasibility and advisor expectations before committing to training. No requirement to train every model or to train a large model from scratch. |

## Proposed implementation defaults

- Python 3.12, pytest, Ruff, `src/` package layout and `pyproject.toml` for M0. Confirm installed interpreter; report blockers instead of silently changing versions.
- SQLite (built-in `sqlite3` module) for per-project persistence, JSON artifacts, async orchestration where useful; desktop GUI with PySide6-Essentials.
- Dedicated execution planning module; exact ownership/API finalized before execution implementation.
- Bounded regeneration and retries; no implicit approval, unchecked execution or silent fallback.
- Avoid unnecessary agent frameworks, message brokers, microservices and other heavy infrastructure unless a concrete need is reviewed.

## M2.2 Implementation Decisions

| ID | Decision | Rationale / consequence |
|---|---|---|
| ADR-018 | Use Python's built-in `sqlite3` module for persistence; no SQLAlchemy or ORM at this stage. | Keeps dependencies minimal; schema is simple and stable; avoids ORM overhead for straightforward CRUD operations. |
| ADR-019 | Each framework project has its own directory and SQLite database (`project.db`). | Complete isolation between projects; simple backup/copy; no cross-project contamination; matches user mental model of "project folders". |
| ADR-020 | Framework project location and tested software source code location are distinct concepts. | The framework stores its own data (requirements, metadata) separately from the software under test. Source code is only referenced, never copied or modified. |
| ADR-021 | Source code directory is optional at project creation and can be updated later. | Requirements can be captured before implementation exists; supports iterative development workflows. |
| ADR-022 | Requirement IDs (REQ-XXXX) are unique within a project but may repeat across projects. | Simple sequential numbering per project; no need for globally unique IDs; matches user expectation of "first requirement in this project". |
| ADR-023 | `RequirementManager.clear()` raises `NotImplementedError` for persistent storage. | Prevents accidental deletion of persisted requirements; project-level operations (delete project) are separate and not implemented in M2.2. |
| ADR-024 | Recent projects persisted via `QSettings` (platform-native: registry on Windows, plist on macOS, INI on Linux). | No additional dependencies; automatic platform-appropriate storage; survives application restarts. |
| ADR-025 | Welcome screen is the initial view; project workspace shown after project open/create. | Clear separation between project management and requirement management; matches common desktop application patterns. |
| ADR-026 | Database schema version stored in `schema_info` table for future migrations. | Enables schema evolution without breaking existing projects; version checked on open. |
| ADR-027 | Parameterized SQL queries and explicit transactions for all database operations. | Prevents SQL injection; ensures atomicity; protects against partial writes on failure. |
| ADR-028 | Source code directory is validated for existence when set, but missing directory doesn't block project access. | User notified of missing source but can still work with requirements; supports workflows where source moves temporarily. |
| ADR-029 | Requirements currently have persistent storage but have not yet undergone consistency analysis or approval. | Requirement consistency analysis and approval workflow are deferred to M2.3+. |

## M2.3 Implementation Decisions

| ID | Decision | Rationale / consequence |
|---|---|---|
| ADR-030 | Requirement Consistency Agent implemented as a standalone module (`src/framework/consistency.py`) with no GUI or storage dependencies. | Enables independent testing, reuse, and clear separation of concerns. Analysis logic is pure and deterministic. |
| ADR-031 | Conservative normalization: CRLF/CR → LF, trim outer whitespace only. Preserve case, punctuation, numbers, operators, negation, internal whitespace. | Exact duplicate detection must not conflate semantically different requirements. Over-normalization would cause false positives. |
| ADR-032 | Exact duplicate detection via deterministic normalized string equality. No hashing, embeddings, or similarity algorithms. | Simple, auditable, and sufficient for M2.3 scope. Future semantic analysis will build on this foundation. |
| ADR-033 | Two result types in M2.3: DUPLICATE and NO_EXACT_DUPLICATE. NO_EXACT_DUPLICATE is explicitly not a full semantic COMPATIBLE verdict. | Prevents false confidence. Semantic analysis (COMPATIBLE, CONFLICT, UNCERTAIN) deferred to M2.4+. |
| ADR-034 | Asynchronous analysis using Qt QThread + worker pattern with signals. No external async frameworks. | Lightweight, integrates with Qt event loop, all widget updates on GUI thread. Avoids unnecessary dependencies. |
| ADR-035 | Genuine animated circular indeterminate loading indicator using custom QPainter/QTimer widget (_CircularSpinner). Draws rotating arc at 20 FPS. No artificial delays. | Real feedback for real work. Custom spinner provides genuine rotation animation unlike QProgressBar border-top-color hack. |
| ADR-036 | Result panel with color-coded headings: amber DUPLICATE, green success, red error, amber warning. Matches application visual design. | Clear, accessible status communication. Consistent with existing GUI styling. |
| ADR-037 | Edit action restores submitted text to input for modification and re-analysis. Discard clears pending submission. | Supports iterative requirement refinement without losing user input. No modification of stored requirements. |
| ADR-038 | Overlapping submissions prevented by disabling input controls during analysis. Stale results cannot affect different project. | Prevents race conditions and project isolation violations. Simple and effective. |
| ADR-039 | Analysis failures display in result panel (not QMessageBox), preserving input for retry. | Consistent error presentation. User can edit and re-analyze without re-typing. |
| ADR-040 | Thread cleanup in widget closeEvent with quit/wait. Worker and thread deleted via deleteLater. Analysis-active state kept True until cleanup complete. | Prevents resource leaks and crashes on application shutdown. Worker deletion correctly coordinated with thread lifecycle. |
| ADR-041 | Link to REQUIREMENT_CONSISTENCY_AGENT.md from ROADMAP.md without duplicating mathematical content. | Single source of truth for technical design. Roadmap records implementation status and decisions. |
| ADR-042 | GUI components modularized: AnalysisWorker → analysis_worker.py, ResultPanel/LoadingIndicator → analysis_widgets.py. | Separation of concerns. RequirementsPage coordinates workflow; widgets are reusable. |
| ADR-043 | CONTENT_PANEL_STYLE scoped to panel widgets via object names (#inputPanel, #listPanel, #resultPanel, #loadingIndicator). | Fixes unwanted label borders caused by broad QFrame selector affecting descendant QLabels. |
| ADR-044 | Project closure/switching and application shutdown prevented during active analysis (including cleanup phase) via MainWindow checks. | Prevents thread destruction while running, stale results persisting to wrong project, and unsafe shutdown. |
| ADR-045 | Successful save with failed display refresh shows amber "Warning" heading (not red "Analysis Failed"). | Correctly distinguishes failure types. User sees that requirement was saved. |
| ADR-046 | User-provided requirement text HTML-escaped before insertion into rich-text labels. | Prevents HTML injection and ensures literal display of text containing <, >, &, etc. |
| ADR-047 | Database retrieval failures for existing requirements handled gracefully with inline error feedback. | Analysis cannot proceed without existing requirements; user informed without losing input. |
| ADR-048 | Stale duplicate results invalidated when user manually changes input text. Edit/Discard actions never overwrite new submissions. | Prevents confusion from stale UI state. User input changes clear previous results. |

## M2.4 Implementation Decisions (Semantic Prototype + Hybrid Analysis)

| ID | Decision | Rationale / consequence |
|---|---|---|
| ADR-049 | Embedding model: `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` with CPU inference and local-files-only loading. | Lightweight (384-dim), well-established, supports offline inference after initial download. Pinned revision ensures reproducibility. Model download during setup requires internet. |
| ADR-050 | NLI model: `cross-encoder/nli-deberta-v3-small` revision `fa2804872c3b4bd748f38c0185cc85775361e735` with CPU inference and local-files-only loading. | Small cross-encoder suitable for CPU; bidirectional NLI enables directional argmax classification. Pinned revision ensures reproducibility. Model download during setup requires internet. |
| ADR-051 | Explicit softmax applied exactly once to raw logits (deferred: raw-logit enforcement not independently verified); no silent fallbacks for tokenization or label mapping. | Prevents silent errors; model config `id2label` read dynamically; fails fast if mapping unavailable. Raw-logit enforcement recorded as deferred. |
| ADR-052 | Token limit validation (512 tokens) with rejection of oversized inputs rather than silent truncation. | Silent truncation could produce apparently valid but incorrect conclusions. Explicit rejection forces user to shorten inputs. |
| ADR-053 | Batched NLI inference with configurable batch size (16) for both E→Q and Q→E directions. | Reduces inference overhead; keeps model loaded during application runtime. |
| ADR-054 | In-memory float32 embedding matrix with explicit row-to-requirement-ID mapping (`EmbeddingIndex`). | Matrix-vector multiplication for efficient cosine similarity ranking; deterministic tie-breaking by requirement ID. |
| ADR-055 | Embedding cache with model/revision/preprocessing version tracking; rejects incompatible versions. | Prevents mixing embeddings from different model versions or preprocessing pipelines. Cache invalidated on requirement changes. |
| ADR-056 | Atomic requirement + embedding persistence via `RequirementManager.add_requirement_with_embedding()` using single transaction. | Ensures requirement and its embedding are always consistent; no orphaned embeddings or requirements without embeddings. |
| ADR-057 | Bidirectional NLI classification with directional argmax: E/E→DUPLICATE, C/C→CONFLICT, N/N→COMPATIBLE, mixed→UNCERTAIN. | Simple, auditable rule set based on experimental evaluation. No calibrated confidence thresholds. |
| ADR-058 | Findings sorted by blocking priority: CONFLICT > DUPLICATE > UNCERTAIN > COMPATIBLE, then by similarity desc, then by requirement ID. | Ensures most critical findings presented first; deterministic ordering for reproducibility. |
| ADR-059 | Coverage reporting: repository_size, evaluated, skipped (below threshold). | Transparent disclosure of analysis scope; skipped comparisons are not classified as compatible. |
| ADR-060 | Admission recommendation: NO_BLOCKING_FINDINGS or REVIEW_REQUIRED based on any blocking finding (CONFLICT, DUPLICATE, UNCERTAIN). | Conservative policy: any blocking finding requires review. Exact-match shortcut remains fast path for confirmed duplicates. |
| ADR-061 | Approval guards in GUI: successful analysis, NO_BLOCKING_FINDINGS, text unchanged, no active analysis, embedding available. | Prevents approval of unanalyzed, modified, or incomplete submissions. Embedding reused from analysis (no re-encoding). |
| ADR-062 | Result panel displays grouped findings by relationship type with color coding: CONFLICT (red), DUPLICATE (amber), UNCERTAIN (gray), COMPATIBLE (green). COMPATIBLE findings collapsed by default. | Clear visual distinction; preserves all evaluated blocking findings; shows counts, IDs, original text, method, evidence. Coverage visibly disclosed. |
| ADR-063 | Similarity threshold of 0.5 is an experimental configuration value, not a production guarantee. | Retrieval recall for labeled duplicate/conflict pairs not independently validated. Threshold subject to change based on evaluation. |
| ADR-064 | **Superseded by ADR-073–ADR-077.** Numerical/technical entity analysis was deferred in semantic prototype; implemented in M2.4.5 Hybrid Analysis. | Hybrid Analysis now includes numerical constraint extraction, unit normalization, interval/scope analysis, technical entity analysis, and hybrid decision precedence. |
| ADR-065 | Offline inference supported; model download during setup requires internet. Independent verification with networking disconnected has not been performed. | Local-files-only loading ensures no runtime network dependency. Setup documentation must include model download instructions. |
| ADR-073 | Numerical constraint extraction: regex-based detection of quantities, units, operators, comparators, and intervals in requirement text. Supported operators: `<=`, `<`, `>=`, `>`, `=`, `range` (between X and Y). Units from canonical UNITS/ALIASES. Rejects: compound units, relative changes (+/-), fractional counts, exclusive integer bounds, temperature differences, explicit range boundary qualifiers. | Deterministic extraction enables precise numerical comparison without relying on NLI for quantitative reasoning. Unsupported expressions return UNCERTAIN. |
| ADR-074 | Unit normalization: canonical unit mapping with conversion factors for SI and common engineering units; rejects incompatible unit comparisons. | Prevents false contradictions from unit mismatches (e.g., "5 ms" vs "0.005 s" are equivalent). Incompatible dimensions return NOT_COMPARABLE. |
| ADR-075 | Interval and scope analysis: detects numeric ranges, tolerances, and conditional bounds; compares intervals for overlap, containment, or contradiction. Scope analysis verifies same context (same dimension, same identifier). Rejects: different dimensions, different identifiers, non-SAME_CONTEXT scope. | Enables detection of contradictory numeric specifications (e.g., "response < 100 ms" vs "response > 200 ms"). Non-comparable contexts return NOT_COMPARABLE or UNCERTAIN. |
| ADR-076 | Technical entity analysis: extracts domain-specific entities (port, channel, interface, message_id) and compares for semantic compatibility. Supported behaviors: port connection_policy (accept/reject), channel/interface activation (enable/disable), message_id message_handling (process/discard). Rejects: scope restrictions, multiple entities, unsupported patterns, invalid port numbers. | Catches conflicts NLI may miss (e.g., "accept connections on port 80" vs "reject connections on port 80"). Different identifiers return COMPATIBLE. Unsupported patterns return UNCERTAIN. |
| ADR-077 | Hybrid decision precedence: 1) Decisive numerical (EQUIVALENT→DUPLICATE, LOGICAL_CONFLICT/SPECIFICATION_CONFLICT→CONFLICT). 2) Decisive entity (EQUIVALENT→DUPLICATE, CONFLICT→CONFLICT, COMPATIBLE→COMPATIBLE). 3) Preserve NLI classification. 4) Numerical COMPLEMENTARY with NLI COMPATIBLE → COMPATIBLE; otherwise UNCERTAIN. Conservative uncertainty: any blocking finding (CONFLICT, DUPLICATE, UNCERTAIN) triggers REVIEW_REQUIRED. | Deterministic, auditable precedence. Numerical/technical checks are authoritative where applicable; NLI handles remaining semantic cases. Uncertainty is never silently resolved. |

## M2.5 Implementation Decisions (Requirement Resolution Workflow)

| ID | Decision | Rationale / consequence |
|---|---|---|
| ADR-066 | Atomic requirement and embedding deletion via `RequirementManager.delete_requirement(requirement_id)` in a single SQLite transaction. | Ensures consistency; no orphaned embeddings or partial deletions. Idempotent: no-op if requirement doesn't exist. |
| ADR-067 | Requirement IDs (REQ-XXXX) are never reused after deletion. Next requirement receives next sequential number. | Stable traceability; prevents ID collision; matches user expectation that "REQ-0003" always refers to the same logical requirement. |
| ADR-068 | No schema migration required for pre-M2.5 databases. Existing `requirements` and `requirement_embeddings` tables support deletion natively. The `req_sequence` key in `project_metadata` is initialized on first use without increasing the schema version. | Backward compatibility; users can delete requirements in existing projects without migration steps. |
| ADR-069 | GUI delete button for the currently selected requirement with modal confirmation dialog showing ID and text. | Prevents accidental deletion; explicit user intent required. List auto-refreshes after deletion. |
| ADR-070 | Lazy embedding index reconstruction: cache marked stale on deletion; rebuilt on next analysis by loading remaining valid embeddings from database. When all remaining cached embeddings are valid (matching model/revision/preprocessing version), no additional inference is required — only O(n) database loads for n remaining requirements. | Significant performance benefit for large repositories. Avoids unnecessary re-encoding when cache is already valid. |
| ADR-071 | Analysis result cleared when any requirement is deleted. User must re-analyze against updated repository. | Prevents stale findings from persisting; ensures analysis reflects current repository state. |
| ADR-072 | Fixed HTML entity rendering in `analysis_widgets.py`: finding text/explanations display unescaped characters (apostrophes, ampersands, angle brackets) in plain-text QLabels. User-provided text never interpreted as HTML. | Fixes display of `&#x27;`, `&amp;`, `&lt;`, `&gt;` as literal text. Plain-text labels show original characters; rich-text labels (headers) retain HTML formatting. |

## GUI design direction

- Dark navy navigation sidebar (#192840) on the left with blue accent for selected items (#2B5388)
- Light main content area (#F5F7FB) on the right with white content panels (#FFFFFF)
- Primary actions use blue (#285B99)
- Primary text: #1E293B, Secondary text: #64748B, Borders: #E2E8F0
- MainWindow provides application shell and navigation; individual functional pages implemented in separate modules (e.g., RequirementsPage)
- Incremental functional pages added to sidebar as milestones progress
- No placeholder pages or nonfunctional navigation controls
- **PySide6-Essentials is the selected GUI dependency.**
- **GUI development occurs alongside functional development.**
- **MainWindow owns the application shell and a dedicated Sidebar widget.**
- **Shared GUI styling is centralized in styles.py.**

## Deferred decisions

Storage versioning mechanics; observer lifecycle/event transport; action API and sandbox design; runtime checkpoint scheduling and verdict aggregation; LLM provider capabilities and prompt/version policy; packaging and device support; cloud/local deployment policy and whether fully offline operation is required; specialized model selection, training datasets, algorithms and fine-tuning feasibility; evaluation dataset sizes and numerical acceptance thresholds. These are not tasks for M0.

## Academic contribution guardrail

The lecturers have warned about projects whose apparent backend intelligence consists largely of AI API calls. Our response is to implement and evaluate independently meaningful mechanisms, not to disguise API calls or assume fine-tuning automatically satisfies academic expectations. Candidate approaches include requirement retrieval/NLI/constraint analysis, Python static interface analysis, capability-based observer selection and deterministic test generation/validation where appropriate. Confirm advisor expectations before committing substantial training effort. These candidates are deferred, not M0 deliverables.

## Development principles for incremental feature-oriented development

| ID | Principle | Rationale |
|---|---|---|
| DP-001 | Prioritize working, independently testable features. | Each step delivers verifiable functionality that can be reviewed and approved. |
| DP-002 | Follow the actual application data flow. | Implementation order matches how data moves through the system, not abstract layers. |
| DP-003 | Introduce data models, dependencies and abstractions when needed. | Avoid premature infrastructure; add complexity only when it solves a real problem. |
| DP-004 | Develop the GUI incrementally alongside application functionality. | The GUI is part of the product, not an afterthought; it evolves with the features it presents. |
| DP-005 | Keep GUI code separate from underlying application logic. | Enables independent testing, reuse, and future UI technology changes. |
| DP-006 | Each independently working step may be reviewed, approved and committed separately. | Supports incremental delivery and reduces integration risk. |
| DP-007 | Do not automatically advance to the next step. | Human review and approval required before proceeding. |

## Book consistency review (retain for future academic revision)

References use printed book page numbers (PDF page number is one greater).

- Figure 5 (p. 13): add explicit Generated Test Validation before user approval; represent runtime observation concurrently with execution; align conflict resolution options with section 3.3.1 and show cancellation.
- Figure 4 (p. 12): explicitly assign creation of the Execution Plan.
- Section 3.3.1 (p. 13): clarify persistence of newly approved non-conflicting requirements and versioning of replacements.
- Sections 3.3.5–3.3.6 (p. 16): define runtime checkpoint triggers, deadlines and observation windows.
- Sections 3.6–3.7 (pp. 18–20): add dedicated conflict detection evaluation; distinguish test generation correctness from the validator's ability to classify valid and invalid tests. Operationalize metrics, including execution success independently of application PASS/FAIL.

These notes do not modify the original PDF or presentation. Literature citations have not been independently verified in this implementation review.
