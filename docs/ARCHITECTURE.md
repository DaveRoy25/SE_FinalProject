# Architecture

Based on project book sections 3.2–3.5 and Figures 4–6. This document preserves the conceptual components while recording implementation boundaries agreed in the review. Exact schemas and APIs will be specified when their milestone begins.

## Workflow

```mermaid
flowchart TD
    A[Requirements] --> B[Requirement Consistency Agent]
    R[(Requirement Repository)] <--> B
    B --> C{Conflict detected?}
    C -->|Yes| D[User resolution]
    D -->|Modify or replace| B
    D -->|Cancel| X[Stop]
    C -->|No unresolved conflict| E[Test Understanding Agent]
    S[Source code and system information] --> E
    E --> F[Structured Test Specification]
    F --> G[Automated Test Generation]
    G --> H[Generated Test Validation]
    H -->|Invalid| G
    H -->|Valid| I{User approves test?}
    I -->|Reject or revise| G
    I -->|Approve| J[Execution Plan]
    J --> K[Execution Engine]
    K --> L[Observer Infrastructure]
    L --> M[Evidence Aggregation]
    M --> N[Validation Engine at runtime checkpoints]
    N --> O[Reporting Component]
    O --> P[Validation Report]
```

The execution engine runs test actions concurrently with active observers; the diagram shows data/control dependencies, not sequential observer activation after execution. Invalid/rejected tests may also be abandoned; regeneration is bounded. Data Storage is cross-cutting and omitted from this diagram for readability.

## Component responsibilities

| Component | Responsibility and boundaries |
|---|---|
| Requirement Consistency Agent | Compare submitted requirements against approved context; distinguish conflict from refinement; report uncertainty; never silently resolve a conflict. Implements conservative normalization, exact duplicate detection, matrix-based candidate retrieval, bidirectional NLI classification with directional argmax, deterministic hybrid analysis (numerical constraint extraction, unit normalization, interval/scope analysis, technical entity analysis), hybrid decision precedence (decisive numerical findings > decisive technical entity findings > NLI, subject to the complementary constraint handling defined in ADR-077), conservative uncertainty handling (any blocking finding triggers REVIEW_REQUIRED), and admission recommendation with coverage disclosure. |
| Requirement Repository | Persist approved requirements, identifiers, versions and context; retain traceability when a requirement is replaced or deleted. Includes persistent embedding cache with model/revision/preprocessing version tracking. Supports atomic requirement+embedding deletion and lazy index reconstruction without re-encoding when cached embeddings are valid. Requirement IDs are never reused after deletion; sequence counter stored under the `req_sequence` key in
the `project_metadata` table without schema version increase. |
| Test Understanding Agent | Combine approved requirements with source/system information to extract behaviors, targets, interfaces, actions, strategies, observers, rules and evidence needs. Requirements define expected outcomes; implementation does not override them. |
| Structured Test Specification | Machine-readable, validated intermediate artifact shared by downstream components. |
| Automated Test Generation | Generate executable test actions from the specification; do not invent or weaken validation targets. |
| Generated Test Validation | Deterministic syntax, structure, reference and capability checks plus AI semantic review; report findings. Neither syntax nor LLM approval alone proves semantic correctness. |
| User approval | Explicitly approve/reject the validated test artifact; bind approval to exact versions of specification and executable test; changes invalidate approval. |
| Execution planning | Derive actions, observer lifecycle, validation checkpoints, timeouts and evidence requirements from approved artifacts. Proposed owner: dedicated planning module under orchestration, not a third AI agent. |
| Execution Engine | Enforce approval, coordinate action execution, observer readiness and lifecycle, checkpoints, cancellation, timeout and cleanup; never trust the generated test to issue its own final verdict. |
| Observer Infrastructure | Interface-specific observation adapters with consistent lifecycle and event contract. Report observation failures separately from application failures. |
| Evidence Aggregation | Correlate observations by run, observer/interface, action when known, timestamps and target-specific rules; preserve raw evidence references. |
| Validation Engine | Evaluate approved rules against evidence at checkpoints; deterministic checks where possible; AI-assisted semantic/visual evaluation when appropriate. |
| Reporting Component | Produce evidence-backed outcomes, timestamps, discrepancies and traceability to requirement versions and validation targets. |
| Data Storage Component | Store specifications, generated tests, approvals, plans, runs, evidence and reports. Keep large artifacts outside database rows where appropriate. |

## Desktop application boundary

The final product is an installable desktop GUI. The GUI calls application/orchestration services rather than directly invoking model APIs, observers or storage. The GUI presents requirements, conflict resolution, specifications, test approval, execution progress, cancellation, evidence and reports. Long-running work must not block the UI thread; expose progress, errors and cancellation through the application boundary. Keep a CLI or programmatic interface for development and automated tests. **PySide6-Essentials is the selected GUI toolkit.** GUI of the framework is distinct from GUI observation of the software under test.

**MainWindow** owns the application shell and a dedicated **Sidebar** widget. **Shared GUI styling is centralized in styles.py.**

## Hybrid AI and algorithmic design

Preserve the book's component boundaries. The following are candidate implementation directions, to be evaluated and specified at the relevant milestone; they are not instructions to implement all mechanisms immediately.

| Component | Independent engineering | AI assistance or specialized ML candidates |
|---|---|---|
| Requirement Consistency Agent | Candidate retrieval (matrix-based cosine similarity), scoped constraint comparison (numerical constraint extraction, unit normalization, interval/scope analysis), conflict decision logic (directional argmax), uncertainty handling, coverage disclosure, admission recommendation | Local embeddings (MiniLM), NLI classifier (DeBERTa-v3-small), bidirectional NLI with directional argmax classification; fine-tuning deferred |
| Test Understanding Agent | Static source analysis (initially Python AST), interface/dependency detection, behavior-to-interface mapping | Natural-language interpretation and unresolved cases |
| Strategy and observer selection | Capability registry, compatibility checks and selection rules | Optional assistance where deterministic selection is insufficient |
| Automated Test Generation | Specification-to-action/code translation, reusable action library and templates where applicable | Custom action generation for cases not covered by templates |
| Generated Test Validation | Syntax/AST, action/target coverage, reference and capability checks | Semantic review; cannot independently authorize execution |
| Runtime execution, observers, evidence, validation, reporting | Scheduling, lifecycle, observation, temporal correlation, rule evaluation and traceability | Optional semantic or visual interpretation and explanations |

Semantic similarity is candidate retrieval, not proof of contradiction. Constraint comparisons must account for scope, conditions and units; unresolved cases must be surfaced rather than guessed. Static analysis may miss dynamic behavior. Evaluate these limitations and avoid pretending unsupported cases are handled. Model roles may share a pretrained model or use specialized models. Keep inference/provider boundaries separate from application logic; cloud and local backends are candidates, with offline requirements deferred. A locally hosted model alone does not establish independent engineering contribution.

If fine-tuning is justified, keep training code, dataset provenance, preprocessing and evaluation separate from production inference. Compare rules, pretrained baseline, fine-tuned model (if developed), LLM-only baseline and hybrid approach where feasible; avoid leakage by splitting related requirements/projects together. Do not require training datasets or labels from ordinary users at runtime.

## Data contracts (initial inventory, not finalized schemas)

The book's Structured Test Specification fields are: Requirement, Behavioral Units, Validation Targets, Interfaces, Actions, Testing Strategy, Observers, Validation Rules, Evidence Requirements and Execution Context. Preserve all ten in the eventual contract. Proposed Pydantic models: Requirement, BehavioralUnit, ValidationTarget, Interface, Action, ObserverConfiguration, ValidationRule, EvidenceRequirement, StructuredTestSpecification, GeneratedTest, Approval, ExecutionPlan, Observation, AggregatedEvidence, ValidationResult and ValidationReport.

Use stable IDs and explicit references. Validate uniqueness, reference integrity, supported capabilities and target coverage in addition to field types. A validation target should link to its originating behavioral unit, observation interface(s), observer(s), validation rule(s) and evidence requirements; exact cardinalities are deferred to M1. Version artifacts and preserve provenance. Observation metadata should include run ID, observation ID, observer/interface IDs, sequence number, timestamp, payload or artifact reference and action ID where known. Correlation must not rely on timestamps alone.

## Runtime boundaries

Start observers and confirm readiness before relevant actions; collect observations while the target runs; evaluate at explicitly scheduled checkpoints, with deadlines and a final drain/cleanup. Use monotonic time for durations and UTC timestamps for reporting. Do not treat a missing event as failure until its observation window closes and observer health/coverage is established. Distinguish pending internal state from terminal verdicts (PASS, FAIL, INCONCLUSIVE, ERROR). Exact aggregation and verdict precedence will be specified before runtime implementation.

Generated code is untrusted. Initially run only controlled fixtures with restricted actions and dedicated working directories; never claim a subprocess is a sandbox. Arbitrary generated code requires appropriate isolation and permissions. See `DECISIONS.md`.

## Technology direction

Book baseline: Python, JSON, Pydantic, SQLAlchemy, OpenAI libraries, Requests, Watchdog, OpenCV and Git/GitHub. Proposed implementation defaults: Python 3.12, pytest, Ruff, SQLite, asyncio/subprocess; desktop GUI with PySide6-Essentials. Add dependencies when needed, not all at M0. LLM provider abstraction must support capability differences and mock testing; no vendor-specific coupling in domain or runtime components. No heavy agent framework or distributed infrastructure without a reviewed need.
