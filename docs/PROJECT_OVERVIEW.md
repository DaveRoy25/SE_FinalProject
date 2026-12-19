# Project overview

**Project:** AI-Driven Framework for Requirement-Based Test Generation and Real-Time External Software Validation

**Academic baseline:** Phase A capstone project book, code 26-2-D-4, Braude College of Engineering. See the original PDF in `docs/` (its existing filename may be retained), especially sections 1.4–1.5 and 3.1–3.7. The presentation in `docs/` is supporting material, not a replacement for the book. These Markdown documents capture agreed implementation principles and proposed details separately from the academic baseline.

## Purpose

Transform natural-language software requirements, source code and available system information into executable tests, then independently validate externally observable behavior during execution. The contribution is the integrated workflow, not just AI-generated tests: requirement consistency, understanding, test generation and pre-execution validation, approval, observation, evidence correlation, runtime validation and traceable reporting.

## Final product and academic contribution

The final deliverable is an installable desktop application with a graphical user interface (GUI), not merely scripts or a CLI. Users should be able to manage projects, import requirements and source code, resolve conflicts, review and approve generated tests, monitor execution and inspect evidence-backed reports through the GUI. The core remains independently usable and testable. Windows is the initial development environment; GUI toolkit and distribution mechanism remain open.

The framework must provide substantive independently implemented engineering and analysis, not simply forward inputs to general-purpose AI APIs. Use a hybrid approach combining software analysis, decision algorithms, runtime infrastructure and specialized AI models where beneficial. Pretrained models and external services are allowed; investigate local specialized models and fine-tuning based on measured need and academic value. Neither fine-tuning nor full offline operation is committed yet.

## Functional scope

- Accept requirements and maintain a repository of approved requirements and context; detect conflicts and allow user resolution before proceeding.
- Analyze source code and available system information; extract behavioral units and validation targets; classify behaviors and identify observable interfaces.
- Select testing strategies and observers; produce a structured test specification describing actions, validation rules, evidence requirements and execution context.
- Generate executable tests; validate their alignment with the approved specification and requirements; obtain explicit user approval before execution planning.
- Create execution plans, execute approved tests, activate observers, collect and correlate evidence, evaluate targets at runtime checkpoints and report results with traceability.

## Quality goals

Modularity, extensibility, maintainability, scalability across multiple interfaces, low intrusiveness and adaptability to different environments. Runtime validation means online evaluation during execution with measurable latency, not hard real-time guarantees.

## Scope and delivery

The full design includes GUI, filesystem, APIs, logs, process output, databases and other external interfaces, including devices. Not all interface types need to be implemented in the first prototype; unsupported types must be explicitly reported, not silently simulated. The first vertical slice will target controlled command-line applications and process output plus file/log evidence. A CLI is proposed only as an initial development and integration interface; the final desktop GUI is part of the product scope. Further interface support is staged in `ROADMAP.md`.

## Evaluation

Keep framework correctness tests separate from academic evaluation. The latter uses manually labeled requirements, reference tests, known correct/faulty applications and repeated runs to measure behavior extraction, test quality, pre-execution validator accuracy, conflict detection, strategy/observer decisions, execution success, validation accuracy, observer coverage, evidence correlation, consistency, overhead and manual effort reduction. Reference labels are evaluation artifacts, not mandatory inputs for ordinary users.

## Development approach

Nemotron via VS Code Copilot Agent is the initial implementation agent. The model used by the framework itself is a separate configurable choice. Develop incrementally, test each milestone, review changes and commit only validated work. See `DECISIONS.md`, `ARCHITECTURE.md` and `ROADMAP.md`.

## Current implementation status

**Completed milestones:**
- M0 — Project foundation
- M1.1 — Requirement and Behavior Data Models
- M2.1 — Initial desktop GUI and requirement input
- M2.2 — Persistent requirement repository and project management
- M2.3 — Deterministic Requirement Consistency Analysis and GUI Foundation
- M2.4 — Local AI and Optimized Semantic Analysis (M2.4.1–M2.4.5 completed, including Hybrid Analysis)
- M2.5 — Complete Requirement Resolution Workflow

**M2.4 implemented functionality (M2.4.1–M2.4.5):**
- Embedding service with `sentence-transformers/all-MiniLM-L6-v2` (CPU, local-files-only loading; offline inference supported, model download during setup requires internet)
- NLI service with `cross-encoder/nli-deberta-v3-small` (CPU, local-files-only loading; offline inference supported, model download during setup requires internet)
- Matrix-based candidate retrieval with cosine similarity ranking
- Bidirectional NLI classification with directional argmax (E/E, C/C, N/N, mixed)
- Embedding cache with atomic requirement+embedding persistence
- Approval guards preventing unanalyzed/modified submissions
- GUI integration with grouped findings display and coverage disclosure
- Explicit softmax applied once to raw logits (deferred: raw-logit enforcement not independently verified)
- Dynamic label mapping from model config (`id2label`); fails if mapping unavailable
- Token limit validation (512 tokens); rejects oversized inputs
- Batched inference with configurable batch size (16)
- **Hybrid Analysis (M2.4.5):** Numerical constraint extraction, unit normalization, interval/scope analysis, technical entity analysis, hybrid decision precedence (decisive numerical findings > decisive technical entity findings > NLI, subject to the complementary constraint handling defined in ADR-077), conservative uncertainty handling (any blocking finding triggers REVIEW_REQUIRED), GUI integration

**M2.5 Requirement Resolution Workflow implemented functionality:**
- Atomic requirement and embedding deletion in single SQLite transaction
- Persistent requirement ID allocation (automatically allocated IDs never reused; gaps persist)
- Backward compatibility with pre-M2.5 project databases (no migration needed; `req_sequence` key in `project_metadata` initialized on first use without schema version increase)
- GUI deletion with modal confirmation dialog (single Delete button for selected requirement)
- Lazy embedding index reconstruction without re-encoding when all remaining cached embeddings are valid
- Analysis invalidation after deletion (stale results cleared)
- Safe plain-text rendering of analysis findings (fixed HTML entity issue: apostrophes, ampersands, angle brackets display correctly)
- 833 passing automated tests (unit, integration, GUI regression); Ruff linting and formatting checks pass
- Successful targeted manual GUI acceptance tests

**Known limitations (documented in ROADMAP.md):**
- Experimental retrieval threshold (0.5) not independently validated
- Imperfect NLI classification for independent compatible obligations
- No fine-tuning or custom models; pretrained models only
- Offline inference supported; independent verification with networking disconnected has not been performed
- Raw-logit enforcement deferred
- Compatible findings collapsed; coverage visibly disclosed
- Editing existing requirements is deferred (deletion + re-add is the current workflow)

**Pending milestones:**
- M3 — Test Understanding Agent
- M4+ — Structured Test Specification, Test Generation, Execution Engine, Reporting
