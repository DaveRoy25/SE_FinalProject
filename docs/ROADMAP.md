# Implementation roadmap

**Current milestone: M2.5 — Complete Requirement Resolution Workflow (implemented, verified and approved).**

M0, M1.1, M2.1, M2.2, M2.3, M2.4 (semantic prototype: M2.4.1–M2.4.4; Hybrid Analysis: M2.4.5) and M2.5 have been implemented, verified and approved. The desktop application includes persistent SQLite-based project management, a Requirement Consistency Agent with exact duplicate detection, bidirectional NLI semantic analysis, and deterministic hybrid analysis (numerical constraint extraction, unit normalization, interval/scope analysis, technical entity analysis), asynchronous analysis, an animated loading indicator, interactive result presentation, and a complete requirement resolution workflow with atomic deletion, persistent ID allocation, and lazy embedding index reconstruction.

The semantic prototype (M2.4.1–M2.4.4) implements matrix-based candidate retrieval, bidirectional NLI classification with directional argmax, embedding reuse, atomic persistence with approval guards, and full GUI integration. Its known limitations at that stage were: experimental retrieval threshold (0.5), imperfect NLI classification for independent compatible obligations and numerical contradictions, numerical/technical entity analysis not yet integrated, offline inference supported but not independently verified with networking disconnected, raw-logit enforcement deferred, compatible findings collapsed with visible coverage disclosure.

Hybrid Analysis (M2.4.5) adds deterministic numerical/technical entity analysis with conservative precedence: decisive numerical findings > decisive technical entity findings > NLI (E/E, C/C, N/N, mixed), subject to the complementary constraint handling defined in ADR-077. Uncertainty is handled conservatively: any blocking finding (CONFLICT, DUPLICATE, UNCERTAIN) triggers REVIEW_REQUIRED.

Do not implement future milestones without explicit authorization. Later milestone descriptions are directional, not complete implementation specifications.

## M0 — Project foundation

Goal: establish a minimal, installable, testable Python repository, without implementing any framework logic.

### Tasks

1. Inspect the existing repository, README, Git status and installed Python interpreters. Preserve user files and academic documents. Do not reinitialize Git if already initialized.
2. Create or reuse a local `.venv` using Python 3.12 if available. If unavailable, report installed versions and the blocker; do not install system software or silently alter the supported version.
3. Create `pyproject.toml` using a conventional lightweight build backend (setuptools is a suitable default), `src/` layout, package name `framework` (proposed), Python version declaration, and minimal development extras (`pytest`, `ruff`). No runtime dependencies yet unless explicitly justified and approved.
4. Create `src/framework/__init__.py` and a minimal smoke test in `tests/` that imports the installed package. Do not add placeholder agents, observers, database classes or fake runtime logic.
5. Create or carefully merge `.gitignore` for `.venv`, caches, build artifacts, `.env`, credentials and generated run artifacts. Never remove tracked user files automatically.
6. Update the existing README without deleting valuable content. Explain project purpose, current scope, setup and verification commands for Windows PowerShell, and link to the Markdown documentation. Use actual existing filenames for academic artifacts if referencing them.
7. Install the project in editable mode in `.venv`, run tests and lint/format checks, fix issues within scope and report actual outputs. Update the status section below. No push or commit without user permission.

### Acceptance criteria

- Existing source documents, presentation and user content are preserved.
- A fresh Python 3.12 environment can install the package using documented commands; package imports successfully.
- `python -m pytest` passes at least one meaningful import smoke test against the installed package.
- `python -m ruff check .` and `python -m ruff format --check .` pass for the introduced Python files (report unrelated existing failures separately).
- No secrets, environment files with credentials, virtual environments or generated caches are committed.
- No actual AI agents, database, observers, execution engine, model API calls or test-generation functionality introduced. GUI implementation, ML training and model dependencies are also outside M0.
- Agent provides changed-file summary, command results, blockers and recommended next action. Do not claim successful checks if not executed.

Suggested verification on Windows (from repo root; adapt to actual interpreter path only if documented):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

### M0 status

- [x] Repository inspection and environment setup
- [x] Packaging and development tools
- [x] Smoke test and verification
- [x] README and ignore rules
- [x] Human review and milestone approval

Record actual results here as work progresses. Do not mark items complete without evidence.

### M0 verification results (Python 3.12.10)

- Virtual environment created with Python 3.12.10
- Package installed in editable mode with dev dependencies (pytest, ruff)
- Package imports successfully (`framework.__version__ == "0.1.0"`)
- Pytest: 1 smoke test passed
- Ruff linting: all checks passed
- Ruff formatting: all files formatted
- Git ignore rules verified (excludes .venv, caches, build artifacts, credentials, generated artifacts)
- No personal information, placeholder metadata, or unapproved license declarations in source
- Academic PDF and PPTX preserved in docs/

## M1 — Core data contracts

### M1.1 — Requirement and Behavior Data Models

**Status: Implemented, verified and approved.**

#### Scope implemented

Three Pydantic v2 models in `src/framework/models/requirements.py`:

1. **Requirement** — `id: str`, `text: str`
2. **BehavioralUnit** — `id: str`, `requirement_id: str`, `description: str`, `condition: str | None = None`
3. **ValidationTarget** — `id: str`, `behavioral_unit_id: str`, `description: str`

#### Validation rules enforced

- All required fields must be present (missing fields raise `ValidationError`)
- Required string fields reject empty and whitespace-only values
- Incorrect field types raise `ValidationError` without silent conversion (strict mode)
- Unexpected fields raise `ValidationError` (`extra="forbid"`)
- Optional `condition` accepts `None` or non-blank string; rejects empty/whitespace-only
- Caller-supplied identifiers and text are preserved exactly; no automatic trimming, normalization, or rewriting
- No cross-object reference existence checks or global uniqueness checks (deferred to wider context)

#### JSON serialization

- All models support `model_dump_json()` / `model_validate_json()` round trips
- All models support `model_dump()` / `model_validate()` round trips

#### Package structure

```
src/framework/
    __init__.py
    models/
        __init__.py
        requirements.py

tests/
    test_smoke.py
    test_requirements.py
```

#### Dependencies introduced

- `pydantic>=2.0` added to `pyproject.toml` runtime dependencies

#### Verification commands and results (Python 3.12.10)

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

- **Editable install**: Success — package installed with Pydantic 2.14.4 and dev dependencies
- **Pytest**: 89 tests passed (88 new + 1 existing smoke test), 0 failed
- **Ruff linting**: All checks passed
- **Ruff formatting**: All 11 files formatted

#### Test coverage summary

| Model / Area | Tests |
|--------------|-------|
| Requirement | 20 tests (construction, exact preservation, missing fields, empty/whitespace, wrong types, invalid types including bytes/None, unexpected fields, JSON round trips) |
| BehavioralUnit | 28 tests (construction with/without condition, exact preservation, missing fields, empty/whitespace, wrong types, invalid types including bytes/None, unexpected fields, condition validation, JSON round trips) |
| ValidationTarget | 20 tests (construction, exact preservation, missing fields, empty/whitespace, wrong types, invalid types including bytes/None, unexpected fields, JSON round trips) |
| Cross-model integration | 2 tests (combined creation, combined JSON round trips) |
| Assignment validation | 6 tests (invalid type and empty string rejection on assignment for all three models) |
| Smoke test | 1 test (package import and version) |
| **Total** | **89 tests passed** |

#### Assumptions and implementation decisions

- Used Pydantic v2 `ConfigDict` with `extra="forbid"`, `strict=True`, `validate_assignment=True`
- Used `@field_validator(mode="before")` for empty/whitespace rejection on required fields
- Used separate validator for optional `condition` field to allow `None` but reject blank strings
- No base class or shared validation mixin — each model validates independently for clarity
- Identifiers are opaque caller-supplied strings; no UUID enforcement or generation
- Cross-reference integrity (e.g., `BehavioralUnit.requirement_id` pointing to existing `Requirement`) is not validated at model level; requires repository context (deferred)
- `strict=True` ensures bytes, integers, `None` for required fields, and whitespace-only bytes are rejected rather than silently converted

#### Remaining issues

- None identified. All verification checks pass.

#### Next step

M1.1 completed and approved. M2.1 is authorized for implementation.

## M2.1 — Initial Requirements Manager GUI

### Scope

Create a working desktop application using PySide6 with:
- A main application window with sidebar navigation
- A dark navy sidebar (#192840) with blue accent for selected items (#2B5388)
- A light main content area (#F5F7FB) with white content panels (#FFFFFF)
- A requirements management page with:
  - Multiline text input for a new natural-language requirement
  - Compact Add Requirement button (right-aligned below input)
  - Requirements list with live count, taking most vertical space
  - Clear ID/text separation (REQ-0001  —  text)
  - Word wrapping for long/multiline requirements
- Clear feedback for invalid/blank input and successful additions

Reuse the existing `Requirement` Pydantic model. Generate unique requirement identifiers using a simple mechanism suitable for the current in-memory implementation. Trim leading/trailing whitespace at the application input boundary; preserve internal whitespace, wording, punctuation and capitalization. Successfully added requirements immediately appear in the list. Clear the input after successful addition. For this step, store requirements in memory only. Persistent database storage will be introduced in M2.2. Keep requirement collection and management logic separate from GUI widgets so it can be independently tested and extended later. Provide a simple application entry point so the application can be launched with `python -m framework`.

### GUI design guidelines

- Use conventional PySide6 widgets and layouts
- Create a clean, modern and consistent appearance
- Support reasonable window resizing
- Keep the interface focused on requirements management
- Do not create nonfunctional navigation tabs or placeholder pages for future components
- Do not display fake AI analysis or consistency results
- The GUI should provide real functionality, not merely a visual mockup
- MainWindow provides application shell and navigation; individual functional pages implemented in separate modules (e.g., RequirementsPage)

### Acceptance criteria

- PySide6 added to runtime dependencies in `pyproject.toml`
- Application launches with `python -m framework`
- Main window displays with sidebar navigation and Requirements page
- Multiline text input accepts natural-language requirements
- Add Requirement button adds valid requirements to the list
- Blank/whitespace-only input is rejected with clear feedback
- Each requirement shows its identifier and original text clearly separated
- Requirements persist in memory during the session
- Requirement management logic is separate from GUI widgets
- All existing tests pass
- New unit tests for requirement management logic pass
- Ruff linting and formatting checks pass

### M2.1 status

- [x] Add PySide6 to runtime dependencies
- [x] Create requirement management logic (separate from GUI)
- [x] Create unit tests for requirement management logic
- [x] Create MainWindow with sidebar navigation and QStackedWidget
- [x] Create RequirementsPage as separate module
- [x] Create application entry point
- [x] Run verification (install, tests, lint, format, startup)
- [x] Update roadmap with actual results
- [x] Improve application layout with dark sidebar and light content area
- [x] Improve Requirements page with compact input, expanded list, clear ID/text separation
- [x] Fix requirement manager correctness (TypeError for non-strings, failed additions don't consume IDs)
- [x] Update documentation consistency
- [x] Human review and milestone approval

### M2.1 verification results (Python 3.12.10)

- **Editable install**: Success — package installed with PySide6 6.12.0, Pydantic 2.14.4 and dev dependencies
- **Pytest**: 100 tests passed (11 new for RequirementManager + 89 existing), 0 failed
- **Ruff linting**: All checks passed
- **Ruff formatting**: All 15 files formatted
- **Application startup**: Entry point module loads successfully; GUI launches with sidebar navigation and Requirements page
- **Git status**: Clean working tree with only M2.1 changes

#### Test coverage summary for new functionality

| Area | Tests |
|------|-------|
| RequirementManager | 11 tests (valid addition, text trimming, blank rejection, non-string rejection, failed additions don't consume IDs, distinct IDs, retrieval, lookup by ID, clear, len/bool, copy semantics) |
| **Total new tests** | **11 tests passed** |
| **All tests (including existing)** | **100 tests passed** |

#### Files created

- `src/framework/requirements_manager.py` — Core requirement management logic (independent of GUI)
- `src/framework/gui/main_window.py` — Main application window with PySide6 sidebar navigation
- `src/framework/gui/requirements_page.py` — Requirements page widget
- `src/framework/__main__.py` — Application entry point (`python -m framework`)
- `tests/test_requirements_manager.py` — Unit tests for RequirementManager

#### Files modified

- `pyproject.toml` — Added PySide6>=6.7 to runtime dependencies
- `docs/ROADMAP.md` — Updated milestone order, M2.1 details, and research references
- `docs/DECISIONS.md` — Updated ADRs for incremental development, added GUI design direction
- `.github/copilot-instructions.md` — Updated current focus to M2.1

## M2.2 — Project Management and Persistent Requirement Storage

### Scope

Transform the application from an in-memory Requirements Manager into a project-based desktop application with persistent, isolated requirement storage.

At the end of this milestone, a user should be able to:

- Create a new framework project with name, location, and optional source code directory
- Open an existing project
- View and reopen recently accessed projects
- Add requirements to a specific project
- Close and reopen the application without losing requirements
- Switch between projects without mixing their data
- Update the associated source code directory after project creation

### Implementation

**Project Model** (`src/framework/models/project.py`):
- `Project` dataclass with stable UUID, name, project directory, optional source code directory, timestamps
- JSON serialization for database storage

**SQLite Storage** (`src/framework/storage.py`):
- Per-project SQLite database (`project.db`) in project directory
- Schema: `schema_info`, `project_metadata`, `requirements` tables
- Parameterized queries, transactions, foreign keys enabled
- Project isolation: each project has its own database file
- Error handling with custom exceptions (`ProjectNotFoundError`, `ProjectExistsError`, `DatabaseError`)

**RequirementManager Adaptation** (`src/framework/requirements_manager.py`):
- Now uses `ProjectStorage` for persistence instead of in-memory list
- Preserves existing validation behavior (trimming, type checking, ID generation)
- `clear()` raises `NotImplementedError` to prevent accidental data loss
- Requirement IDs continue correctly across application restarts

**Welcome Screen** (`src/framework/gui/welcome_screen.py`):
- Create New Project dialog with project name, location, optional source code directory
- Open Existing Project with directory validation
- Recent Projects list with double-click to open, remove option
- Persisted via QSettings across application restarts
- Graceful handling of missing/moved projects

**MainWindow Updates** (`src/framework/gui/main_window.py`):
- Shows welcome screen on startup
- Displays active project name and source code directory in sidebar
- "Change Source Directory" and "Close Project" actions
- Requirements page shows only current project's requirements
- Clean project switching without stale data

### Acceptance Criteria

- [x] Application launches with welcome screen
- [x] Create new project with validation (name required, no overwrite, optional source dir)
- [x] Open existing project validates framework project database
- [x] Recent projects persist across restarts via QSettings
- [x] Requirements persist in project database immediately on addition
- [x] Requirement IDs (REQ-0001, REQ-0002...) continue correctly after reopen
- [x] Different projects have isolated requirement storage (same IDs allowed)
- [x] Source code directory can be set/updated after project creation
- [x] Clear error messages for invalid paths, existing databases, missing projects
- [x] All existing tests pass, new tests for persistence and isolation

### M2.2 verification results (Python 3.12.10)

- **Editable install**: Success — package installed with PySide6-Essentials 6.12.0, Pydantic 2.14.4 and dev dependencies
- **Pytest**: 174 tests passed (18 GUI integration + 54 Storage + 13 RequirementManager persistent + 89 existing), 0 failed
- **Ruff linting**: All checks passed
- **Ruff formatting**: All 24 files formatted
- **pip check**: No broken requirements
- **Application startup**: Entry point module loads successfully; GUI launches with welcome screen
- **Manual acceptance tests**: 11/11 passed (project creation, opening, recent projects, requirement CRUD, source directory management, project switching, error handling, ID format validation, database protection, persistence across restarts, GUI state transitions)

#### Test coverage summary for new functionality

| Area | Tests |
|------|-------|
| ProjectStorage | 54 tests (initialization, open, CRUD, isolation, metadata, errors, ID format validation) |
| RequirementManager (persistent) | 13 tests (add, validation, persistence, reopen, ID continuation, isolation) |
| GUI Integration | 18 tests (MainWindow, Sidebar, CreateProjectDialog, recent projects, failure scenarios) |
| **Total new tests** | **85 tests passed** |
| **All tests (including existing)** | **174 tests passed** |

#### Files created

- `src/framework/models/project.py` — Project data model with UUID, timestamps, serialization
- `src/framework/storage.py` — SQLite-based persistent storage with schema and error handling
- `src/framework/gui/welcome_screen.py` — Welcome screen with project creation, opening, recent projects
- `src/framework/gui/sidebar.py` — Dedicated Sidebar widget with navigation and project state
- `src/framework/gui/styles.py` — Centralized shared GUI styling
- `src/framework/gui/create_project_dialog.py` — Create Project Dialog with validation
- `tests/test_storage.py` — Unit tests for ProjectStorage
- `tests/test_gui_integration.py` — GUI integration tests for MainWindow, Sidebar, CreateProjectDialog

#### Files modified

- `src/framework/models/__init__.py` — Export Project model
- `src/framework/models/requirements.py` — Added `created_at` field to Requirement
- `src/framework/requirements_manager.py` — Adapted for persistent storage backend
- `src/framework/gui/main_window.py` — Added welcome screen, project workspace, recent projects; owns Sidebar
- `src/framework/__main__.py` — Simplified entry point
- `docs/ROADMAP.md` — Added M2.2 details
- `docs/DECISIONS.md` — Updated with storage decisions
- `.github/copilot-instructions.md` — Updated current focus and modularity principles

### M2.2 status

- [x] Project Model implementation
- [x] SQLite Storage implementation
- [x] RequirementManager adaptation for persistence
- [x] Welcome Screen implementation
- [x] MainWindow updates (welcome screen, project workspace, recent projects)
- [x] Sidebar widget implementation
- [x] Create Project Dialog with validation
- [x] Shared GUI styling (styles.py)
- [x] Canonical requirement ID validation (REQ-XXXX format)
- [x] Automated test suite (174 tests passing)
- [x] Manual acceptance tests (11/11 passing)
- [x] Ruff linting and formatting checks passing
- [x] pip check passing
- [x] Human review and milestone approval

## M2.3 — Deterministic Requirement Consistency Analysis and GUI Foundation

**Status: implemented, verified and approved.**

### Scope implemented

**Requirement Consistency Agent** (`src/framework/consistency.py`):
- Conservative normalization for exact duplicate comparison:
  - Normalize CRLF and CR line endings to LF
  - Trim leading and trailing whitespace
  - Preserve capitalization, punctuation, numerical values, operators, negation, and internal whitespace
- Exact duplicate detection via deterministic normalized string comparison
- Structured analysis result types:
  - `AnalysisResultType.DUPLICATE` — exact duplicate found
  - `AnalysisResultType.NO_EXACT_DUPLICATE` — no exact duplicate (semantic analysis not yet enabled)
- `AnalysisResult` dataclass with result type, analysis scope, matching requirements, and explanation
- `MatchingRequirement` dataclass with requirement ID and original text
- No ML dependencies, embeddings, or semantic analysis at this stage

**GUI Integration** (modularized):
- `src/framework/gui/analysis_worker.py` — `AnalysisWorker` for background analysis
- `src/framework/gui/analysis_widgets.py` — `ResultPanel` and `LoadingIndicator` widgets
- `src/framework/gui/requirements_page.py` — Coordinates submission workflow and requirements list
- Asynchronous analysis workflow using Qt QThread and worker pattern
- Genuine animated circular indeterminate loading indicator with "Analyzing requirement..." text
- Result panel with color-coded feedback:
  - Yellow/amber DUPLICATE heading with matching requirement IDs and text
  - Green "Requirement Added" confirmation for NO_EXACT_DUPLICATE
  - Red error display for analysis/persistence failures
  - Amber warning for successful save with failed display refresh
- Edit and Discard actions for duplicate results:
  - Edit restores submitted text to input for modification and re-analysis
  - Discard clears pending submission without modifying stored requirements
- Prevention of overlapping submissions during active analysis
- Safe thread lifecycle management with cleanup on widget close and application shutdown
- Project closure/switching prevented during active analysis
- All Qt widget updates on GUI thread via signals
- HTML escaping for user-provided requirement text in rich-text labels

**Tests**:
- `tests/test_consistency.py` — 26 focused tests covering:
  - Normalization (CRLF/CR/LF, whitespace trimming, preservation of case/punctuation/numbers/negation/operators)
  - Exact duplicate detection (identical text, whitespace differences, line ending differences, case sensitivity, negation, wording differences, multiple matches, empty repository)
  - Analysis result structure (DUPLICATE and NO_EXACT_DUPLICATE)
  - Project isolation
  - Successful persistence after no-match
- `tests/test_gui_integration.py` — Updated integration tests for async workflow:
  - Failed persistence preserves input with inline error feedback
  - Successful save with failed refresh shows warning (not "Analysis Failed")
  - Project closure/switching prevented during analysis
  - Application shutdown prevented during analysis

### Acceptance criteria

- [x] Conservative normalization implemented per specification
- [x] Exact duplicate detection with deterministic comparison
- [x] DUPLICATE result shows matching requirement IDs and original text
- [x] NO_EXACT_DUPLICATE result confirms addition with semantic-check disclaimer
- [x] Duplicate rejection does not consume requirement ID
- [x] Successful persistence after NO_EXACT_DUPLICATE
- [x] Asynchronous analysis with genuine animated loading indicator
- [x] Edit action preserves and focuses submitted text for re-analysis
- [x] Discard action clears pending submission
- [x] Overlapping submissions prevented during analysis
- [x] Analysis failures reported without losing input
- [x] Database retrieval failures handled gracefully
- [x] Successful save with failed refresh shows appropriate warning (not "Analysis Failed")
- [x] Requirement text displayed literally (HTML-escaped)
- [x] Project closure/switching prevented during active analysis
- [x] Safe application shutdown during analysis
- [x] All new tests pass (26 consistency + updated integration tests)
- [x] All existing tests pass (205 total)
- [x] Ruff linting and formatting checks pass
- [x] pip check passes

### M2.3 verification results (Python 3.12.10)

- **Editable install**: Success — package installed with PySide6-Essentials 6.12.0, Pydantic 2.14.4 and dev dependencies
- **Pytest**: 205 tests passed, 0 failed
- **Ruff linting**: All checks passed
- **Ruff formatting**: All files formatted
- **pip check**: No broken requirements
- **Application startup**: Entry point module loads successfully; GUI launches with welcome screen

#### Test coverage summary for new functionality

| Area | Tests |
|------|-------|
| Normalization | 10 tests (line endings, whitespace, case, punctuation, numbers, negation, operators, type rejection) |
| Exact Duplicate Detection | 9 tests (identical, whitespace, line endings, case, negation, wording, multiple matches, empty repo, no match) |
| Analysis Result Structure | 4 tests (DUPLICATE, NO_EXACT_DUPLICATE, empty repo, type rejection) |
| Project Isolation | 1 test |
| Successful Persistence | 1 test |
| GUI Integration (updated) | 5 tests (failed persistence, failed refresh, duplicate rejection ID, active analysis prevention, HTML duplicate escaping) |
| **Total new/updated tests** | **31 tests passed** |
| **All tests (including existing)** | **205 passed, 0 failed** |

#### Files created

- `src/framework/consistency.py` — Requirement Consistency Agent analysis module
- `src/framework/gui/analysis_worker.py` — AnalysisWorker for background analysis
- `src/framework/gui/analysis_widgets.py` — ResultPanel and LoadingIndicator widgets
- `tests/test_consistency.py` — Unit tests for consistency analysis

#### Files modified

- `src/framework/gui/requirements_page.py` — Modularized, coordinates workflow with new components
- `src/framework/gui/main_window.py` — Prevents project closure/switching and app shutdown during analysis
- `src/framework/gui/styles.py` — Scoped CONTENT_PANEL_STYLE to panel widgets (fixes label borders)
- `tests/test_gui_integration.py` — Fixed and strengthened integration tests (5 new regression tests)
- `tests/test_consistency.py` — Removed empty test_duplicate_does_not_consume_id
- `docs/ROADMAP.md` — Updated M2.3 details
- `docs/DECISIONS.md` — Updated with M2.3 decisions

### M2.3 status

- [x] Requirement Consistency Agent analysis module
- [x] Conservative normalization and exact duplicate detection
- [x] Structured analysis result types
- [x] GUI integration with async workflow (modularized)
- [x] Genuine animated loading indicator
- [x] Result presentation with proper failure type distinction
- [x] Edit and Discard actions for duplicates
- [x] Overlapping submission prevention
- [x] Thread lifecycle management (widget close, app shutdown, project switching)
- [x] HTML escaping for user-provided text
- [x] Focused test suite (26 consistency + 5 new integration tests)
- [x] All 205 tests passing
- [x] Ruff linting and formatting checks passing
- [x] pip check passing
- [x] Human review and milestone approval

### M2.4 — Local AI and Optimized Semantic Analysis (Semantic Prototype Completed)

**Status: implemented, verified and approved (semantic prototype).**

### Scope implemented

**Embedding Service** (`src/framework/embedding.py`):
- Lazy-loading `sentence-transformers/all-MiniLM-L6-v2` with pinned revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- CPU inference with local-files-only loading (offline inference supported; model download during setup requires internet)
- Single and batch encoding with validation (dimension 384, unit-length normalization, float32)
- Model reuse across calls; explicit unload for testing

**NLI Service** (`src/framework/nli.py`):
- Lazy-loading `cross-encoder/nli-deberta-v3-small` with pinned revision `fa2804872c3b4bd748f38c0185cc85775361e735`
- CPU inference with local-files-only loading (offline inference supported; model download during setup requires internet)
- Explicit softmax applied once to raw logits (deferred: raw-logit enforcement not independently verified)
- Dynamic label mapping from model config (`id2label`); fails if mapping unavailable
- Token limit validation (512 tokens); rejects oversized inputs
- Batched inference with configurable batch size (16)
- Single and batch prediction with full validation

**Embedding Index** (`src/framework/embedding_index.py`):
- In-memory float32 embedding matrix with explicit row-to-requirement-ID mapping
- Builds from persistent storage; validates preprocessing version compatibility
- Matrix-vector multiplication for cosine similarity ranking
- Deterministic tie-breaking by requirement ID
- Coverage tracking (repository size, evaluated, skipped)

**Embedding Cache** (`src/framework/embedding_cache.py`):
- Persistent SQLite embedding cache with model/revision/preprocessing version tracking
- Atomic requirement + embedding persistence via `RequirementManager.add_requirement_with_embedding()`
- Cache invalidation on requirement changes; rebuild on project open

**Semantic Consistency Analysis** (`src/framework/consistency.py`):
- Bidirectional NLI classification with directional argmax:
  - E/E (entailment both directions) → DUPLICATE
  - C/C (contradiction both directions) → CONFLICT
  - N/N (neutral both directions) → COMPATIBLE
  - All mixed combinations → UNCERTAIN
- `analyze_requirement_semantic()` with pre-ranked candidates from `EmbeddingIndex`
- Batched NLI inference using `predict_nli_batch()` for both directions
- Findings sorted by blocking priority (CONFLICT > DUPLICATE > UNCERTAIN > COMPATIBLE)
- Coverage reporting: repository_size, evaluated, skipped
- Admission recommendation: NO_BLOCKING_FINDINGS or REVIEW_REQUIRED

**GUI Integration** (`src/framework/gui/requirements_page.py`, `analysis_worker.py`, `analysis_widgets.py`):
- Full semantic analysis workflow integrated into existing async Qt worker pattern
- Approval guards: successful analysis, NO_BLOCKING_FINDINGS, text unchanged, no active analysis, embedding available
- Embedding reuse: approval reuses embedding from analysis result (no re-encoding)
- Atomic persistence: requirement + embedding saved in single transaction
- Result panel displays grouped findings (CONFLICT red, DUPLICATE amber, UNCERTAIN gray, COMPATIBLE green)
- Edit/Discard actions for all blocking findings
- Coverage and scope disclosure in result explanations

**Tests**:
- `tests/test_consistency_semantic.py` — 13 tests covering:
  - Exact duplicate detection before semantic analysis
  - All four directional argmax classification rules (E/E, C/C, N/N, mixed)
  - Multiple findings sorted by priority
  - Similarity threshold filtering
  - Empty repository and no candidates above threshold
  - Both directional NLI scores preserved in findings
  - Coverage reporting (repository_size, evaluated, skipped)
- `tests/test_embedding.py` — 25 tests for embedding service validation and mocked encoding
- `tests/test_nli.py` — 24 tests for NLI service validation and mocked prediction
- `tests/test_embedding_index.py` — 18 tests for matrix building, ranking, validation
- `tests/test_embedding_cache.py` — 12 tests for cache persistence and invalidation
- `tests/test_gui_integration.py` — Updated integration tests:
  - Approval uses embedding from analysis result (no re-encoding)
  - Approval guard rejects exact duplicate
  - Approval guard rejects blocking findings
  - Approval guard rejects modified text
  - Approval guard rejects missing embedding
  - Successful save with failed refresh shows warning

### Historical Limitations of the Semantic Prototype (Before M2.4.5)

1. **Experimental retrieval threshold**: The similarity threshold of 0.5 is an experimental configuration value, not a production guarantee. Retrieval recall for labeled duplicate/conflict pairs has not been independently validated.

2. **Imperfect NLI classification**: The `cross-encoder/nli-deberta-v3-small` model struggles with:
   - Independent compatible obligations (often classified as UNCERTAIN)
   - Numerical/conditional contradictions (may miss T < 100ms vs T > 200ms conflicts)
   - Scope and unit extraction (not yet integrated)

3. **Numerical/technical entity analysis not integrated**: Targeted deterministic constraint and scope checks (Section 6 of REQUIREMENT_CONSISTENCY_AGENT.md) are designed but not yet implemented. The current prototype relies solely on bidirectional NLI.

4. **No fine-tuning or custom models**: Uses pretrained models only. Fine-tuning investigation deferred to M2.6 pending evaluation results.

5. **Offline inference supported**: Model download during setup requires internet; inference uses local-files-only loading. Independent verification with networking disconnected has not been performed.

6. **Raw-logit enforcement deferred**: Explicit softmax applied once to raw logits is implemented but not independently verified; recorded as deferred.

7. **Compatible findings collapsed**: COMPATIBLE findings are grouped and summarized in the result panel; individual findings are not expanded by default. Coverage (repository_size, evaluated, skipped) is visibly disclosed in result explanations.

### Acceptance criteria

- [x] Embedding service with lazy loading, validation, and model reuse
- [x] NLI service with bidirectional inference, explicit softmax, dynamic label mapping
- [x] Embedding index with matrix-vector similarity ranking and coverage tracking
- [x] Embedding cache with persistent storage and atomic requirement+embedding persistence
- [x] Bidirectional NLI classification with directional argmax (E/E, C/C, N/N, mixed)
- [x] Batched NLI inference for both directions
- [x] Findings sorted by blocking priority with coverage reporting
- [x] Admission recommendation (NO_BLOCKING_FINDINGS / REVIEW_REQUIRED)
- [x] GUI integration with approval guards and embedding reuse
- [x] Atomic persistence of requirement + embedding
- [x] Result panel with grouped findings by relationship type
- [x] All new semantic analysis and integration tests pass
- [x] All existing tests pass
- [x] Ruff linting and formatting checks pass
- [x] pip check passes

### M2.4 verification results (Python 3.12.10)

- **Editable install**: Success — package installed with PySide6-Essentials 6.12.1, Pydantic 2.14.4, sentence-transformers 6.3.0, NumPy 2.5.5 and dev dependencies (pytest 9.2.0, Ruff 0.17.6)
- **Pytest**: 447 software tests passed, 0 failed (these are framework correctness tests, distinct from semantic classification accuracy evaluation)
- **Ruff linting**: All checks passed
- **Ruff formatting**: All files formatted
- **pip check**: No broken requirements
- **Application startup**: Entry point module loads successfully; GUI launches with welcome screen
- **Manual acceptance tests**: Semantic analysis workflow verified end-to-end

#### Files created

- `src/framework/embedding.py` — Embedding model service
- `src/framework/nli.py` — NLI model service
- `src/framework/embedding_index.py` — In-memory embedding matrix and similarity ranking
- `src/framework/embedding_cache.py` — Persistent embedding cache with atomic persistence
- `tests/test_consistency_semantic.py` — Semantic analysis tests
- `tests/test_embedding.py` — Embedding service tests
- `tests/test_nli.py` — NLI service tests
- `tests/test_embedding_index.py` — Embedding index tests
- `tests/test_embedding_cache.py` — Embedding cache tests

#### Files modified

- `src/framework/consistency.py` — Added semantic analysis functions and data classes
- `src/framework/requirements_manager.py` — Added `add_requirement_with_embedding()` for atomic persistence
- `src/framework/gui/requirements_page.py` — Integrated semantic analysis workflow and approval guards
- `src/framework/gui/analysis_worker.py` — Updated worker for semantic analysis
- `src/framework/gui/analysis_widgets.py` — Updated result panel for grouped findings
- `src/framework/storage.py` — Added embedding persistence methods
- `docs/ROADMAP.md` — Updated with M2.4 semantic prototype details
- `docs/DECISIONS.md` — Updated with M2.4 implementation decisions

## Revised milestone order

The project developers have decided to change the development order from horizontal infrastructure-first development to incremental, feature-oriented development following the actual data flow of the application.

- M0 — Project foundation (completed)
- M1 — Initial data contracts (completed with the reduced scope of the existing M1.1 implementation)
- M2 — Requirement Consistency Agent and initial GUI
- M3 — Test Understanding Agent
- M4 — Structured Test Specification
- M5 — Test generation, validation and approval
- M6 — Execution Engine and observers
- M7 — Evidence aggregation and runtime validation
- M8 — Reporting and complete application integration
- M9 — Research evaluation, optimization and distribution

### M2 — Requirement Consistency Agent and initial GUI

Divided into the following steps:

- M2.1 — Initial desktop GUI and requirement input (completed)
- M2.2 — Persistent requirement repository and project management (completed)
- M2.3 — Deterministic Requirement Consistency Analysis and GUI Foundation (completed)
- M2.4 — Local AI and Optimized Semantic Analysis
- M2.5 — Complete Requirement Resolution Workflow (implemented, verified and approved)
- M2.6 — Academic Evaluation and Optimization

#### M2.4 development stages

- [x] M2.4.1 — Preliminary experiments with local embedding and NLI models.
- [x] M2.4.2 — Matrix-based semantic similarity, persistent embeddings and candidate selection.
- [x] M2.4.3 — Bidirectional NLI analysis and deterministic decision engine.
- [x] M2.4.4 — Integration of semantic analysis into the asynchronous application workflow.
- [x] M2.4.5 — Hybrid Analysis: numerical constraint extraction, unit normalization, interval/scope analysis, technical entity analysis, hybrid decision precedence and GUI integration.

M2.4.1–M2.4.5 constitute the completed M2.4 milestone.

### M2.5 — Complete Requirement Resolution Workflow

**Status: Implemented, verified and approved.**

#### Scope implemented

1. **Atomic requirement and embedding deletion** — `RequirementManager.delete_requirement(requirement_id)` removes both the requirement row and its associated embedding in a single SQLite transaction. If the requirement does not exist, the operation is a no-op (idempotent). The embedding cache is invalidated and rebuilt on next access.

2. **Persistent requirement ID allocation** — Requirement IDs (REQ-XXXX) are allocated sequentially and never reused. Deleted IDs remain consumed; the next requirement receives the next available number. This ensures stable traceability and prevents ID collision across project lifetime. The sequence counter is stored as a `req_sequence` key in the existing `project_metadata` table without increasing the database schema version.

3. **Backward compatibility with existing project databases** — The deletion feature works with databases created before M2.5. No schema migration is required; the existing `requirements` and `requirement_embeddings` tables support the operation natively. The `req_sequence` key is initialized on first use.

4. **GUI deletion with confirmation** — The requirements list panel includes a single Delete button for the currently selected requirement. Clicking it opens a modal confirmation dialog showing the requirement ID and text. Only explicit confirmation triggers deletion. The list refreshes automatically after deletion.

5. **Lazy embedding index reconstruction without re-encoding** — After deletion, the `EmbeddingCacheManager` marks the cache as stale. On next analysis, the index is rebuilt by loading only the remaining valid embeddings from the database. When all remaining cached embeddings are valid (matching model/revision/preprocessing version), no additional inference is required — only O(n) database loads for n remaining requirements.

6. **Analysis invalidation after deletion** — Any active analysis result is cleared when a requirement is deleted. The user must re-analyze the current input against the updated repository. This prevents stale findings from persisting.

7. **Safe plain-text rendering of analysis findings** — Fixed HTML entity rendering issue in `analysis_widgets.py`: finding text and explanations now display original unescaped characters (apostrophes, ampersands, angle brackets) instead of HTML entities like `&#x27;`, `&amp;`, `&lt;`, `&gt;`. User-provided text is never interpreted as HTML.

8. **833 passing automated tests** — All unit, integration, and GUI regression tests pass, including new tests for deletion workflow, ID allocation persistence, and HTML entity rendering. Ruff linting and formatting checks pass.

9. **Successful targeted manual GUI acceptance tests** — Manual verification of the complete deletion workflow: create project, add requirements, delete middle requirement, verify ID gap persists, verify lazy index rebuild, verify analysis invalidation.

#### Acceptance criteria

- [x] Atomic deletion of requirement and embedding in single transaction
- [x] Requirement IDs never reused (gap persists after deletion)
- [x] Works with pre-M2.5 project databases (no migration needed)
- [x] GUI delete button with confirmation dialog
- [x] Lazy embedding index rebuild without re-encoding when cached embeddings are valid
- [x] Analysis result cleared after deletion
- [x] Plain-text rendering of special characters in findings
- [x] All 833 tests pass, Ruff checks pass
- [x] Manual GUI acceptance tests successful

### M3 — Test Understanding Agent

### M4 — Structured Test Specification

### M5 — Test generation, validation and approval

### M6 — Execution Engine and observers

### M7 — Evidence aggregation and runtime validation

### M8 — Reporting and complete application integration

### M9 — Research evaluation, optimization and distribution

## Deferred research and product decisions

Before M2.4/M2.6, investigate suitable requirement datasets and pretrained NLI/embedding models, compare baseline approaches, assess compute and licensing, and decide with the user/advisors whether fine-tuning is warranted. If authorized, train and evaluate a specialized model with separate held-out data and integrate its inference behind a stable interface. No training requirement is assumed at M0.The Requirement Consistency Agent is designed to support local, offline inference after initial model acquisition. Exact model selection, algorithm parameters, model distribution and application packaging remain subject to experimental evaluation and approval. The offline policy for other AI-assisted framework components remains deferred. **PySide6-Essentials is the selected GUI toolkit. GUI development occurs alongside functional development.**

## First vertical slice (future target)

Requirement: When a controlled application receives invalid numeric input, it shall emit an error message and record an error log entry. Correct fixture emits both; faulty fixture omits the log entry while still emitting the message. Use independent process-output and filesystem/log observers. Begin with a manual structured specification to test runtime infrastructure; eventually produce it through the AI workflow. Missing log is FAIL only when the observation window and observer health establish absence; otherwise INCONCLUSIVE or ERROR as appropriate. This CLI example is illustrative; the final deliverable must include a desktop GUI.

## Milestone workflow

Inspect relevant documentation → implement only authorized scope → run tests → repair failures → independent review → user approves → commit when authorized. Update this roadmap with actual results and decisions; do not auto-advance milestones.

## Remaining non-blocking testing improvements

The following non-blocking testing improvements are deferred to future milestones:

- **Isolate QSettings before MainWindow construction**: Current tests patch QSettings after MainWindow instantiation. Future tests should use a fixture that provides isolated QSettings before MainWindow construction to ensure complete isolation from developer settings.

- **Strengthen MainWindow-level existing database protection regression test**: The current test `test_create_existing_project_preserves_database` verifies byte-for-byte database preservation when attempting to create an existing project via CreateProjectDialog. This could be strengthened by also testing the MainWindow's `_on_project_created` error handling path directly, and by testing edge cases such as concurrent access attempts.

- **Improve asynchronous analysis regression testing**: Replace timing-dependent waits with controlled worker synchronization and ensure modal dialogs are mocked throughout the relevant tests. Revisit this during M2.4 when integrating longer-running model inference.
