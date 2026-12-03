# Implementation roadmap

**Current milestone: M2.2 — Project management and persistent requirement storage (implemented, verified and approved).** Status: M0, M1.1, M2.1 and M2.2 have been implemented, verified and approved. The desktop application includes a reusable main window, sidebar navigation, a dedicated Requirements page, a Welcome screen for project management, and persistent SQLite-based requirement storage per project. The next milestone is M2.3 — Syntactic comparison and duplicate detection, pending explicit authorization. Do not implement future milestones without explicit authorization. Later milestone descriptions are directional, not complete implementation specifications.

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

- M2.1 — Initial desktop GUI and requirement input
- M2.2 — Persistent requirement repository
- M2.3 — Syntactic comparison and duplicate detection
- M2.4 — Semantic similarity and contradiction detection
- M2.5 — Conflict resolution workflow
- M2.6 — Accuracy evaluation and investigation of specialized model fine-tuning

Research and model training may take place alongside implementation of the relevant components.

### M3 — Test Understanding Agent

### M4 — Structured Test Specification

### M5 — Test generation, validation and approval

### M6 — Execution Engine and observers

### M7 — Evidence aggregation and runtime validation

### M8 — Reporting and complete application integration

### M9 — Research evaluation, optimization and distribution

## Deferred research and product decisions

Before M2.4/M2.6, investigate suitable requirement datasets and pretrained NLI/embedding models, compare baseline approaches, assess compute and licensing, and decide with the user/advisors whether fine-tuning is warranted. If authorized, train and evaluate a specialized model with separate held-out data and integrate its inference behind a stable interface. No training requirement is assumed at M0. The exact algorithms, packaging format and offline policy are deferred. **PySide6-Essentials is the selected GUI toolkit. GUI development occurs alongside functional development.**

## First vertical slice (future target)

Requirement: When a controlled application receives invalid numeric input, it shall emit an error message and record an error log entry. Correct fixture emits both; faulty fixture omits the log entry while still emitting the message. Use independent process-output and filesystem/log observers. Begin with a manual structured specification to test runtime infrastructure; eventually produce it through the AI workflow. Missing log is FAIL only when the observation window and observer health establish absence; otherwise INCONCLUSIVE or ERROR as appropriate. This CLI example is illustrative; the final deliverable must include a desktop GUI.

## Milestone workflow

Inspect relevant documentation → implement only authorized scope → run tests → repair failures → independent review → user approves → commit when authorized. Update this roadmap with actual results and decisions; do not auto-advance milestones.

## Remaining non-blocking testing improvements

The following testing improvements are identified but do not block M2.2 approval:

- **Isolate QSettings before MainWindow construction**: Current tests patch QSettings after MainWindow instantiation. Future tests should use a fixture that provides isolated QSettings before MainWindow construction to ensure complete isolation from developer settings.

- **Strengthen MainWindow-level existing database protection regression test**: The current test `test_create_existing_project_preserves_database` verifies byte-for-byte database preservation when attempting to create an existing project via CreateProjectDialog. This could be strengthened by also testing the MainWindow's `_on_project_created` error handling path directly, and by testing edge cases such as concurrent access attempts.
