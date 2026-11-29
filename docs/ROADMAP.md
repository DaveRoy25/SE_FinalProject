# Implementation roadmap

**Current milestone: M0 — Project foundation (completed).** Status: Python 3.12 development environment, packaging, testing infrastructure, and project documentation have been established, verified, and approved. The next milestone is M1 — Core data contracts, pending explicit authorization. Do not implement future milestones without explicit authorization. Later milestone descriptions are directional, not complete implementation specifications.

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

## Later milestones (high level)

| Milestone | Scope | Acceptance direction |
|---|---|---|
| M1 — Core data contracts | Define Pydantic models, schema versions, identifiers, references, approval and evidence contracts. | Valid specs accepted; invalid types/references/coverage rejected. |
| M2 — Execution foundation | Controlled fixture execution, observer lifecycle, process output and file observation, timeout/cleanup. | Runtime observations collected while controlled applications execute. |
| M3 — Evidence and validation | Correlation, checkpoints, deterministic rules, reports and verdict semantics. | Correct/faulty fixtures yield evidence-backed expected results; infrastructure failures distinguished. |
| M4 — LLM integration | Provider abstraction, structured output handling, mock provider, configuration, bounded errors; assess local/cloud inference options. | Provider-independent components and deterministic mock tests; optional real-provider smoke test. |
| M5 — Requirement intelligence | Requirement repository, Consistency Agent, Test Understanding Agent; investigate retrieval, NLI/fine-tuning feasibility, constraint analysis and static interface detection; specify and evaluate independent algorithms before implementation. | Conflicts surfaced and approved requirements yield valid specifications. |
| M6 — Test generation and approval | Specification-to-action/code generation with reusable mechanisms where feasible, deterministic/semantic validation, approval and planning. | Invalid/rejected/modified artifacts cannot execute without required validation and approval. |
| M7 — End-to-end prototype | Connect all stages with controlled fixtures and a minimal development CLI; define GUI-facing orchestration boundary. | Natural-language requirement produces traceable evidence-backed report. |
| M8 — Additional observers | Extend to logs, APIs, visual interfaces and other supported targets incrementally. | Multi-interface scenarios validated with explicit coverage limitations. |
| M9 — Desktop GUI, distribution and research evaluation | Installable desktop application, reference datasets, comparative evaluation, reproducibility, performance and final documentation. GUI work may start earlier after an authorized vertical slice. | GUI supports the complete supported workflow; distribution verified on target environment; empirical evaluation of correct/faulty systems and valid/invalid artifacts, including independent and AI-assisted baselines. |

## Deferred research and product decisions

Before M5, investigate suitable requirement datasets and pretrained NLI/embedding models, compare baseline approaches, assess compute and licensing, and decide with the user/advisors whether fine-tuning is warranted. If authorized, train and evaluate a specialized model with separate held-out data and integrate its inference behind a stable interface. No training requirement is assumed at M0. The exact algorithms, GUI toolkit, packaging format and offline policy are deferred. The final GUI is required even if the initial prototype uses a CLI.

## First vertical slice (future target)

Requirement: When a controlled application receives invalid numeric input, it shall emit an error message and record an error log entry. Correct fixture emits both; faulty fixture omits the log entry while still emitting the message. Use independent process-output and filesystem/log observers. Begin with a manual structured specification to test runtime infrastructure; eventually produce it through the AI workflow. Missing log is FAIL only when the observation window and observer health establish absence; otherwise INCONCLUSIVE or ERROR as appropriate. This CLI example is illustrative; the final deliverable must include a desktop GUI.

## Milestone workflow

Inspect relevant documentation → implement only authorized scope → run tests → repair failures → independent review → user approves → commit when authorized. Update this roadmap with actual results and decisions; do not auto-advance milestones.
