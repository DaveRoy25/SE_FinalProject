# Repository instructions for coding agents

This repository implements the capstone AI-Driven Framework for Requirement-Based Test Generation and Real-Time External Software Validation.

## Read before implementing

- `docs/PROJECT_OVERVIEW.md`: project purpose and scope.
- `docs/ARCHITECTURE.md`: component responsibilities and workflow.
- `docs/DECISIONS.md`: agreed principles, proposed defaults and deferred choices.
- `docs/ROADMAP.md`: current milestone, tasks and acceptance criteria.

The original Phase A project book in `docs/` is the academic baseline. These Markdown files record reviewed implementation guidance. If sources conflict or a decision is missing, report it rather than silently redefining the architecture. Read only relevant portions of large source artifacts to avoid unnecessary context use.

## Scope and workflow

- Implement only the explicitly authorized milestone/task. The roadmap is not authorization to implement everything.
- Inspect existing files and Git status before editing; preserve user changes, README content, academic PDF and presentation. Never overwrite unrelated work.
- Use the simplest maintainable solution. Do not introduce dependencies, infrastructure or architectural abstractions without a clear need; ask before major changes.
- Write meaningful tests, execute them, inspect failures and fix root causes. Do not weaken tests or fabricate results to obtain a pass. Report actual command results and remaining failures.
- Keep documentation aligned with actual changes. Update milestone status only with evidence. Summarize changed files, decisions, tests, blockers and next step. Do not commit, push or advance milestones without explicit permission.

## Non-negotiable architectural principles

- Approved requirements determine expected behavior. Source code helps discover how to exercise and observe the target; it must not silently override requirements.
- Preserve the Requirement Consistency Agent, Test Understanding Agent, structured test specification, generated test validation, explicit approval, execution planning, independent observers, evidence aggregation, runtime validation and reporting.
- Use validated versioned contracts and stable traceability IDs. Do not invent final schemas before their milestone.
- Generated tests exercise the target; the independent validation engine determines the verdict from trusted evidence. Never use generated test exit status alone as proof of requirement compliance.
- Invalid/rejected/unapproved tests must not execute. Changes to approved artifacts require revalidation and reapproval. Combine deterministic checks with semantic review; LLM self-review alone is insufficient.
- Collect evidence during execution; evaluate at runtime checkpoints. Separate PASS, FAIL, INCONCLUSIVE and ERROR. Do not treat absent evidence or observer failure as automatically proving a software defect.
- Keep LLM providers configurable and domain/runtime logic independent from vendor SDKs. Prefer deterministic validation where feasible; use mocks for ordinary tests. Do not make live API calls unless the task explicitly requires them.
- Generated code is untrusted. User approval and subprocesses are not security sandboxes. Use controlled fixtures until isolation is designed; restrict capabilities and secrets; do not execute arbitrary generated code on the host.

- The final product is an installable desktop GUI application. Keep core logic independent of UI technology; GUI development occurs alongside functional development. Use orchestration services as the UI boundary.
- Do not implement the framework as a collection of prompts or API wrappers. Build meaningful independently testable analysis, decision, execution and validation logic. Use AI selectively where it adds measurable value, and preserve deterministic alternatives where appropriate. Do not hide model dependence or claim unsupported academic contributions.
- Investigate specialized pretrained/local models and fine-tuning at the appropriate milestone; do not assume custom training, a particular dataset, model, toolkit or offline-only deployment is already approved. Separate training/evaluation from runtime inference and prevent data leakage. No ML dependencies, training or live inference in M0.

## Engineering conventions

Python with type hints, clear module boundaries, useful docstrings and explicit error handling. Use `pathlib` and platform-portable code where practical. Keep secrets outside the repository; never print or commit them. Use pytest and Ruff as configured by M0. Keep tests deterministic, isolated and independent from paid services. Distinguish framework tests from academic evaluation. Avoid destructive shell commands, global installs and unrelated configuration changes.

## Current focus

Read the current milestone in `docs/ROADMAP.md`. M0, M1.1, M2.1, M2.2 and M2.3 are completed and approved.

M2.4 — Local AI and Optimized Semantic Analysis is the next milestone, pending explicit implementation authorization.

Before implementing M2.4, review `docs/REQUIREMENT_CONSISTENCY_AGENT.md` for the proposed architecture, mathematical foundations, matrix-based candidate retrieval, bidirectional NLI analysis and offline execution requirements.

Model selection, similarity thresholds and classification rules must be based on experimental results rather than assumptions.

Do not introduce model dependencies into the main application before the preliminary experiments have been reviewed and approved.

Stop after satisfying the authorized milestone or subtask and report results for human review. Do not automatically advance to subsequent milestones.

## Coding style and simplicity

- Write clean, natural, readable Python code following conventional software engineering practices.
- Prefer simple implementations over unnecessarily sophisticated solutions.
- Avoid overengineering, premature abstractions and unnecessary design patterns.
- Use clear, concise variable, function and class names.
- Avoid comments that merely restate what the code already expresses.
- Use comments primarily to explain non-obvious logic, design decisions and algorithmic reasoning.
- Keep docstrings concise and useful. Avoid extensive documentation for trivial functions.
- Use type hints where appropriate.
- Avoid unnecessary boilerplate and excessive defensive programming.
- Maintain a consistent coding style across the repository, regardless of which AI agent implements a component.
- Write meaningful, readable tests without unnecessary duplication.
- Prefer code that the project developers can easily understand, explain, debug and maintain themselves.

Simplicity must not come at the expense of correctness, reliability, security or meaningful validation.

## Modularity principles

- Split modules according to responsibilities, not arbitrary line counts.
- Keep GUI, application logic, persistence, AI components and execution infrastructure appropriately separated.
- Prefer small, focused, readable modules.
- Centralize genuinely reusable functionality and styling.
- Do not introduce unnecessary abstractions or speculative infrastructure.
- Avoid large miscellaneous utility modules.
- Keep comments and docstrings concise.
- Prioritize meaningful tests over test quantity.
- Verify actual source changes against requested acceptance criteria before reporting completion.
- Large modules should be reviewed for mixed responsibilities and duplication, but must not be split solely because of their length.

## Cross-platform compatibility

- Maintain compatibility with Windows and macOS wherever practical.
- Prefer cross-platform Python libraries and `pathlib` for filesystem operations.
- Avoid hardcoded Windows paths, shell commands and operating-system-specific assumptions.
- Keep core application logic independent of the operating system.
- Do not require CUDA or NVIDIA hardware for core framework functionality.
- Support platform-appropriate hardware acceleration where applicable.
- Isolate platform-specific functionality behind common interfaces when necessary.
- Document platform-specific permissions, dependencies and limitations.
- Ensure tests use portable paths and isolated temporary directories.
- Do not introduce speculative platform abstraction layers before they are needed.
- Do not claim compatibility has been verified on an operating system unless it has actually been tested there.

## Code Quality and Validation

- Follow the existing Ruff configuration in pyproject.toml.
- After implementing changes, run `python -m ruff check --fix` and `python -m ruff format` on modified Python files before performing validation.
- Do not manually fix formatting or import ordering when Ruff can fix them automatically.
- Manually resolve only remaining lint violations that Ruff cannot safely fix.
- Do not disable lint rules, add unnecessary noqa comments, or use unsafe fixes to bypass errors.
- After corrections, run:
  - `python -m pytest`
  - `python -m ruff check .`
  - `python -m ruff format --check .`
  - `python -m pip check`
- Avoid modifying unrelated files.