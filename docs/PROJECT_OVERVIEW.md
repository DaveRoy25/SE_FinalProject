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
