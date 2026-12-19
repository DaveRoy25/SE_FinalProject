# AI-Driven Framework for Requirement-Based Test Generation and Real-Time External Software Validation

This project explores an AI-driven approach for generating software tests from natural-language requirements and validating software behavior through externally observable interfaces.

The goal is to reduce the manual effort involved in software testing by combining artificial intelligence with software analysis, automated test generation, decision-making algorithms, and runtime validation mechanisms.

The framework is designed to support validation across various external interfaces, including graphical user interfaces, APIs, file systems, logs, process outputs, and other observable system interactions.

## Project Goals

- Analyze natural-language software requirements.
- Detect inconsistencies between software requirements.
- Identify expected software behaviors and validation targets.
- Detect external interfaces and select appropriate observation strategies.
- Automatically generate and validate software tests.
- Observe software behavior during execution.
- Compare observed behavior with expected requirements.
- Produce traceable, evidence-based validation results and reports.

## Project Status

This project is currently under development as part of a Software
Engineering Final Project at Braude College of Engineering.

The Requirement Consistency Agent and requirement management
workflow have been implemented and validated through milestone M2.5.

The next development stage is M3 — Test Understanding Agent.

### Implemented Features

- Desktop GUI using PySide6.
- Persistent project and requirement management using SQLite.
- Exact duplicate detection.
- Matrix-based semantic similarity using local embeddings.
- Bidirectional Natural Language Inference (NLI).
- Numerical consistency analysis and unit normalization.
- Technical entity consistency analysis.
- Hybrid rule-based and AI-driven consistency decisions.
- Persistent embedding caching and lazy index reconstruction.
- Requirement approval and deletion workflows.
- Persistent requirement identifiers.
- Dedicated setup command for downloading and verifying AI models.

### Validation Status

- 835 passing automated tests.
- Successful targeted manual GUI validation.
- Ruff linting and formatting checks passing.

## Documentation

- [Project Overview](docs/PROJECT_OVERVIEW.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Design Decisions](docs/DECISIONS.md)
- [Development Roadmap](docs/ROADMAP.md)

## Getting Started

### Prerequisites

- Python 3.12 (recommended and verified in development).
- Git.
- Internet connection for initial dependency installation and AI model downloads.

Run the following commands from the project root.

### Installation

#### Windows (PowerShell)

```powershell
# Create a virtual environment
py -3.12 -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

Then retry the activation command.

#### macOS (Terminal)

```bash
# Create a virtual environment
python3.12 -m venv .venv

# Activate the virtual environment
source .venv/bin/activate
```

#### Install Dependencies (Windows and macOS)

With the virtual environment activated, run:

```bash
python -m pip install -e ".[dev]"
```

All dependencies are defined in `pyproject.toml` and installed automatically by pip.

Each developer must create their own local virtual environment. The `.venv` directory is excluded from version control and must not be shared between computers or operating systems.

### Download AI Models

After installing the Python dependencies, run:

```bash
python -m framework.download_models
```
The initial model download requires approximately 700 MB of
network transfer. Additional disk space may be required for
Python dependencies and local caching.

This required initial setup step downloads and verifies the
pretrained models used by the Requirement Consistency Agent:

| Model | Purpose |
|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` | Requirement embeddings and semantic similarity |
| `cross-encoder/nli-deberta-v3-small` | Natural Language Inference (NLI) |

The setup command uses the model names and pinned revisions
configured by the framework.

The models are stored in the local Hugging Face cache and
are not included in the Git repository.

An internet connection is required for the initial download.
During normal application operation, the framework loads
the models from the local cache without initiating downloads.

Successful setup ends with:

```text
All required models are ready.
```

### Running the Application

```bash
python -m framework
```
### Troubleshooting

#### Embedding or NLI model could not be loaded from the local cache

Make sure the project's virtual environment is activated,
then run:

```bash
python -m framework.download_models
```

Ensure that an internet connection is available and wait
until the setup command completes successfully.

Restart the application after model setup has completed.

### Running Tests

```bash
python -m pytest
```

### Code Quality Checks

```bash
python -m ruff check .
python -m ruff format --check .
python -m pip check
```

## Platform Compatibility

- **Windows:** Verified through milestone M2.5 using Python 3.12,
  including automated tests and manual GUI validation.
- **macOS:** Installation, application startup and requirement
  consistency analysis successfully validated through manual testing.

The framework aims to keep core application logic platform-independent.
Future features involving screen capture, system automation, hardware
acceleration and application packaging may require platform-specific
implementations, permissions or dependencies.
