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

This project is currently under development as part of a Software Engineering Final Project at Braude College of Engineering.

## Documentation

- [Project Overview](docs/PROJECT_OVERVIEW.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Design Decisions](docs/DECISIONS.md)
- [Development Roadmap](docs/ROADMAP.md)

## Getting Started

### Prerequisites

- Python 3.12 or later
- Git

### Installation

Run the following commands from the project root using PowerShell:

```powershell
# Create a virtual environment
py -3.12 -m venv .venv

# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Install project and development dependencies
python -m pip install -e ".[dev]"
```

All dependencies are defined in `pyproject.toml` and installed automatically by pip.

If PowerShell blocks the activation script, run:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
```

Then retry the activation command.

### Running the Application

```powershell
python -m framework
```

### Running Tests

```powershell
python -m pytest
```

### Code Quality Checks

```powershell
python -m ruff check .
python -m ruff format --check .
```

The virtual environment is local to each developer and is excluded from version control.