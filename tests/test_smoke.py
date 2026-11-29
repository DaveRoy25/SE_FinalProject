"""Smoke test to verify the package is importable and exposes a valid version."""

import framework


def test_package_imports_and_has_version():
    """Verify the framework package can be imported and has a valid version."""
    assert hasattr(framework, "__version__")
    assert isinstance(framework.__version__, str)
    assert len(framework.__version__) > 0
