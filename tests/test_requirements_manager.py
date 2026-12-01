"""Unit tests for the RequirementManager class."""

from __future__ import annotations

import pytest

from framework.models.requirements import Requirement
from framework.requirements_manager import RequirementManager


class TestRequirementManager:
    """Tests for RequirementManager functionality."""

    def test_add_valid_requirement(self) -> None:
        """Successfully adding a valid requirement returns a Requirement with generated ID."""
        manager = RequirementManager()
        req = manager.add_requirement("The system shall accept user input.")

        assert isinstance(req, Requirement)
        assert req.id == "REQ-0001"
        assert req.text == "The system shall accept user input."

    def test_add_requirement_trims_leading_trailing_whitespace(self) -> None:
        """Leading/trailing whitespace trimmed at boundary; internal whitespace preserved."""
        manager = RequirementManager()
        original_text = "  The system shall process data.  "
        req = manager.add_requirement(original_text)

        assert req.text == "The system shall process data."

    def test_reject_blank_requirement(self) -> None:
        """Blank requirement text raises ValueError."""
        manager = RequirementManager()

        with pytest.raises(ValueError, match="empty or whitespace-only"):
            manager.add_requirement("")

        with pytest.raises(ValueError, match="empty or whitespace-only"):
            manager.add_requirement("   ")

        with pytest.raises(ValueError, match="empty or whitespace-only"):
            manager.add_requirement("\t\n")

    def test_reject_non_string_input(self) -> None:
        """Non-string input raises TypeError."""
        manager = RequirementManager()

        with pytest.raises(TypeError, match="must be a string"):
            manager.add_requirement(123)

        with pytest.raises(TypeError, match="must be a string"):
            manager.add_requirement(None)

        with pytest.raises(TypeError, match="must be a string"):
            manager.add_requirement(["requirement"])

    def test_failed_addition_does_not_consume_identifier(self) -> None:
        """Failed requirement additions do not consume an identifier."""
        manager = RequirementManager()

        # First valid addition
        req1 = manager.add_requirement("First requirement")
        assert req1.id == "REQ-0001"

        # Failed additions should not increment counter
        with pytest.raises(ValueError):
            manager.add_requirement("")

        with pytest.raises(ValueError):
            manager.add_requirement("   ")

        with pytest.raises(TypeError):
            manager.add_requirement(123)

        # Next valid addition should get REQ-0002
        req2 = manager.add_requirement("Second requirement")
        assert req2.id == "REQ-0002"

    def test_generate_distinct_identifiers(self) -> None:
        """Each added requirement gets a unique sequential identifier."""
        manager = RequirementManager()

        req1 = manager.add_requirement("First requirement")
        req2 = manager.add_requirement("Second requirement")
        req3 = manager.add_requirement("Third requirement")

        assert req1.id == "REQ-0001"
        assert req2.id == "REQ-0002"
        assert req3.id == "REQ-0003"
        assert req1.id != req2.id != req3.id

    def test_retrieve_added_requirements(self) -> None:
        """Added requirements can be retrieved in order."""
        manager = RequirementManager()
        manager.add_requirement("First requirement")
        manager.add_requirement("Second requirement")

        requirements = manager.get_requirements()

        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[0].text == "First requirement"
        assert requirements[1].id == "REQ-0002"
        assert requirements[1].text == "Second requirement"

    def test_get_requirement_by_id(self) -> None:
        """Finding a requirement by its identifier works correctly."""
        manager = RequirementManager()
        req = manager.add_requirement("Test requirement")

        found = manager.get_requirement_by_id(req.id)
        assert found is not None
        assert found.id == req.id
        assert found.text == req.text

        not_found = manager.get_requirement_by_id("REQ-9999")
        assert not_found is None

    def test_clear_removes_all_requirements(self) -> None:
        """Clearing the manager removes all requirements and resets the counter."""
        manager = RequirementManager()
        manager.add_requirement("First")
        manager.add_requirement("Second")

        manager.clear()

        assert len(manager) == 0
        assert not manager
        assert manager.get_requirements() == []

        # After clear, new requirements start from REQ-0001 again
        req = manager.add_requirement("New first")
        assert req.id == "REQ-0001"

    def test_len_and_bool(self) -> None:
        """Length and boolean evaluation work correctly."""
        manager = RequirementManager()

        assert len(manager) == 0
        assert not manager

        manager.add_requirement("One")
        assert len(manager) == 1
        assert manager

        manager.add_requirement("Two")
        assert len(manager) == 2

    def test_get_requirements_returns_copy(self) -> None:
        """get_requirements returns a copy, not the internal list."""
        manager = RequirementManager()
        manager.add_requirement("Test")

        reqs1 = manager.get_requirements()
        reqs2 = manager.get_requirements()

        assert reqs1 is not reqs2
        assert reqs1 == reqs2

        # Modifying the returned list doesn't affect the manager
        reqs1.clear()
        assert len(manager) == 1
