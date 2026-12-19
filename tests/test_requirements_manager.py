"""Unit tests for the RequirementManager class."""

from __future__ import annotations

from pathlib import Path

import pytest

from framework.models.project import Project
from framework.models.requirements import Requirement
from framework.requirements_manager import RequirementManager
from framework.storage import ProjectStorage


class TestRequirementManager:
    """Tests for RequirementManager functionality with persistent storage."""

    def _create_manager(self, tmp_path: Path) -> RequirementManager:
        """Create a RequirementManager with temporary storage."""
        project = Project(name="Test Project", project_dir=tmp_path / "TestProject")
        storage = ProjectStorage(project)
        storage.initialize()
        return RequirementManager(storage)

    def test_add_valid_requirement(self, tmp_path: Path) -> None:
        """Successfully adding a valid requirement returns a Requirement with generated ID."""
        manager = self._create_manager(tmp_path)
        req = manager.add_requirement("The system shall accept user input.")

        assert isinstance(req, Requirement)
        assert req.id == "REQ-0001"
        assert req.text == "The system shall accept user input."

    def test_add_requirement_trims_leading_trailing_whitespace(self, tmp_path: Path) -> None:
        """Leading/trailing whitespace trimmed at boundary; internal whitespace preserved."""
        manager = self._create_manager(tmp_path)
        original_text = "  The system shall process data.  "
        req = manager.add_requirement(original_text)

        assert req.text == "The system shall process data."

    def test_reject_blank_requirement(self, tmp_path: Path) -> None:
        """Blank requirement text raises ValueError."""
        manager = self._create_manager(tmp_path)

        with pytest.raises(ValueError, match="empty or whitespace-only"):
            manager.add_requirement("")

        with pytest.raises(ValueError, match="empty or whitespace-only"):
            manager.add_requirement("   ")

        with pytest.raises(ValueError, match="empty or whitespace-only"):
            manager.add_requirement("\t\n")

    def test_reject_non_string_input(self, tmp_path: Path) -> None:
        """Non-string input raises TypeError."""
        manager = self._create_manager(tmp_path)

        with pytest.raises(TypeError, match="must be a string"):
            manager.add_requirement(123)

        with pytest.raises(TypeError, match="must be a string"):
            manager.add_requirement(None)

        with pytest.raises(TypeError, match="must be a string"):
            manager.add_requirement(["requirement"])

    def test_failed_addition_does_not_consume_identifier(self, tmp_path: Path) -> None:
        """Failed requirement additions do not consume an identifier."""
        manager = self._create_manager(tmp_path)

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

    def test_generate_distinct_identifiers(self, tmp_path: Path) -> None:
        """Each added requirement gets a unique sequential identifier."""
        manager = self._create_manager(tmp_path)

        req1 = manager.add_requirement("First requirement")
        req2 = manager.add_requirement("Second requirement")
        req3 = manager.add_requirement("Third requirement")

        assert req1.id == "REQ-0001"
        assert req2.id == "REQ-0002"
        assert req3.id == "REQ-0003"
        assert req1.id != req2.id != req3.id

    def test_retrieve_added_requirements(self, tmp_path: Path) -> None:
        """Added requirements can be retrieved in order."""
        manager = self._create_manager(tmp_path)
        manager.add_requirement("First requirement")
        manager.add_requirement("Second requirement")

        requirements = manager.get_requirements()

        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[0].text == "First requirement"
        assert requirements[1].id == "REQ-0002"
        assert requirements[1].text == "Second requirement"

    def test_get_requirement_by_id(self, tmp_path: Path) -> None:
        """Finding a requirement by its identifier works correctly."""
        manager = self._create_manager(tmp_path)
        req = manager.add_requirement("Test requirement")

        found = manager.get_requirement_by_id(req.id)
        assert found is not None
        assert found.id == req.id
        assert found.text == req.text

        not_found = manager.get_requirement_by_id("REQ-9999")
        assert not_found is None

    def test_clear_raises_not_implemented(self, tmp_path: Path) -> None:
        """Clearing persistent requirements is not supported."""
        manager = self._create_manager(tmp_path)
        manager.add_requirement("First")
        manager.add_requirement("Second")

        with pytest.raises(NotImplementedError):
            manager.clear()

    def test_len_and_bool(self, tmp_path: Path) -> None:
        """Length and boolean evaluation work correctly."""
        manager = self._create_manager(tmp_path)

        assert len(manager) == 0
        assert not manager

        manager.add_requirement("One")
        assert len(manager) == 1
        assert manager

        manager.add_requirement("Two")
        assert len(manager) == 2

    def test_get_requirements_returns_copy(self, tmp_path: Path) -> None:
        """get_requirements returns a copy, not the internal list."""
        manager = self._create_manager(tmp_path)
        manager.add_requirement("Test")

        reqs1 = manager.get_requirements()
        reqs2 = manager.get_requirements()

        assert reqs1 is not reqs2
        # Compare id, text, and created_at (should be same now that we persist timestamps)
        assert [(r.id, r.text, r.created_at) for r in reqs1] == [
            (r.id, r.text, r.created_at) for r in reqs2
        ]

        # Modifying the returned list doesn't affect the manager
        reqs1.clear()
        assert len(manager) == 1

    def test_requirement_timestamp_preservation(self, tmp_path: Path) -> None:
        """Requirement timestamps are preserved across retrieval and reopening."""
        project = Project(name="Test Project", project_dir=tmp_path / "TestProject")
        storage = ProjectStorage(project)
        storage.initialize()
        manager = RequirementManager(storage)

        req = manager.add_requirement("Test requirement")
        original_created_at = req.created_at

        # Retrieve again - timestamp should be the same
        requirements = manager.get_requirements()
        assert len(requirements) == 1
        assert requirements[0].created_at == original_created_at

        # Reopen project - timestamp should still be the same
        storage2 = ProjectStorage(project)
        storage2.open()
        manager2 = RequirementManager(storage2)
        requirements2 = manager2.get_requirements()
        assert len(requirements2) == 1
        assert requirements2[0].created_at == original_created_at

        # get_requirement_by_id should also preserve timestamp
        req_by_id = manager2.get_requirement_by_id(req.id)
        assert req_by_id is not None
        assert req_by_id.created_at == original_created_at

    def test_persistence_across_reopen(self, tmp_path: Path) -> None:
        """Requirements persist when project is reopened."""
        project = Project(name="Test Project", project_dir=tmp_path / "TestProject")
        storage = ProjectStorage(project)
        storage.initialize()
        manager = RequirementManager(storage)

        manager.add_requirement("First requirement")
        manager.add_requirement("Second requirement")

        # Create new manager with same project (simulating reopen)
        storage2 = ProjectStorage(project)
        storage2.open()
        manager2 = RequirementManager(storage2)

        requirements = manager2.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].text == "First requirement"
        assert requirements[1].text == "Second requirement"
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-0002"

    def test_requirement_id_continuation(self, tmp_path: Path) -> None:
        """Requirement IDs continue correctly after reopening."""
        project = Project(name="Test Project", project_dir=tmp_path / "TestProject")
        storage = ProjectStorage(project)
        storage.initialize()
        manager = RequirementManager(storage)

        manager.add_requirement("First")
        manager.add_requirement("Second")

        # Reopen
        storage2 = ProjectStorage(project)
        storage2.open()
        manager2 = RequirementManager(storage2)

        req = manager2.add_requirement("Third")
        assert req.id == "REQ-0003"

    def test_delete_requirement_success(self, tmp_path: Path) -> None:
        """Successfully deleting a requirement removes it from the manager."""
        manager = self._create_manager(tmp_path)
        manager.add_requirement("First requirement")
        req2 = manager.add_requirement("Second requirement")
        manager.add_requirement("Third requirement")

        # Delete middle requirement
        deleted = manager.delete_requirement(req2.id)
        assert deleted is True

        # Verify remaining requirements
        requirements = manager.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-0003"

        # Verify deleted requirement is gone
        assert manager.get_requirement_by_id(req2.id) is None

    def test_delete_requirement_nonexistent_returns_false(self, tmp_path: Path) -> None:
        """Deleting a nonexistent requirement returns False."""
        manager = self._create_manager(tmp_path)
        manager.add_requirement("First requirement")

        deleted = manager.delete_requirement("REQ-9999")
        assert deleted is False

    def test_delete_requirement_preserves_other_requirements(self, tmp_path: Path) -> None:
        """Deleting a requirement preserves unrelated requirements."""
        manager = self._create_manager(tmp_path)
        req1 = manager.add_requirement("First requirement")
        req2 = manager.add_requirement("Second requirement")
        req3 = manager.add_requirement("Third requirement")

        # Delete middle requirement
        manager.delete_requirement(req2.id)

        # Verify remaining requirements are intact
        requirements = manager.get_requirements()
        assert len(requirements) == 2
        assert requirements[0].id == req1.id
        assert requirements[0].text == req1.text
        assert requirements[1].id == req3.id
        assert requirements[1].text == req3.text

    def test_delete_requirement_id_not_reused_after_reopen(self, tmp_path: Path) -> None:
        """Deleted requirement IDs are not reused after reopening the project."""
        project = Project(name="Test Project", project_dir=tmp_path / "TestProject")
        storage = ProjectStorage(project)
        storage.initialize()
        manager = RequirementManager(storage)

        manager.add_requirement("First")
        req2 = manager.add_requirement("Second")
        manager.add_requirement("Third")

        # Delete middle requirement
        manager.delete_requirement(req2.id)

        # Reopen project
        storage2 = ProjectStorage(project)
        storage2.open()
        manager2 = RequirementManager(storage2)

        # Next requirement should get REQ-0004 (not reusing REQ-0002)
        req4 = manager2.add_requirement("Fourth")
        assert req4.id == "REQ-0004"

        # Verify remaining requirements
        requirements = manager2.get_requirements()
        assert len(requirements) == 3
        assert requirements[0].id == "REQ-0001"
        assert requirements[1].id == "REQ-0003"
        assert requirements[2].id == "REQ-0004"

    def test_delete_final_requirement(self, tmp_path: Path) -> None:
        """Deleting the final requirement in the repository works correctly."""
        manager = self._create_manager(tmp_path)
        req = manager.add_requirement("Only requirement")

        # Delete the only requirement
        deleted = manager.delete_requirement(req.id)
        assert deleted is True

        # Verify repository is empty
        assert len(manager) == 0
        assert manager.get_requirements() == []
        assert manager.get_requirement_by_id(req.id) is None

        # Next requirement should continue sequence
        req2 = manager.add_requirement("New requirement")
        assert req2.id == "REQ-0002"
