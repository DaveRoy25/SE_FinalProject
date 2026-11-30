"""Unit tests for the core requirement data models."""

import pytest
from pydantic import ValidationError

from framework.models.requirements import (
    BehavioralUnit,
    Requirement,
    ValidationTarget,
)


class TestRequirement:
    """Tests for the Requirement model."""

    def test_valid_construction(self):
        """Test successful construction with valid data."""
        req = Requirement(id="REQ-001", text="The system shall validate user input.")
        assert req.id == "REQ-001"
        assert req.text == "The system shall validate user input."

    def test_preserves_supplied_identifiers_and_text(self):
        """Test that supplied identifiers and text are preserved exactly without trimming."""
        req = Requirement(id="  REQ-002  ", text="  The system shall log errors.  ")
        assert req.id == "  REQ-002  "
        assert req.text == "  The system shall log errors.  "

    def test_missing_id_raises(self):
        """Test that missing id raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Requirement(text="Some requirement")
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("id",) for e in errors)

    def test_missing_text_raises(self):
        """Test that missing text raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Requirement(id="REQ-003")
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("text",) for e in errors)

    def test_empty_id_raises(self):
        """Test that empty id raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Requirement(id="", text="Valid text")
        errors = exc_info.value.errors()
        assert any("empty or whitespace-only" in str(e["msg"]) for e in errors)

    def test_whitespace_only_id_raises(self):
        """Test that whitespace-only id raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Requirement(id="   ", text="Valid text")
        errors = exc_info.value.errors()
        assert any("empty or whitespace-only" in str(e["msg"]) for e in errors)

    def test_empty_text_raises(self):
        """Test that empty text raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Requirement(id="REQ-004", text="")
        errors = exc_info.value.errors()
        assert any("empty or whitespace-only" in str(e["msg"]) for e in errors)

    def test_whitespace_only_text_raises(self):
        """Test that whitespace-only text raises ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Requirement(id="REQ-005", text="   ")
        errors = exc_info.value.errors()
        assert any("empty or whitespace-only" in str(e["msg"]) for e in errors)

    def test_incorrect_field_type_raises(self):
        """Test that incorrect field types raise ValidationError without silent conversion."""
        with pytest.raises(ValidationError) as exc_info:
            Requirement(id=123, text="Valid text")
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("id",) for e in errors)

        with pytest.raises(ValidationError) as exc_info:
            Requirement(id="REQ-006", text=456)
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("text",) for e in errors)

    @pytest.mark.parametrize(
        "field_name,invalid_value",
        [
            ("id", 123),
            ("id", None),
            ("id", b"bytes-id"),
            ("id", b"   "),
            ("text", 456),
            ("text", None),
            ("text", b"bytes-text"),
            ("text", b"   "),
        ],
    )
    def test_invalid_types_rejected(self, field_name, invalid_value):
        """Test that invalid types including bytes, integers, None are rejected."""
        data = {"id": "REQ-010", "text": "Valid text"}
        data[field_name] = invalid_value
        with pytest.raises(ValidationError) as exc_info:
            Requirement(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == (field_name,) for e in errors)

    def test_unexpected_field_raises(self):
        """Test that unexpected fields raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            Requirement(id="REQ-007", text="Valid text", extra_field="not allowed")
        errors = exc_info.value.errors()
        assert any(e["type"] == "extra_forbidden" for e in errors)

    def test_json_serialization_roundtrip(self):
        """Test JSON serialization and deserialization round trip."""
        original = Requirement(id="REQ-008", text="The system shall respond within 100ms.")
        json_str = original.model_dump_json()
        restored = Requirement.model_validate_json(json_str)
        assert restored.id == original.id
        assert restored.text == original.text

    def test_model_dump_and_validate(self):
        """Test model_dump and model_validate round trip."""
        original = Requirement(id="REQ-009", text="The system shall encrypt data at rest.")
        data = original.model_dump()
        restored = Requirement.model_validate(data)
        assert restored.id == original.id
        assert restored.text == original.text


class TestBehavioralUnit:
    """Tests for the BehavioralUnit model."""

    def test_valid_construction_with_condition(self):
        """Test successful construction with all fields including condition."""
        bu = BehavioralUnit(
            id="BU-001",
            requirement_id="REQ-001",
            description="Validate input format on submission",
            condition="When user submits the form",
        )
        assert bu.id == "BU-001"
        assert bu.requirement_id == "REQ-001"
        assert bu.description == "Validate input format on submission"
        assert bu.condition == "When user submits the form"

    def test_valid_construction_without_condition(self):
        """Test successful construction with optional condition omitted."""
        bu = BehavioralUnit(
            id="BU-002",
            requirement_id="REQ-002",
            description="Log all authentication attempts",
        )
        assert bu.id == "BU-002"
        assert bu.requirement_id == "REQ-002"
        assert bu.description == "Log all authentication attempts"
        assert bu.condition is None

    def test_valid_construction_with_explicit_none_condition(self):
        """Test successful construction with explicit None condition."""
        bu = BehavioralUnit(
            id="BU-003",
            requirement_id="REQ-003",
            description="Encrypt sensitive data",
            condition=None,
        )
        assert bu.condition is None

    def test_preserves_supplied_identifiers_and_text(self):
        """Test that supplied identifiers and text are preserved exactly without trimming."""
        bu = BehavioralUnit(
            id="  BU-004  ",
            requirement_id="  REQ-004  ",
            description="  Process payment transaction  ",
            condition="  When payment is initiated  ",
        )
        assert bu.id == "  BU-004  "
        assert bu.requirement_id == "  REQ-004  "
        assert bu.description == "  Process payment transaction  "
        assert bu.condition == "  When payment is initiated  "

    @pytest.mark.parametrize("field_name", ["id", "requirement_id", "description"])
    def test_missing_required_field_raises(self, field_name):
        """Test that missing required fields raise ValidationError."""
        data = {
            "id": "BU-005",
            "requirement_id": "REQ-005",
            "description": "Some behavior",
        }
        del data[field_name]
        with pytest.raises(ValidationError) as exc_info:
            BehavioralUnit(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == (field_name,) for e in errors)

    @pytest.mark.parametrize("field_name", ["id", "requirement_id", "description"])
    def test_empty_required_field_raises(self, field_name):
        """Test that empty required fields raise ValidationError."""
        data = {
            "id": "BU-006",
            "requirement_id": "REQ-006",
            "description": "Some behavior",
        }
        data[field_name] = ""
        with pytest.raises(ValidationError) as exc_info:
            BehavioralUnit(**data)
        errors = exc_info.value.errors()
        assert any("empty or whitespace-only" in str(e["msg"]) for e in errors)

    @pytest.mark.parametrize("field_name", ["id", "requirement_id", "description"])
    def test_whitespace_only_required_field_raises(self, field_name):
        """Test that whitespace-only required fields raise ValidationError."""
        data = {
            "id": "BU-007",
            "requirement_id": "REQ-007",
            "description": "Some behavior",
        }
        data[field_name] = "   "
        with pytest.raises(ValidationError) as exc_info:
            BehavioralUnit(**data)
        errors = exc_info.value.errors()
        assert any("empty or whitespace-only" in str(e["msg"]) for e in errors)

    def test_incorrect_field_type_raises(self):
        """Test that incorrect field types raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            BehavioralUnit(id=123, requirement_id="REQ-008", description="Valid")
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("id",) for e in errors)

    @pytest.mark.parametrize(
        "field_name,invalid_value",
        [
            ("id", 123),
            ("id", None),
            ("id", b"bytes-id"),
            ("id", b"   "),
            ("requirement_id", 456),
            ("requirement_id", None),
            ("requirement_id", b"bytes-req"),
            ("requirement_id", b"   "),
            ("description", 789),
            ("description", None),
            ("description", b"bytes-desc"),
            ("description", b"   "),
        ],
    )
    def test_invalid_types_rejected(self, field_name, invalid_value):
        """Test that invalid types including bytes, integers, None are rejected."""
        data = {"id": "BU-014", "requirement_id": "REQ-014", "description": "Valid behavior"}
        data[field_name] = invalid_value
        with pytest.raises(ValidationError) as exc_info:
            BehavioralUnit(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == (field_name,) for e in errors)

    def test_unexpected_field_raises(self):
        """Test that unexpected fields raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            BehavioralUnit(
                id="BU-009",
                requirement_id="REQ-009",
                description="Valid behavior",
                extra_field="not allowed",
            )
        errors = exc_info.value.errors()
        assert any(e["type"] == "extra_forbidden" for e in errors)

    def test_condition_accepts_none(self):
        """Test that condition accepts None."""
        bu = BehavioralUnit(
            id="BU-010",
            requirement_id="REQ-010",
            description="Valid behavior",
            condition=None,
        )
        assert bu.condition is None

    def test_condition_accepts_non_blank_string(self):
        """Test that condition accepts non-blank string."""
        bu = BehavioralUnit(
            id="BU-011",
            requirement_id="REQ-011",
            description="Valid behavior",
            condition="When user clicks submit",
        )
        assert bu.condition == "When user clicks submit"

    def test_condition_rejects_empty_string(self):
        """Test that condition rejects empty string."""
        with pytest.raises(ValidationError) as exc_info:
            BehavioralUnit(
                id="BU-012",
                requirement_id="REQ-012",
                description="Valid behavior",
                condition="",
            )
        errors = exc_info.value.errors()
        assert any("empty or whitespace-only" in str(e["msg"]) for e in errors)

    def test_condition_rejects_whitespace_only_string(self):
        """Test that condition rejects whitespace-only string."""
        with pytest.raises(ValidationError) as exc_info:
            BehavioralUnit(
                id="BU-013",
                requirement_id="REQ-013",
                description="Valid behavior",
                condition="   ",
            )
        errors = exc_info.value.errors()
        assert any("empty or whitespace-only" in str(e["msg"]) for e in errors)

    def test_json_serialization_roundtrip(self):
        """Test JSON serialization and deserialization round trip."""
        original = BehavioralUnit(
            id="BU-014",
            requirement_id="REQ-014",
            description="Validate email format",
            condition="On user registration",
        )
        json_str = original.model_dump_json()
        restored = BehavioralUnit.model_validate_json(json_str)
        assert restored.id == original.id
        assert restored.requirement_id == original.requirement_id
        assert restored.description == original.description
        assert restored.condition == original.condition

    def test_json_serialization_roundtrip_without_condition(self):
        """Test JSON round trip when condition is None."""
        original = BehavioralUnit(
            id="BU-015",
            requirement_id="REQ-015",
            description="Log all errors",
        )
        json_str = original.model_dump_json()
        restored = BehavioralUnit.model_validate_json(json_str)
        assert restored.id == original.id
        assert restored.requirement_id == original.requirement_id
        assert restored.description == original.description
        assert restored.condition is None


class TestValidationTarget:
    """Tests for the ValidationTarget model."""

    def test_valid_construction(self):
        """Test successful construction with valid data."""
        vt = ValidationTarget(
            id="VT-001",
            behavioral_unit_id="BU-001",
            description="Verify error message is displayed",
        )
        assert vt.id == "VT-001"
        assert vt.behavioral_unit_id == "BU-001"
        assert vt.description == "Verify error message is displayed"

    def test_preserves_supplied_identifiers_and_text(self):
        """Test that supplied identifiers and text are preserved exactly without trimming."""
        vt = ValidationTarget(
            id="  VT-002  ",
            behavioral_unit_id="  BU-002  ",
            description="  Check log entry is created  ",
        )
        assert vt.id == "  VT-002  "
        assert vt.behavioral_unit_id == "  BU-002  "
        assert vt.description == "  Check log entry is created  "

    @pytest.mark.parametrize("field_name", ["id", "behavioral_unit_id", "description"])
    def test_missing_required_field_raises(self, field_name):
        """Test that missing required fields raise ValidationError."""
        data = {
            "id": "VT-003",
            "behavioral_unit_id": "BU-003",
            "description": "Some validation target",
        }
        del data[field_name]
        with pytest.raises(ValidationError) as exc_info:
            ValidationTarget(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == (field_name,) for e in errors)

    @pytest.mark.parametrize("field_name", ["id", "behavioral_unit_id", "description"])
    def test_empty_required_field_raises(self, field_name):
        """Test that empty required fields raise ValidationError."""
        data = {
            "id": "VT-004",
            "behavioral_unit_id": "BU-004",
            "description": "Some validation target",
        }
        data[field_name] = ""
        with pytest.raises(ValidationError) as exc_info:
            ValidationTarget(**data)
        errors = exc_info.value.errors()
        assert any("empty or whitespace-only" in str(e["msg"]) for e in errors)

    @pytest.mark.parametrize("field_name", ["id", "behavioral_unit_id", "description"])
    def test_whitespace_only_required_field_raises(self, field_name):
        """Test that whitespace-only required fields raise ValidationError."""
        data = {
            "id": "VT-005",
            "behavioral_unit_id": "BU-005",
            "description": "Some validation target",
        }
        data[field_name] = "   "
        with pytest.raises(ValidationError) as exc_info:
            ValidationTarget(**data)
        errors = exc_info.value.errors()
        assert any("empty or whitespace-only" in str(e["msg"]) for e in errors)

    def test_incorrect_field_type_raises(self):
        """Test that incorrect field types raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            ValidationTarget(id=123, behavioral_unit_id="BU-006", description="Valid")
        errors = exc_info.value.errors()
        assert any(e["loc"] == ("id",) for e in errors)

    @pytest.mark.parametrize(
        "field_name,invalid_value",
        [
            ("id", 123),
            ("id", None),
            ("id", b"bytes-id"),
            ("id", b"   "),
            ("behavioral_unit_id", 456),
            ("behavioral_unit_id", None),
            ("behavioral_unit_id", b"bytes-bu"),
            ("behavioral_unit_id", b"   "),
            ("description", 789),
            ("description", None),
            ("description", b"bytes-desc"),
            ("description", b"   "),
        ],
    )
    def test_invalid_types_rejected(self, field_name, invalid_value):
        """Test that invalid types including bytes, integers, None are rejected."""
        data = {"id": "VT-010", "behavioral_unit_id": "BU-010", "description": "Valid target"}
        data[field_name] = invalid_value
        with pytest.raises(ValidationError) as exc_info:
            ValidationTarget(**data)
        errors = exc_info.value.errors()
        assert any(e["loc"] == (field_name,) for e in errors)

    def test_unexpected_field_raises(self):
        """Test that unexpected fields raise ValidationError."""
        with pytest.raises(ValidationError) as exc_info:
            ValidationTarget(
                id="VT-007",
                behavioral_unit_id="BU-007",
                description="Valid target",
                extra_field="not allowed",
            )
        errors = exc_info.value.errors()
        assert any(e["type"] == "extra_forbidden" for e in errors)

    def test_json_serialization_roundtrip(self):
        """Test JSON serialization and deserialization round trip."""
        original = ValidationTarget(
            id="VT-008",
            behavioral_unit_id="BU-008",
            description="Verify database record is created",
        )
        json_str = original.model_dump_json()
        restored = ValidationTarget.model_validate_json(json_str)
        assert restored.id == original.id
        assert restored.behavioral_unit_id == original.behavioral_unit_id
        assert restored.description == original.description

    def test_model_dump_and_validate(self):
        """Test model_dump and model_validate round trip."""
        original = ValidationTarget(
            id="VT-009",
            behavioral_unit_id="BU-009",
            description="Verify API response status code",
        )
        data = original.model_dump()
        restored = ValidationTarget.model_validate(data)
        assert restored.id == original.id
        assert restored.behavioral_unit_id == original.behavioral_unit_id
        assert restored.description == original.description


class TestCrossModelIntegration:
    """Integration tests across all three models."""

    def test_all_models_can_be_created_together(self):
        """Test that all three models can be instantiated in sequence."""
        req = Requirement(id="REQ-100", text="The system shall process orders.")
        bu = BehavioralUnit(
            id="BU-100",
            requirement_id=req.id,
            description="Validate order details",
            condition="When order is submitted",
        )
        vt = ValidationTarget(
            id="VT-100",
            behavioral_unit_id=bu.id,
            description="Verify order confirmation email is sent",
        )
        assert req.id == "REQ-100"
        assert bu.requirement_id == req.id
        assert vt.behavioral_unit_id == bu.id

    def test_all_models_support_json_roundtrip(self):
        """Test that all three models support JSON round trips."""
        req = Requirement(id="REQ-200", text="The system shall authenticate users.")
        bu = BehavioralUnit(
            id="BU-200",
            requirement_id=req.id,
            description="Check password complexity",
            condition="On password change",
        )
        vt = ValidationTarget(
            id="VT-200",
            behavioral_unit_id=bu.id,
            description="Verify rejected weak passwords are logged",
        )

        for model in [req, bu, vt]:
            json_str = model.model_dump_json()
            restored = model.__class__.model_validate_json(json_str)
            assert restored.model_dump() == model.model_dump()


class TestAssignmentValidation:
    """Tests for validate_assignment=True behavior."""

    def test_requirement_assignment_rejects_invalid_type(self):
        """Test that assigning invalid type to Requirement field raises ValidationError."""
        req = Requirement(id="REQ-300", text="Valid requirement")
        with pytest.raises(ValidationError):
            req.id = 123
        with pytest.raises(ValidationError):
            req.text = 456

    def test_requirement_assignment_rejects_empty_string(self):
        """Test that assigning empty string to Requirement field raises ValidationError."""
        req = Requirement(id="REQ-301", text="Valid requirement")
        with pytest.raises(ValidationError):
            req.id = ""
        with pytest.raises(ValidationError):
            req.text = ""

    def test_behavioral_unit_assignment_rejects_invalid_type(self):
        """Test that assigning invalid type to BehavioralUnit field raises ValidationError."""
        bu = BehavioralUnit(id="BU-300", requirement_id="REQ-300", description="Valid behavior")
        with pytest.raises(ValidationError):
            bu.id = 123
        with pytest.raises(ValidationError):
            bu.requirement_id = 456
        with pytest.raises(ValidationError):
            bu.description = 789
        with pytest.raises(ValidationError):
            bu.condition = 123

    def test_behavioral_unit_assignment_rejects_empty_string(self):
        """Test that assigning empty string to BehavioralUnit field raises ValidationError."""
        bu = BehavioralUnit(id="BU-301", requirement_id="REQ-301", description="Valid behavior")
        with pytest.raises(ValidationError):
            bu.id = ""
        with pytest.raises(ValidationError):
            bu.requirement_id = ""
        with pytest.raises(ValidationError):
            bu.description = ""
        with pytest.raises(ValidationError):
            bu.condition = ""

    def test_validation_target_assignment_rejects_invalid_type(self):
        """Test that assigning invalid type to ValidationTarget field raises ValidationError."""
        vt = ValidationTarget(id="VT-300", behavioral_unit_id="BU-300", description="Valid target")
        with pytest.raises(ValidationError):
            vt.id = 123
        with pytest.raises(ValidationError):
            vt.behavioral_unit_id = 456
        with pytest.raises(ValidationError):
            vt.description = 789

    def test_validation_target_assignment_rejects_empty_string(self):
        """Test that assigning empty string to ValidationTarget field raises ValidationError."""
        vt = ValidationTarget(id="VT-301", behavioral_unit_id="BU-301", description="Valid target")
        with pytest.raises(ValidationError):
            vt.id = ""
        with pytest.raises(ValidationError):
            vt.behavioral_unit_id = ""
        with pytest.raises(ValidationError):
            vt.description = ""
