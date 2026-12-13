"""Tests for the Entity Analysis and Entity Consistency modules."""

from __future__ import annotations

import pytest

from framework.entity_analysis import (
    analyze_entity_context,
    extract_entities,
)
from framework.entity_consistency import (
    EntityBehavior,
    EntityFinding,
    EntityResult,
    analyze_entity_consistency,
    extract_behavior,
)
from framework.scope_analysis import _normalize_kind


class TestNormalizeKind:
    """Tests for _normalize_kind function."""

    def test_port_normalization(self) -> None:
        """Test port kind normalization."""
        assert _normalize_kind("port") == "port"
        assert _normalize_kind("PORT") == "port"
        assert _normalize_kind("Port") == "port"

    def test_channel_normalization(self) -> None:
        """Test channel kind normalization."""
        assert _normalize_kind("channel") == "channel"
        assert _normalize_kind("CHANNEL") == "channel"

    def test_interface_normalization(self) -> None:
        """Test interface kind normalization."""
        assert _normalize_kind("interface") == "interface"
        assert _normalize_kind("INTERFACE") == "interface"

    def test_message_id_normalization(self) -> None:
        """Test message id kind normalization."""
        assert _normalize_kind("message id") == "message_id"
        assert _normalize_kind("MESSAGE ID") == "message_id"
        assert _normalize_kind("Message ID") == "message_id"
        assert _normalize_kind("message  id") == "message_id"
        assert _normalize_kind("  message id  ") == "message_id"


class TestExtractEntities:
    """Tests for entity extraction."""

    def test_port_entity(self) -> None:
        """Test port entity extraction."""
        text = "The system shall listen on port 8080."
        entities = extract_entities(text)
        assert len(entities) == 1
        assert entities[0].kind == "port"
        assert entities[0].identifier == "8080"
        # Start/end positions are for the identifier only
        assert entities[0].start == text.index("8080")
        assert entities[0].end == entities[0].start + 4

    def test_channel_entity(self) -> None:
        """Test channel entity extraction."""
        text = "The system shall use channel 5."
        entities = extract_entities(text)
        assert len(entities) == 1
        assert entities[0].kind == "channel"
        assert entities[0].identifier == "5"

    def test_interface_entity(self) -> None:
        """Test interface entity extraction."""
        text = "The system shall bind to interface 0."
        entities = extract_entities(text)
        assert len(entities) == 1
        assert entities[0].kind == "interface"
        assert entities[0].identifier == "0"

    def test_message_id_entity(self) -> None:
        """Test message id entity extraction."""
        text = "The system shall send message id 100."
        entities = extract_entities(text)
        assert len(entities) == 1
        assert entities[0].kind == "message_id"
        assert entities[0].identifier == "100"

    def test_multiple_entities_same_kind(self) -> None:
        """Test multiple entities of the same kind."""
        text = "The system shall use port 8080 and port 9090."
        entities = extract_entities(text)
        assert len(entities) == 2
        assert all(e.kind == "port" for e in entities)
        assert {e.identifier for e in entities} == {"8080", "9090"}

    def test_multiple_entities_different_kinds(self) -> None:
        """Test multiple entities of different kinds."""
        text = "The system shall use port 8080 and channel 5."
        entities = extract_entities(text)
        assert len(entities) == 2
        kinds = {e.kind for e in entities}
        assert kinds == {"port", "channel"}

    def test_no_entities(self) -> None:
        """Test text with no entities."""
        text = "The system shall respond within 100 ms."
        entities = extract_entities(text)
        assert entities == []

    def test_case_insensitive_kind(self) -> None:
        """Test case insensitive entity kind."""
        text = "The system shall use PORT 8080 and Channel 5."
        entities = extract_entities(text)
        assert len(entities) == 2
        kinds = {e.kind for e in entities}
        assert kinds == {"port", "channel"}

    def test_whitespace_normalization_in_kind(self) -> None:
        """Test that whitespace in kind is normalized to underscore."""
        text = "The system shall send message id 100."
        entities = extract_entities(text)
        assert len(entities) == 1
        assert entities[0].kind == "message_id"
        assert entities[0].identifier == "100"


class TestAnalyzeEntityContext:
    """Tests for entity context analysis."""

    def test_single_entity_masking(self) -> None:
        """Test masking of a single entity."""
        text = "The system shall listen on port 8080."
        context = analyze_entity_context(text)
        assert len(context.entities) == 1
        assert context.entities[0].kind == "port"
        assert context.entities[0].identifier == "8080"
        assert "[ID]" in context.masked_text
        assert "8080" not in context.masked_text
        assert context.has_scope_restriction is False

    def test_multiple_entities_masking(self) -> None:
        """Test masking of multiple entities."""
        text = "The system shall use port 8080 and channel 5."
        context = analyze_entity_context(text)
        assert len(context.entities) == 2
        assert context.masked_text.count("[ID]") == 2
        assert "8080" not in context.masked_text
        assert "5" not in context.masked_text

    def test_scope_restriction_detection(self) -> None:
        """Test detection of scope restriction keywords."""
        text = "The system shall only listen on port 8080."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_exclusively(self) -> None:
        """Test 'exclusively' scope restriction."""
        text = "The system shall exclusively use channel 5."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_solely(self) -> None:
        """Test 'solely' scope restriction."""
        text = "The system shall solely bind to interface 0."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_all(self) -> None:
        """Test 'all' scope restriction."""
        text = "The system shall send all message id 100."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_every(self) -> None:
        """Test 'every' scope restriction."""
        text = "The system shall process every message id 100."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_any(self) -> None:
        """Test 'any' scope restriction."""
        text = "The system shall accept any port 8080."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_none(self) -> None:
        """Test 'none' scope restriction."""
        text = "The system shall use none port 8080."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_except(self) -> None:
        """Test 'except' scope restriction."""
        text = "The system shall use port 8080 except port 9090."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_unless(self) -> None:
        """Test 'unless' scope restriction."""
        text = "The system shall use port 8080 unless disabled."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_other(self) -> None:
        """Test 'other' scope restriction."""
        text = "The system shall use other port 8080."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_either(self) -> None:
        """Test 'either' scope restriction."""
        text = "The system shall use either port 8080 or port 9090."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_neither(self) -> None:
        """Test 'neither' scope restriction."""
        text = "The system shall use neither port 8080 nor port 9090."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_both(self) -> None:
        """Test 'both' scope restriction."""
        text = "The system shall use both port 8080 and port 9090."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_scope_restriction_instead(self) -> None:
        """Test 'instead' scope restriction."""
        text = "The system shall use port 8080 instead of port 9090."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_no_scope_restriction(self) -> None:
        """Test text without scope restriction."""
        text = "The system shall listen on port 8080."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is False

    def test_case_insensitive_scope_restriction(self) -> None:
        """Test case insensitive scope restriction detection."""
        text = "The system shall ONLY listen on port 8080."
        context = analyze_entity_context(text)
        assert context.has_scope_restriction is True

    def test_entity_context_immutability(self) -> None:
        """Test that EntityContext is immutable."""
        text = "The system shall listen on port 8080."
        context = analyze_entity_context(text)
        assert isinstance(context.entities, tuple)
        assert isinstance(context.masked_text, str)


class TestExtractBehavior:
    """Tests for behavior extraction."""

    def test_port_accept_behavior(self) -> None:
        """Test port accept behavior extraction."""
        text = "The system shall accept connections on port 8080."
        behavior = extract_behavior(text)
        assert behavior is not None
        assert behavior.kind == "port"
        assert behavior.identifier == "8080"
        assert behavior.property_name == "connection_policy"
        assert behavior.behavior == "accept"

    def test_port_reject_behavior(self) -> None:
        """Test port reject behavior extraction."""
        text = "The system shall reject connections on port 8080."
        behavior = extract_behavior(text)
        assert behavior is not None
        assert behavior.kind == "port"
        assert behavior.identifier == "8080"
        assert behavior.property_name == "connection_policy"
        assert behavior.behavior == "reject"

    def test_channel_enable_behavior(self) -> None:
        """Test channel enable behavior extraction."""
        text = "The system shall enable channel 5."
        behavior = extract_behavior(text)
        assert behavior is not None
        assert behavior.kind == "channel"
        assert behavior.identifier == "5"
        assert behavior.property_name == "activation"
        assert behavior.behavior == "enable"

    def test_channel_disable_behavior(self) -> None:
        """Test channel disable behavior extraction."""
        text = "The system shall disable channel 5."
        behavior = extract_behavior(text)
        assert behavior is not None
        assert behavior.kind == "channel"
        assert behavior.identifier == "5"
        assert behavior.property_name == "activation"
        assert behavior.behavior == "disable"

    def test_interface_enable_behavior(self) -> None:
        """Test interface enable behavior extraction."""
        text = "The system shall enable interface 0."
        behavior = extract_behavior(text)
        assert behavior is not None
        assert behavior.kind == "interface"
        assert behavior.identifier == "0"
        assert behavior.property_name == "activation"
        assert behavior.behavior == "enable"

    def test_interface_disable_behavior(self) -> None:
        """Test interface disable behavior extraction."""
        text = "The system shall disable interface 0."
        behavior = extract_behavior(text)
        assert behavior is not None
        assert behavior.kind == "interface"
        assert behavior.identifier == "0"
        assert behavior.property_name == "activation"
        assert behavior.behavior == "disable"

    def test_message_id_process_behavior(self) -> None:
        """Test message id process behavior extraction."""
        text = "The system shall process message ID 100."
        behavior = extract_behavior(text)
        assert behavior is not None
        assert behavior.kind == "message_id"
        assert behavior.identifier == "100"
        assert behavior.property_name == "message_handling"
        assert behavior.behavior == "process"

    def test_message_id_discard_behavior(self) -> None:
        """Test message id discard behavior extraction."""
        text = "The system shall discard message ID 100."
        behavior = extract_behavior(text)
        assert behavior is not None
        assert behavior.kind == "message_id"
        assert behavior.identifier == "100"
        assert behavior.property_name == "message_handling"
        assert behavior.behavior == "discard"

    def test_multiple_entities_returns_none(self) -> None:
        """Test that multiple entities returns None."""
        text = "The system shall accept connections on port 8080 and port 9090."
        behavior = extract_behavior(text)
        assert behavior is None

    def test_scope_restriction_returns_none(self) -> None:
        """Test that scope restriction returns None."""
        text = "The system shall only accept connections on port 8080."
        behavior = extract_behavior(text)
        assert behavior is None

    def test_no_entities_returns_none(self) -> None:
        """Test that no entities returns None."""
        text = "The system shall respond within 100 ms."
        behavior = extract_behavior(text)
        assert behavior is None

    def test_invalid_port_number_returns_none(self) -> None:
        """Test that invalid port number returns None."""
        text = "The system shall accept connections on port 99999."
        behavior = extract_behavior(text)
        assert behavior is None

    def test_port_zero_returns_none(self) -> None:
        """Test that port 0 returns None."""
        text = "The system shall accept connections on port 0."
        behavior = extract_behavior(text)
        assert behavior is None

    def test_leading_zero_identifier_returns_none(self) -> None:
        """Test that leading zero identifier returns None."""
        text = "The system shall enable channel 05."
        behavior = extract_behavior(text)
        assert behavior is None

    def test_leading_zero_message_id_returns_none(self) -> None:
        """Test that leading zero message id returns None."""
        text = "The system shall process message ID 0100."
        behavior = extract_behavior(text)
        assert behavior is None

    def test_single_digit_identifier_allowed(self) -> None:
        """Test that single digit identifier is allowed."""
        text = "The system shall enable channel 5."
        behavior = extract_behavior(text)
        assert behavior is not None
        assert behavior.identifier == "5"

    def test_port_canonical_form(self) -> None:
        """Test that port is converted to canonical form (leading zeros stripped)."""
        text = "The system shall accept connections on port 08080."
        behavior = extract_behavior(text)
        assert behavior is not None
        assert behavior.identifier == "8080"  # Leading zero stripped

    def test_no_matching_pattern_returns_none(self) -> None:
        """Test that non-matching pattern returns None."""
        text = "The system shall listen on port 8080."
        behavior = extract_behavior(text)
        assert behavior is None

    def test_wrong_entity_kind_returns_none(self) -> None:
        """Test that wrong entity kind for pattern returns None."""
        text = "The system shall accept connections on channel 5."
        behavior = extract_behavior(text)
        assert behavior is None


class TestAnalyzeEntityConsistency:
    """Tests for entity consistency analysis."""

    def test_no_entities_not_applicable(self) -> None:
        """Test that no entities returns NOT_APPLICABLE."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 200 ms."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.NOT_APPLICABLE
        assert "No supported technical identifiers" in result.explanation

    def test_equivalent_port_accept(self) -> None:
        """Test equivalent port accept behaviors."""
        existing = "The system shall accept connections on port 8080."
        new = "The system shall accept connections on port 8080."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.EQUIVALENT
        assert "Same entity and same required behavior" in result.explanation

    def test_equivalent_port_reject(self) -> None:
        """Test equivalent port reject behaviors."""
        existing = "The system shall reject connections on port 8080."
        new = "The system shall reject connections on port 8080."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.EQUIVALENT

    def test_equivalent_channel_enable(self) -> None:
        """Test equivalent channel enable behaviors."""
        existing = "The system shall enable channel 5."
        new = "The system shall enable channel 5."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.EQUIVALENT

    def test_equivalent_interface_disable(self) -> None:
        """Test equivalent interface disable behaviors."""
        existing = "The system shall disable interface 0."
        new = "The system shall disable interface 0."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.EQUIVALENT

    def test_equivalent_message_id_process(self) -> None:
        """Test equivalent message id process behaviors."""
        existing = "The system shall process message ID 100."
        new = "The system shall process message ID 100."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.EQUIVALENT

    def test_conflict_port_accept_vs_reject(self) -> None:
        """Test conflict between port accept and reject."""
        existing = "The system shall accept connections on port 8080."
        new = "The system shall reject connections on port 8080."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.CONFLICT
        assert "Opposing behaviors" in result.explanation
        assert "accept" in result.explanation
        assert "reject" in result.explanation

    def test_conflict_channel_enable_vs_disable(self) -> None:
        """Test conflict between channel enable and disable."""
        existing = "The system shall enable channel 5."
        new = "The system shall disable channel 5."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.CONFLICT

    def test_conflict_interface_enable_vs_disable(self) -> None:
        """Test conflict between interface enable and disable."""
        existing = "The system shall enable interface 0."
        new = "The system shall disable interface 0."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.CONFLICT

    def test_conflict_message_id_process_vs_discard(self) -> None:
        """Test conflict between message id process and discard."""
        existing = "The system shall process message ID 100."
        new = "The system shall discard message ID 100."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.CONFLICT

    def test_compatible_different_port_identifiers(self) -> None:
        """Test compatible behaviors for different port identifiers."""
        existing = "The system shall accept connections on port 8080."
        new = "The system shall accept connections on port 9090."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.COMPATIBLE
        assert "different port identifiers" in result.explanation
        assert "8080" in result.explanation
        assert "9090" in result.explanation

    def test_compatible_different_channel_identifiers(self) -> None:
        """Test compatible behaviors for different channel identifiers."""
        existing = "The system shall enable channel 5."
        new = "The system shall enable channel 6."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.COMPATIBLE
        assert "different channel identifiers" in result.explanation

    def test_compatible_different_interface_identifiers(self) -> None:
        """Test compatible behaviors for different interface identifiers."""
        existing = "The system shall enable interface 0."
        new = "The system shall enable interface 1."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.COMPATIBLE
        assert "different interface identifiers" in result.explanation

    def test_compatible_different_message_id_identifiers(self) -> None:
        """Test compatible behaviors for different message id identifiers."""
        existing = "The system shall process message ID 100."
        new = "The system shall process message ID 200."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.COMPATIBLE
        assert "different message_id identifiers" in result.explanation

    def test_uncertain_scope_restriction(self) -> None:
        """Test uncertain when scope restriction present."""
        existing = "The system shall accept connections on port 8080."
        new = "The system shall only accept connections on port 8080."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.UNCERTAIN
        assert "Unsupported entity behavior or scope" in result.explanation

    def test_uncertain_multiple_entities(self) -> None:
        """Test uncertain when multiple entities present."""
        existing = "The system shall accept connections on port 8080 and port 9090."
        new = "The system shall accept connections on port 8080."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.UNCERTAIN

    def test_uncertain_no_matching_pattern(self) -> None:
        """Test uncertain when no matching behavior pattern."""
        existing = "The system shall listen on port 8080."
        new = "The system shall listen on port 8080."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.UNCERTAIN

    def test_uncertain_different_entity_kinds(self) -> None:
        """Test uncertain when different entity kinds."""
        existing = "The system shall accept connections on port 8080."
        new = "The system shall enable channel 5."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.UNCERTAIN
        assert "Different entity types or behavioral properties" in result.explanation

    def test_uncertain_different_properties(self) -> None:
        """Test uncertain when different behavioral properties."""
        existing = "The system shall accept connections on port 8080."
        new = "The system shall enable port 8080."
        result = analyze_entity_consistency(existing, new)
        assert result.finding == EntityFinding.UNCERTAIN

    def test_result_contains_behaviors(self) -> None:
        """Test that result contains behavior details."""
        existing = "The system shall accept connections on port 8080."
        new = "The system shall reject connections on port 8080."
        result = analyze_entity_consistency(existing, new)
        assert result.existing_behavior is not None
        assert result.new_behavior is not None
        assert result.existing_behavior.kind == "port"
        assert result.existing_behavior.identifier == "8080"
        assert result.existing_behavior.behavior == "accept"
        assert result.new_behavior.behavior == "reject"

    def test_not_applicable_result_no_behaviors(self) -> None:
        """Test that NOT_APPLICABLE result has no behaviors."""
        existing = "The system shall respond within 100 ms."
        new = "The system shall respond within 200 ms."
        result = analyze_entity_consistency(existing, new)
        assert result.existing_behavior is None
        assert result.new_behavior is None

    def test_uncertain_result_contains_behaviors(self) -> None:
        """Test that UNCERTAIN result may contain behaviors."""
        existing = "The system shall accept connections on port 8080."
        new = "The system shall only accept connections on port 8080."
        result = analyze_entity_consistency(existing, new)
        assert result.existing_behavior is not None
        assert result.new_behavior is None


class TestEntityBehaviorDataclass:
    """Tests for EntityBehavior dataclass."""

    def test_entity_behavior_fields(self) -> None:
        """Test EntityBehavior has required fields."""
        behavior = EntityBehavior(
            kind="port",
            identifier="8080",
            property_name="connection_policy",
            behavior="accept",
        )
        assert behavior.kind == "port"
        assert behavior.identifier == "8080"
        assert behavior.property_name == "connection_policy"
        assert behavior.behavior == "accept"


class TestEntityResultDataclass:
    """Tests for EntityResult dataclass."""

    def test_entity_result_fields(self) -> None:
        """Test EntityResult has required fields."""
        result = EntityResult(
            finding=EntityFinding.EQUIVALENT,
            explanation="Test explanation",
        )
        assert result.finding == EntityFinding.EQUIVALENT
        assert result.explanation == "Test explanation"
        assert result.existing_behavior is None
        assert result.new_behavior is None

    def test_entity_result_with_behaviors(self) -> None:
        """Test EntityResult with behaviors."""
        behavior = EntityBehavior(
            kind="port",
            identifier="8080",
            property_name="connection_policy",
            behavior="accept",
        )
        result = EntityResult(
            finding=EntityFinding.EQUIVALENT,
            explanation="Test explanation",
            existing_behavior=behavior,
            new_behavior=behavior,
        )
        assert result.existing_behavior == behavior
        assert result.new_behavior == behavior


class TestEntityFindingEnum:
    """Tests for EntityFinding enum."""

    def test_entity_finding_values(self) -> None:
        """Test EntityFinding enum values."""
        assert EntityFinding.EQUIVALENT.value == "equivalent"
        assert EntityFinding.CONFLICT.value == "conflict"
        assert EntityFinding.COMPATIBLE.value == "compatible"
        assert EntityFinding.UNCERTAIN.value == "uncertain"
        assert EntityFinding.NOT_APPLICABLE.value == "not_applicable"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
