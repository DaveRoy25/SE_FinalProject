import re
from dataclasses import dataclass
from enum import Enum

from framework.entity_analysis import EntityContext, analyze_entity_context


class EntityFinding(Enum):
    EQUIVALENT = "equivalent"
    CONFLICT = "conflict"
    COMPATIBLE = "compatible"
    UNCERTAIN = "uncertain"
    NOT_APPLICABLE = "not_applicable"


@dataclass(frozen=True)
class EntityBehavior:
    kind: str
    identifier: str
    property_name: str
    behavior: str


@dataclass(frozen=True)
class EntityResult:
    finding: EntityFinding
    explanation: str
    existing_behavior: EntityBehavior | None = None
    new_behavior: EntityBehavior | None = None


BEHAVIOR_PATTERNS = [
    (
        "port",
        "connection_policy",
        r"The system shall (?P<behavior>accept|reject)"
        r" connections on port \[ID\]\.?",
    ),
    (
        "channel",
        "activation",
        r"The system shall (?P<behavior>enable|disable)"
        r" channel \[ID\]\.?",
    ),
    (
        "interface",
        "activation",
        r"The system shall (?P<behavior>enable|disable)"
        r" interface \[ID\]\.?",
    ),
    (
        "message_id",
        "message_handling",
        r"The system shall (?P<behavior>process|discard)"
        r" message ID \[ID\]\.?",
    ),
]


def extract_behavior(
    text: str,
    context: EntityContext | None = None,
) -> EntityBehavior | None:
    if context is None:
        context = analyze_entity_context(text)

    if len(context.entities) != 1:
        return None

    if context.has_scope_restriction:
        return None

    entity = context.entities[0]

    for kind, property_name, pattern in BEHAVIOR_PATTERNS:
        if entity.kind != kind:
            continue

        match = re.fullmatch(
            pattern,
            context.masked_text.strip(),
            re.IGNORECASE,
        )

        if match is None:
            continue

        identifier = entity.identifier

        # Ports must be valid canonical decimal port numbers.
        if kind == "port":
            try:
                port = int(identifier)
            except ValueError:
                return None

            if not 1 <= port <= 65535:
                return None

            identifier = str(port)

        # Identifier conventions for other entities
        # have not been established.
        elif len(identifier) > 1 and identifier.startswith("0"):
            return None

        return EntityBehavior(
            kind=kind,
            identifier=identifier,
            property_name=property_name,
            behavior=match.group("behavior").lower(),
        )

    return None


def analyze_entity_consistency(
    existing: str,
    new: str,
) -> EntityResult:

    existing_context = analyze_entity_context(existing)
    new_context = analyze_entity_context(new)

    if not existing_context.entities and not new_context.entities:
        return EntityResult(
            EntityFinding.NOT_APPLICABLE,
            "No supported technical identifiers detected.",
        )

    a = extract_behavior(existing, existing_context)
    b = extract_behavior(new, new_context)

    if a is None or b is None:
        return EntityResult(
            EntityFinding.UNCERTAIN,
            "Unsupported entity behavior or scope.",
            existing_behavior=a,
            new_behavior=b,
        )

    if a.kind != b.kind or a.property_name != b.property_name:
        return EntityResult(
            EntityFinding.UNCERTAIN,
            "Different entity types or behavioral properties.",
            existing_behavior=a,
            new_behavior=b,
        )

    if a.identifier != b.identifier:
        return EntityResult(
            EntityFinding.COMPATIBLE,
            f"Supported local behaviors refer to different "
            f"{a.kind} identifiers: "
            f"{a.identifier} and {b.identifier}.",
            existing_behavior=a,
            new_behavior=b,
        )

    if a.behavior == b.behavior:
        return EntityResult(
            EntityFinding.EQUIVALENT,
            "Same entity and same required behavior.",
            existing_behavior=a,
            new_behavior=b,
        )

    return EntityResult(
        EntityFinding.CONFLICT,
        f"Opposing behaviors '{a.behavior}' and '{b.behavior}' "
        f"apply to the same {a.kind} {a.identifier}.",
        existing_behavior=a,
        new_behavior=b,
    )
