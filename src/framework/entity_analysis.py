import re
from dataclasses import dataclass

from framework.scope_analysis import IDENTIFIER_PATTERN, _normalize_kind


@dataclass(frozen=True)
class TechnicalEntity:
    kind: str
    identifier: str
    start: int
    end: int


@dataclass(frozen=True)
class EntityContext:
    entities: tuple[TechnicalEntity, ...]
    masked_text: str
    has_scope_restriction: bool


SCOPE_RESTRICTIONS = re.compile(
    r"\b(?:only|exclusively|solely|all|every|"
    r"any|none|except|unless|other|"
    r"either|neither|both|instead)\b",
    re.IGNORECASE,
)


def extract_entities(text: str) -> list[TechnicalEntity]:
    entities = []

    for match in IDENTIFIER_PATTERN.finditer(text):
        entities.append(
            TechnicalEntity(
                kind=_normalize_kind(match.group("kind")),
                identifier=match.group("identifier"),
                start=match.start("identifier"),
                end=match.end("identifier"),
            )
        )

    return entities


def analyze_entity_context(text: str) -> EntityContext:
    entities = extract_entities(text)

    masked_text = text

    for entity in reversed(entities):
        masked_text = masked_text[: entity.start] + "[ID]" + masked_text[entity.end :]

    return EntityContext(
        entities=tuple(entities),
        masked_text=masked_text,
        has_scope_restriction=bool(SCOPE_RESTRICTIONS.search(text)),
    )
