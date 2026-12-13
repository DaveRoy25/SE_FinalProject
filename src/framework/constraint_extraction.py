import re
from dataclasses import dataclass
from fractions import Fraction

from framework.unit_normalization import (
    ALIASES,
    UNITS,
    normalize_quantity,
)


@dataclass(frozen=True)
class ExtractedConstraint:
    operator: str
    value: Fraction
    unit: str | None
    source_text: str
    start: int
    end: int
    second_value: Fraction | None = None


NUMBER = (
    r"[+-]?"
    r"(?:"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r"|\.\d+"
    r")"
    r"(?:[eE][+-]?\d+)?"
)

# Longer expressions must be matched first.
unit_symbols = sorted(UNITS, key=len, reverse=True)
unit_aliases = sorted(ALIASES, key=len, reverse=True)

symbols_pattern = "|".join(re.escape(unit) for unit in unit_symbols)

aliases_pattern = "|".join(re.escape(unit) for unit in unit_aliases)

UNIT = (
    rf"(?:{symbols_pattern}|(?i:{aliases_pattern}))"
    rf"(?!\w)"
)


OPERATOR_PATTERNS = [
    (
        "<=",
        r"(?i:\b(?:not greater than|not more than|"
        r"at most|not exceed|no more than|within|maximum of|up to)\b)",
    ),
    (
        ">=",
        r"(?i:\b(?:not less than|not below|"
        r"at least|no less than|minimum of)\b)",
    ),
    ("<", r"(?i:\b(?:less than|fewer than|below)\b)"),
    (">", r"(?i:\b(?:greater than|more than|above)\b)"),
    ("=", r"(?i:\bexactly\b)"),
    ("<=", r"<=|≤"),
    (">=", r">=|≥"),
    ("<", r"<(?!=)"),
    (">", r">(?!=)"),
    ("=", r"(?<![<>=!])=(?!=)"),
    # Relative-change operators (extracted but rejected in validation)
    ("+", r"(?i:\b(?:increase|rise|gain)\s+by\b)"),
    ("-", r"(?i:\b(?:decrease|drop|reduce)\s+by\b)"),
    ("+", r"(?i:\b(?:change|vary|delta)\s+by\b)"),
]


def clean_number(value: str) -> str:
    return value.replace(",", "")


def _extract_constraints(text: str) -> list[ExtractedConstraint]:
    results = []

    # Range expressions, including units after either value.
    range_pattern = (
        rf"(?i:\bbetween)\s+"
        rf"(?P<first>{NUMBER})"
        rf"(?:\s*(?P<unit_a>{UNIT}))?"
        rf"\s+(?i:and)\s+"
        rf"(?P<second>{NUMBER})"
        rf"(?:\s*(?P<unit_b>{UNIT}))?"
        rf"(?!\d|[.,]\d|[eE][+-]?\d)"
    )

    for match in re.finditer(range_pattern, text):
        first = clean_number(match.group("first"))
        second = clean_number(match.group("second"))

        unit_a = match.group("unit_a")
        unit_b = match.group("unit_b")

        # A trailing unit may apply to both range endpoints.
        unit_a = unit_a or unit_b
        unit_b = unit_b or unit_a

        if unit_a and unit_b:
            a = normalize_quantity(first, unit_a)
            b = normalize_quantity(second, unit_b)

            if a.dimension != b.dimension:
                raise UnsupportedConstraintError("Range endpoints have incompatible dimensions.")

            value_a = a.value
            value_b = b.value
            unit = a.unit
        else:
            value_a = Fraction(first)
            value_b = Fraction(second)
            unit = None

        # Reject reversed numerical ranges.
        if value_a > value_b:
            raise UnsupportedConstraintError("Reversed range: lower bound exceeds upper bound.")

        results.append(
            ExtractedConstraint(
                operator="range",
                value=value_a,
                second_value=value_b,
                unit=unit,
                source_text=match.group(),
                start=match.start(),
                end=match.end(),
            )
        )

    # Single-bound expressions
    for operator, expression in OPERATOR_PATTERNS:
        pattern = (
            rf"(?:{expression})\s*"
            rf"(?P<value>{NUMBER})"
            rf"(?:\s*(?P<unit>{UNIT}))?"
            rf"(?!\d|[.,]\d|[eE][+-]?\d)"
        )

        for match in re.finditer(pattern, text):
            # Avoid extracting overlapping expressions.
            if any(match.start() < item.end and match.end() > item.start for item in results):
                continue

            raw_value = clean_number(match.group("value"))
            raw_unit = match.group("unit")

            if raw_unit:
                quantity = normalize_quantity(raw_value, raw_unit)
                value = quantity.value
                unit = quantity.unit
            else:
                value = Fraction(raw_value)
                unit = None

            results.append(
                ExtractedConstraint(
                    operator=operator,
                    value=value,
                    unit=unit,
                    source_text=match.group(),
                    start=match.start(),
                    end=match.end(),
                )
            )

    return sorted(results, key=lambda item: item.start)


class UnsupportedConstraintError(ValueError):
    pass


COUNT_PROPERTIES = re.compile(
    r"^(?:simultaneous\s+|active\s+)?"
    r"(?:connections?|sessions?|users?|"
    r"requests?|threads?|processes?|"
    r"messages?|records?|files?|items?)\b",
    re.IGNORECASE,
)


def validate_extraction(
    text: str,
    constraint: ExtractedConstraint,
) -> None:
    remaining = text[constraint.end :].lstrip()
    preceding = text[: constraint.start].rstrip()

    # Unsupported negation outside the extracted operator.
    if re.search(r"\b(?:not|never|no)\s*$", preceding, re.I):
        raise UnsupportedConstraintError("Unsupported negated comparison.")

    # Reject compound units and incomplete numerical expressions.
    if re.match(r"(?:[/^*]|\d|[.,]\d)", remaining):
        raise UnsupportedConstraintError("Unsupported unit or incomplete numerical expression.")

    # Reject textual compound units (e.g., "per second", "per minute").
    if re.match(r"(?i:\bper\s+\w+)", remaining):
        raise UnsupportedConstraintError("Textual compound units are not supported.")

    # Reject explicit alternative numerical values.
    if re.match(
        r"^(?:or|and)\s+[+-]?\d",
        remaining,
        re.I,
    ):
        raise UnsupportedConstraintError("Alternative or compound numerical values.")

    # Reject relative-change operators (+/-) regardless of unit.
    if constraint.operator in ("+", "-"):
        raise UnsupportedConstraintError("Temperature differences are not yet supported.")

    # Unitless quantities and explicit "count" units are initially supported only
    # for recognizable count properties.
    is_count_unit = constraint.unit == "count" or constraint.unit is None
    if is_count_unit:
        if constraint.unit is None and not COUNT_PROPERTIES.match(remaining):
            raise UnsupportedConstraintError("Unrecognized unit or unitless quantity.")

        values = [constraint.value]

        if constraint.second_value is not None:
            values.append(constraint.second_value)

        if any(value.denominator != 1 for value in values):
            raise UnsupportedConstraintError("Fractional count constraint.")

        if any(value < 0 for value in values):
            raise UnsupportedConstraintError("Negative count constraint.")

        if constraint.operator in ("<", ">"):
            raise UnsupportedConstraintError("Exclusive integer bounds are not yet supported.")

    # A temperature difference requires a different conversion
    # from an absolute temperature.
    if constraint.unit == "K":
        if re.search(
            r"\b(?:increase|decrease|difference|"
            r"change|rise|drop|variation|delta)\b",
            text,
            re.I,
        ):
            raise UnsupportedConstraintError("Temperature differences are not yet supported.")

    # Explicitly qualified range endpoints require
    # additional boundary interpretation.
    if constraint.operator == "range":
        if re.search(
            r"\b(?:exclusive|excluding|inclusive|including)\b",
            remaining,
            re.I,
        ):
            raise UnsupportedConstraintError(
                "Explicit range boundary qualifiers are not yet supported."
            )

    # Negative response durations are invalid for this property.
    if constraint.unit == "s":
        if re.search(
            r"\b(?:response time|respond within)\b",
            text,
            re.I,
        ):
            if constraint.value < 0 or (
                constraint.second_value is not None and constraint.second_value < 0
            ):
                raise UnsupportedConstraintError("Negative response duration.")


def extract_constraints(text: str) -> list[ExtractedConstraint]:
    constraints = _extract_constraints(text)

    for constraint in constraints:
        validate_extraction(text, constraint)

    return constraints
