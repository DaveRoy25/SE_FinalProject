"""
Unit Normalization for Requirement Consistency.

This module provides unit conversion and normalization for numerical
requirements. It uses Fraction-based arithmetic for exact rational
number precision.

Supported dimensions:
- Time: ns, us, µs, μs, ms, s, min, h
- Data size (decimal): B, KB, MB, GB, TB
- Data size (binary): KiB, MiB, GiB, TiB
- Frequency: Hz, kHz, MHz, GHz
- Temperature (absolute): K, °C, °F
- Percentage: %
- Count: count

Limitations:
- Absolute temperature only: The temperature conversions treat all
  values as absolute temperatures (thermodynamic temperature).
  Temperature intervals/deltas (e.g., "a 10 °C increase") require
  different conversion logic and are not supported by normalize_quantity().
  For interval conversions, a separate API would be needed.
- Single-quantity normalization: Range extraction and interval
  construction are handled by higher-level constraint analysis.
- Case-sensitive unit symbols: Unit symbols like "KB" vs "kB" are
  treated as distinct. Aliases are case-insensitive but canonical
  symbols preserve case.
"""

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class Unit:
    dimension: str
    canonical_unit: str
    factor: Fraction = Fraction(1)
    offset: Fraction = Fraction(0)


UNITS = {
    # Time
    "ns": Unit("time", "s", Fraction(1, 10**9)),
    "us": Unit("time", "s", Fraction(1, 10**6)),
    "µs": Unit("time", "s", Fraction(1, 10**6)),
    "μs": Unit("time", "s", Fraction(1, 10**6)),
    "ms": Unit("time", "s", Fraction(1, 1000)),
    "s": Unit("time", "s"),
    "min": Unit("time", "s", Fraction(60)),
    "h": Unit("time", "s", Fraction(3600)),
    # Decimal data size
    "B": Unit("data_size", "B"),
    "KB": Unit("data_size", "B", Fraction(1000)),
    "MB": Unit("data_size", "B", Fraction(1000**2)),
    "GB": Unit("data_size", "B", Fraction(1000**3)),
    "TB": Unit("data_size", "B", Fraction(1000**4)),
    # Binary data size
    "KiB": Unit("data_size", "B", Fraction(1024)),
    "MiB": Unit("data_size", "B", Fraction(1024**2)),
    "GiB": Unit("data_size", "B", Fraction(1024**3)),
    "TiB": Unit("data_size", "B", Fraction(1024**4)),
    # Frequency
    "Hz": Unit("frequency", "Hz"),
    "kHz": Unit("frequency", "Hz", Fraction(1000)),
    "MHz": Unit("frequency", "Hz", Fraction(1000**2)),
    "GHz": Unit("frequency", "Hz", Fraction(1000**3)),
    # Absolute temperature
    "K": Unit("temperature", "K"),
    "°C": Unit(
        "temperature",
        "K",
        offset=Fraction("273.15"),
    ),
    "°F": Unit(
        "temperature",
        "K",
        factor=Fraction(5, 9),
        offset=Fraction("273.15") - 32 * Fraction(5, 9),
    ),
    # Percentage and count
    "%": Unit("percentage", "%"),
    "count": Unit("count", "count"),
}


ALIASES = {
    "nanosecond": "ns",
    "nanoseconds": "ns",
    "microsecond": "us",
    "microseconds": "us",
    "millisecond": "ms",
    "milliseconds": "ms",
    "second": "s",
    "seconds": "s",
    "minute": "min",
    "minutes": "min",
    "hour": "h",
    "hours": "h",
    "byte": "B",
    "bytes": "B",
    "kilobyte": "KB",
    "kilobytes": "KB",
    "megabyte": "MB",
    "megabytes": "MB",
    "gigabyte": "GB",
    "gigabytes": "GB",
    "terabyte": "TB",
    "terabytes": "TB",
    "celsius": "°C",
    "degrees celsius": "°C",
    "fahrenheit": "°F",
    "degrees fahrenheit": "°F",
    "kelvin": "K",
    "percent": "%",
}


@dataclass(frozen=True)
class NormalizedQuantity:
    value: Fraction
    dimension: str
    unit: str


def normalize_quantity(
    value: str | int | Fraction,
    unit: str,
) -> NormalizedQuantity:
    unit = unit.strip()

    # Preserve case-sensitive unit symbols.
    if unit not in UNITS:
        unit = ALIASES.get(unit.lower(), unit)

    if unit not in UNITS:
        raise ValueError(f"Unsupported unit: {unit}")

    definition = UNITS[unit]
    numeric_value = Fraction(value)

    normalized_value = numeric_value * definition.factor + definition.offset

    return NormalizedQuantity(
        value=normalized_value,
        dimension=definition.dimension,
        unit=definition.canonical_unit,
    )
