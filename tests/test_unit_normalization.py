"""Tests for the Unit Normalization module."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from fractions import Fraction

import pytest

from framework.unit_normalization import (
    ALIASES,
    UNITS,
    Unit,
    normalize_quantity,
)


class TestUnitDefinitions:
    """Tests for unit definitions and structure."""

    def test_time_units_exist(self) -> None:
        """Time units are defined."""
        assert "ns" in UNITS
        assert "us" in UNITS
        assert "µs" in UNITS
        assert "μs" in UNITS
        assert "ms" in UNITS
        assert "s" in UNITS
        assert "min" in UNITS
        assert "h" in UNITS

    def test_data_size_decimal_units_exist(self) -> None:
        """Decimal data size units are defined."""
        assert "B" in UNITS
        assert "KB" in UNITS
        assert "MB" in UNITS
        assert "GB" in UNITS
        assert "TB" in UNITS

    def test_data_size_binary_units_exist(self) -> None:
        """Binary data size units are defined."""
        assert "KiB" in UNITS
        assert "MiB" in UNITS
        assert "GiB" in UNITS
        assert "TiB" in UNITS

    def test_frequency_units_exist(self) -> None:
        """Frequency units are defined."""
        assert "Hz" in UNITS
        assert "kHz" in UNITS
        assert "MHz" in UNITS
        assert "GHz" in UNITS

    def test_temperature_units_exist(self) -> None:
        """Temperature units are defined."""
        assert "K" in UNITS
        assert "°C" in UNITS
        assert "°F" in UNITS

    def test_percentage_and_count_units_exist(self) -> None:
        """Percentage and count units are defined."""
        assert "%" in UNITS
        assert "count" in UNITS

    def test_unit_dimensions_correct(self) -> None:
        """Unit dimensions are correctly assigned."""
        assert UNITS["s"].dimension == "time"
        assert UNITS["B"].dimension == "data_size"
        assert UNITS["Hz"].dimension == "frequency"
        assert UNITS["K"].dimension == "temperature"
        assert UNITS["%"].dimension == "percentage"
        assert UNITS["count"].dimension == "count"

    def test_unit_canonical_units_correct(self) -> None:
        """Canonical units are correctly assigned."""
        assert UNITS["ns"].canonical_unit == "s"
        assert UNITS["KB"].canonical_unit == "B"
        assert UNITS["MHz"].canonical_unit == "Hz"
        assert UNITS["°C"].canonical_unit == "K"
        assert UNITS["%"].canonical_unit == "%"

    def test_unit_factors_correct(self) -> None:
        """Unit conversion factors are correct."""
        from fractions import Fraction

        assert UNITS["ns"].factor == Fraction(1, 10**9)
        assert UNITS["ms"].factor == Fraction(1, 1000)
        assert UNITS["min"].factor == Fraction(60)
        assert UNITS["h"].factor == Fraction(3600)
        assert UNITS["KB"].factor == Fraction(1000)
        assert UNITS["MB"].factor == Fraction(1000**2)
        assert UNITS["KiB"].factor == Fraction(1024)
        assert UNITS["MiB"].factor == Fraction(1024**2)
        assert UNITS["kHz"].factor == Fraction(1000)
        assert UNITS["MHz"].factor == Fraction(1000**2)

    def test_temperature_offsets_correct(self) -> None:
        """Temperature unit offsets are correct."""
        from fractions import Fraction

        assert UNITS["K"].offset == Fraction(0)
        assert UNITS["°C"].offset == Fraction("273.15")
        # °F: (F - 32) * 5/9 + 273.15 = F * 5/9 + 273.15 - 32*5/9
        expected_f_offset = Fraction("273.15") - 32 * Fraction(5, 9)
        assert UNITS["°F"].offset == expected_f_offset
        assert UNITS["°F"].factor == Fraction(5, 9)

    def test_aliases_exist(self) -> None:
        """Common aliases are defined."""
        assert "second" in ALIASES
        assert "seconds" in ALIASES
        assert "millisecond" in ALIASES
        assert "milliseconds" in ALIASES
        assert "minute" in ALIASES
        assert "minutes" in ALIASES
        assert "hour" in ALIASES
        assert "hours" in ALIASES
        assert "byte" in ALIASES
        assert "bytes" in ALIASES
        assert "kilobyte" in ALIASES
        assert "megabyte" in ALIASES
        assert "gigabyte" in ALIASES
        assert "terabyte" in ALIASES
        assert "celsius" in ALIASES
        assert "degrees celsius" in ALIASES
        assert "fahrenheit" in ALIASES
        assert "degrees fahrenheit" in ALIASES
        assert "kelvin" in ALIASES
        assert "percent" in ALIASES


class TestNormalizeQuantity:
    """Tests for normalize_quantity function."""

    def test_normalize_time_seconds(self) -> None:
        """Normalize seconds to canonical unit."""
        result = normalize_quantity(10, "s")
        assert result.value == 10
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_time_milliseconds(self) -> None:
        """Normalize milliseconds to seconds."""
        result = normalize_quantity(1000, "ms")
        assert result.value == 1
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_time_microseconds(self) -> None:
        """Normalize microseconds to seconds."""
        result = normalize_quantity(1_000_000, "us")
        assert result.value == 1
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_time_nanoseconds(self) -> None:
        """Normalize nanoseconds to seconds."""
        result = normalize_quantity(1_000_000_000, "ns")
        assert result.value == 1
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_time_minutes(self) -> None:
        """Normalize minutes to seconds."""
        result = normalize_quantity(1, "min")
        assert result.value == 60
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_time_hours(self) -> None:
        """Normalize hours to seconds."""
        result = normalize_quantity(1, "h")
        assert result.value == 3600
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_data_size_bytes(self) -> None:
        """Normalize bytes to canonical unit."""
        result = normalize_quantity(100, "B")
        assert result.value == 100
        assert result.dimension == "data_size"
        assert result.unit == "B"

    def test_normalize_data_size_kilobytes(self) -> None:
        """Normalize kilobytes to bytes."""
        result = normalize_quantity(1, "KB")
        assert result.value == 1000
        assert result.dimension == "data_size"
        assert result.unit == "B"

    def test_normalize_data_size_megabytes(self) -> None:
        """Normalize megabytes to bytes."""
        result = normalize_quantity(1, "MB")
        assert result.value == 1_000_000
        assert result.dimension == "data_size"
        assert result.unit == "B"

    def test_normalize_data_size_kibibytes(self) -> None:
        """Normalize kibibytes to bytes."""
        result = normalize_quantity(1, "KiB")
        assert result.value == 1024
        assert result.dimension == "data_size"
        assert result.unit == "B"

    def test_normalize_data_size_mebibytes(self) -> None:
        """Normalize mebibytes to bytes."""
        result = normalize_quantity(1, "MiB")
        assert result.value == 1024 * 1024
        assert result.dimension == "data_size"
        assert result.unit == "B"

    def test_normalize_frequency_hz(self) -> None:
        """Normalize Hz to canonical unit."""
        result = normalize_quantity(1000, "Hz")
        assert result.value == 1000
        assert result.dimension == "frequency"
        assert result.unit == "Hz"

    def test_normalize_frequency_khz(self) -> None:
        """Normalize kHz to Hz."""
        result = normalize_quantity(1, "kHz")
        assert result.value == 1000
        assert result.dimension == "frequency"
        assert result.unit == "Hz"

    def test_normalize_frequency_mhz(self) -> None:
        """Normalize MHz to Hz."""
        result = normalize_quantity(1, "MHz")
        assert result.value == 1_000_000
        assert result.dimension == "frequency"
        assert result.unit == "Hz"

    def test_normalize_temperature_kelvin(self) -> None:
        """Normalize Kelvin to canonical unit."""
        result = normalize_quantity(300, "K")
        assert result.value == 300
        assert result.dimension == "temperature"
        assert result.unit == "K"

    def test_normalize_temperature_celsius(self) -> None:
        """Normalize Celsius to Kelvin."""
        result = normalize_quantity(0, "°C")
        assert result.value == Fraction("273.15")
        assert result.dimension == "temperature"
        assert result.unit == "K"

    def test_normalize_temperature_fahrenheit(self) -> None:
        """Normalize Fahrenheit to Kelvin."""
        result = normalize_quantity(32, "°F")
        assert result.value == Fraction("273.15")
        assert result.dimension == "temperature"
        assert result.unit == "K"

    def test_normalize_temperature_fahrenheit_212(self) -> None:
        """Normalize 212°F (boiling point) to Kelvin."""
        result = normalize_quantity(212, "°F")
        assert result.value == Fraction("373.15")
        assert result.dimension == "temperature"
        assert result.unit == "K"

    def test_normalize_percentage(self) -> None:
        """Normalize percentage."""
        result = normalize_quantity(50, "%")
        assert result.value == 50
        assert result.dimension == "percentage"
        assert result.unit == "%"

    def test_normalize_count(self) -> None:
        """Normalize count."""
        result = normalize_quantity(10, "count")
        assert result.value == 10
        assert result.dimension == "count"
        assert result.unit == "count"

    def test_normalize_with_fraction_input(self) -> None:
        """Normalize with Fraction input value."""
        from fractions import Fraction

        result = normalize_quantity(Fraction(1, 2), "min")
        assert result.value == Fraction(30)
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_with_string_input(self) -> None:
        """Normalize with string input value."""
        result = normalize_quantity("1000", "ms")
        assert result.value == 1
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_with_int_input(self) -> None:
        """Normalize with int input value."""
        result = normalize_quantity(1000, "ms")
        assert result.value == 1
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_strips_whitespace(self) -> None:
        """Normalize strips whitespace from unit."""
        result = normalize_quantity(1000, "  ms  ")
        assert result.value == 1
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_case_sensitive_symbols(self) -> None:
        """Normalize preserves case-sensitive unit symbols."""
        # KB vs kB - should be different
        result_kb = normalize_quantity(1, "KB")
        assert result_kb.value == 1000

        # Test that unknown case variant raises
        with pytest.raises(ValueError, match="Unsupported unit"):
            normalize_quantity(1, "kb")

    def test_normalize_alias_resolution(self) -> None:
        """Normalize resolves aliases."""
        result = normalize_quantity(1, "second")
        assert result.value == 1
        assert result.dimension == "time"
        assert result.unit == "s"

        result = normalize_quantity(1, "milliseconds")
        assert result.value == Fraction(1, 1000)
        assert result.dimension == "time"
        assert result.unit == "s"

        result = normalize_quantity(0, "celsius")
        assert result.value == Fraction("273.15")
        assert result.dimension == "temperature"
        assert result.unit == "K"

    def test_normalize_alias_case_insensitive(self) -> None:
        """Normalize resolves aliases case-insensitively."""
        result = normalize_quantity(1, "SECOND")
        assert result.value == 1
        assert result.dimension == "time"
        assert result.unit == "s"

        result = normalize_quantity(1, "Milliseconds")
        assert result.value == Fraction(1, 1000)
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_unsupported_unit_raises(self) -> None:
        """Unsupported unit raises ValueError."""
        with pytest.raises(ValueError, match="Unsupported unit"):
            normalize_quantity(10, "invalid_unit")

        with pytest.raises(ValueError, match="Unsupported unit"):
            normalize_quantity(10, "m")  # meter not defined

        with pytest.raises(ValueError, match="Unsupported unit"):
            normalize_quantity(10, "kg")  # kilogram not defined

    def test_normalize_fraction_precision(self) -> None:
        """Normalize maintains Fraction precision."""
        from fractions import Fraction

        result = normalize_quantity(Fraction(1, 3), "min")
        assert result.value == Fraction(20)
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_zero_value(self) -> None:
        """Normalize zero value."""
        result = normalize_quantity(0, "ms")
        assert result.value == 0
        assert result.dimension == "time"
        assert result.unit == "s"

    def test_normalize_negative_value(self) -> None:
        """Normalize negative value (for temperature)."""
        result = normalize_quantity(-40, "°C")
        assert result.value == Fraction("233.15")
        assert result.dimension == "temperature"
        assert result.unit == "K"

        result = normalize_quantity(-40, "°F")
        assert result.value == Fraction("233.15")
        assert result.dimension == "temperature"
        assert result.unit == "K"

    def test_normalize_large_values(self) -> None:
        """Normalize large values."""
        result = normalize_quantity(10**12, "B")
        assert result.value == 10**12
        assert result.dimension == "data_size"
        assert result.unit == "B"

        result = normalize_quantity(1, "TB")
        assert result.value == 10**12
        assert result.dimension == "data_size"
        assert result.unit == "B"


class TestNormalizedQuantity:
    """Tests for NormalizedQuantity dataclass."""

    def test_normalized_quantity_immutable(self) -> None:
        """NormalizedQuantity is immutable (frozen dataclass)."""
        result = normalize_quantity(10, "s")
        with pytest.raises(FrozenInstanceError):  # FrozenInstanceError or AttributeError
            result.value = 20

    def test_normalized_quantity_equality(self) -> None:
        """NormalizedQuantity equality works."""
        result1 = normalize_quantity(1000, "ms")
        result2 = normalize_quantity(1, "s")
        assert result1 == result2

    def test_normalized_quantity_repr(self) -> None:
        """NormalizedQuantity has readable repr."""
        result = normalize_quantity(1000, "ms")
        repr_str = repr(result)
        assert "NormalizedQuantity" in repr_str
        assert "value=Fraction(1, 1)" in repr_str
        assert "dimension='time'" in repr_str
        assert "unit='s'" in repr_str


class TestUnitDataclass:
    """Tests for Unit dataclass."""

    def test_unit_immutable(self) -> None:
        """Unit is immutable (frozen dataclass)."""
        unit = Unit("time", "s", 1, 0)
        with pytest.raises(FrozenInstanceError):  # FrozenInstanceError or AttributeError
            unit.factor = 2

    def test_unit_defaults(self) -> None:
        """Unit defaults work correctly."""
        unit = Unit("time", "s")
        assert unit.factor == 1
        assert unit.offset == 0

    def test_unit_equality(self) -> None:
        """Unit equality works."""
        unit1 = Unit("time", "s", 1, 0)
        unit2 = Unit("time", "s", 1, 0)
        assert unit1 == unit2


class TestTemperatureLimitations:
    """Tests documenting temperature conversion limitations."""

    def test_absolute_temperature_conversion(self) -> None:
        """Equivalent absolute temperatures normalize exactly."""
        result_k = normalize_quantity(0, "K")
        result_c = normalize_quantity("-273.15", "°C")
        result_f = normalize_quantity("-459.67", "°F")

        assert result_k == result_c == result_f
        assert result_k.value == Fraction(0)

    def test_celsius_to_kelvin_offset_only(self) -> None:
        """Celsius to Kelvin uses offset only (factor=1)."""
        # 100 °C = 373.15 K (not 100 * 1 + 273.15 = 373.15)
        result = normalize_quantity(100, "°C")
        assert result.value == Fraction("373.15")

    def test_fahrenheit_to_kelvin_factor_and_offset(self) -> None:
        """Fahrenheit to Kelvin uses both factor and offset."""
        # 212 °F = 373.15 K
        # (212 - 32) * 5/9 + 273.15 = 180 * 5/9 + 273.15 = 100 + 273.15 = 373.15
        result = normalize_quantity(212, "°F")
        assert result.value == Fraction("373.15")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
