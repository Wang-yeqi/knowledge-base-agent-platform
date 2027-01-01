import pytest

from app.services.tools import safe_calc


def test_calculator_basic_priority() -> None:
    assert safe_calc("2 + 3 * 4") == 14


def test_calculator_power() -> None:
    assert safe_calc("2 ** 3") == 8


def test_calculator_rejects_unknown_code() -> None:
    with pytest.raises(ValueError):
        safe_calc("__import__('os').system('dir')")
