import pytest

from memorch.harnesses.payload import as_str, first_non_empty, is_bypassed, is_truthy


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", " TRUE ", "Yes"])
def test_is_bypassed_truthy_env_values(value: str) -> None:
    assert is_bypassed({"MEMORCH_BYPASS": value}) is True


@pytest.mark.parametrize("value", ["0", "false", "", "off"])
def test_is_bypassed_non_truthy_env_values(value: str) -> None:
    assert is_bypassed({"MEMORCH_BYPASS": value}) is False


def test_is_bypassed_missing_env_var() -> None:
    assert is_bypassed({}) is False


def test_as_str_string_unchanged() -> None:
    assert as_str("hello") == "hello"


def test_as_str_none_is_empty() -> None:
    assert as_str(None) == ""


def test_as_str_other_values_stringified() -> None:
    assert as_str(42) == "42"
    assert as_str(1.5) == "1.5"


@pytest.mark.parametrize("value", ["1", "true", "yes", "on", " TRUE ", True, 1])
def test_is_truthy_truthy_values(value: object) -> None:
    assert is_truthy(value) is True


@pytest.mark.parametrize("value", ["0", "false", "", "off", None, False, 0])
def test_is_truthy_falsy_values(value: object) -> None:
    assert is_truthy(value) is False


def test_first_non_empty_returns_first_truthy_value_as_str() -> None:
    assert first_non_empty("", None, "second", "third") == "second"


def test_first_non_empty_skips_empty_string_values() -> None:
    assert first_non_empty("", "value") == "value"


def test_first_non_empty_no_values_is_empty() -> None:
    assert first_non_empty() == ""
    assert first_non_empty("", None, 0, False) == ""


def test_first_non_empty_stringifies_non_string_value() -> None:
    assert first_non_empty(None, 42) == "42"
