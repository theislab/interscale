"""``--set KEY=VALUE`` applies invocation-level overrides on top of the resolved config.

This is what lets several model arms share one sweep yaml: a value that belongs to one
invocation (``type_gex_embedding`` for the GlobalModel arm) does not need a config file of
its own.
"""

import pytest

from interscale.config.cli import parse_overrides


def test_values_are_typed_not_left_as_strings():
    # yacs type-checks against the existing value, so "0.003" as a string would be rejected.
    flat = parse_overrides(["optim.lr=0.003", "optim.n_epochs=200", "wandb.use=false"])
    assert flat == ["optim.lr", 0.003, "optim.n_epochs", 200, "wandb.use", False]
    assert isinstance(flat[1], float)
    assert isinstance(flat[3], int)
    assert isinstance(flat[5], bool)


def test_strings_stay_strings():
    assert parse_overrides(["model.global_component.parameters.type_gex_embedding=PCA"]) == [
        "model.global_component.parameters.type_gex_embedding",
        "PCA",
    ]


def test_none_round_trips():
    # The CombinedModel arm needs type_gex_embedding back at None.
    assert parse_overrides(["model.global_component.parameters.type_gex_embedding=null"])[1] is None


def test_repeatable():
    assert len(parse_overrides(["a=1", "b=2", "c=3"])) == 6


def test_empty_is_empty():
    assert parse_overrides(None) == []
    assert parse_overrides([]) == []


def test_value_may_contain_equals():
    # partition on the FIRST '=', so a value with '=' in it survives.
    assert parse_overrides(["dataset.name=a=b"]) == ["dataset.name", "a=b"]


def test_missing_equals_is_rejected():
    with pytest.raises(ValueError):
        parse_overrides(["optim.lr"])


def test_fail_hook_is_called_and_still_stops_bad_input():
    # In the CLI, `fail` is parser.error(), which exits -- so the raise below is never reached.
    # If a caller passes a hook that returns, the ValueError still stops the bad pair from
    # being silently dropped.
    called = []
    with pytest.raises(ValueError):
        parse_overrides(["bad"], fail=called.append)
    assert called and "KEY=VALUE" in called[0]
