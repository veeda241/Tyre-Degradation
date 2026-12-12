"""Regression tests for race-weekend isolation."""
from importlib import import_module

import pytest

split = import_module("src.3_dataset").split_stints_by_event


@pytest.mark.parametrize("holdout", [["sPa"], ["Monza"], ["Spa", "Imola"]])
def test_whole_weekend_holdout(holdout):
    stints = [{"event": name} for name in ("Imola", "Spa", "Imola", "Spa")]
    train, validation = split(stints, holdout)
    assert train == [stints[0], stints[2]]
    assert validation == [stints[1], stints[3]]


def test_single_weekend_preserves_order():
    stints = [{"event": "Spa", "id": i} for i in range(5)]
    train, validation = split(stints, ["Spa"])
    assert train == stints[:4]
    assert validation == stints[4:]
