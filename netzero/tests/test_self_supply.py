import pytest

from netzero.self_supply import supply


def test_without_sun_everything_is_bought():
    assert supply([1.0, 2.0], [0.0, 0.0], 5.0, 0.95) == [1.0, 2.0]


def test_surplus_is_stored_with_losses_both_ways():
    assert supply([1.0, 1.0], [2.0, 0.0], 5.0, 0.9) == pytest.approx([0.0, 1 - 0.81])


def test_a_full_battery_takes_no_more():
    assert supply([0.0, 3.0], [10.0, 0.0], 1.0, 1.0) == pytest.approx([0.0, 2.0])


def test_no_battery_uses_the_sun_only_at_once():
    assert supply([1.0, 1.0], [5.0, 0.0], 0.0, 0.95) == [0.0, 1.0]
