"""Two comparisons: chosen settings, pairing and the conditions they must hold."""
import pytest

from netzero.two_comparisons import CANDIDATES, SEEN, TEST, TRAIN, check_chosen, choose, compare

A, B = "strength 8", "strength 1"


def row(site, setting, co2, danger, seed=0):
    return {"site": site, "seed": seed, "setting": setting, "co2_kg": co2, "kwh": co2, "danger_h": danger}


def test_test_months_were_never_used_before():
    assert len(TEST) == len(set(TEST)) == 18
    assert not any(month in SEEN[site] for site, month in TEST) and all(m in SEEN[s] for s, m in TRAIN)


@pytest.mark.parametrize("chosen", [{}, {"saving": A}, {"saving": A, "protecting": None}, {"saving": A, "protecting": "x"}])
def test_a_missing_or_unknown_mode_stops_before_any_run(chosen):
    with pytest.raises(ValueError):
        check_chosen(chosen)


def test_both_modes_may_share_a_setting_and_keep_their_names():
    rows = [row("jeju 2 normal", "original", 100, 10), row("jeju 2 normal", A, 80, 12)]
    out = compare(rows, {"saving": A, "protecting": A})
    assert out["saving"]["setting"] == out["protecting"]["setting"] == A
    assert out["saving"]["co2_change_pct"] == pytest.approx(-20)
    assert out["saving"]["held"] == [] and out["protecting"]["held"] == ["jeju 2 normal"]


def test_a_missing_run_is_an_error():
    with pytest.raises(KeyError):
        compare([row("jeju 2 normal", "original", 100, 10)], {"saving": A, "protecting": B})


def test_choice_needs_the_condition_at_both_sites():
    rows = []
    for site in ("jeju 1 normal", "danang 8 normal"):
        rows.append(row(site, "original", 100, 10))
        for c in CANDIDATES:
            rows.append(row(site, c, 150, 20))
    def put(site, setting, co2, danger):
        next(r for r in rows if (r["site"], r["setting"]) == (site, setting)).update(co2_kg=co2, danger_h=danger)
    put("jeju 1 normal", A, 50, 5), put("danang 8 normal", A, 50, 11)      # cheapest, but one site is in danger longer
    put("jeju 1 normal", "strength 4", 70, 5), put("danang 8 normal", "strength 4", 70, 9)
    put("jeju 1 normal", B, 101, 1), put("danang 8 normal", B, 101, 1)
    assert choose(rows) == {"saving": "strength 4", "protecting": B}
