"""The file the screens read says what the simulator settled."""
import copy
import json

import pytest

from hydroponic_env.rootzone import relative_humidity_pct
from netzero.criteria import Criteria
from netzero.experiment import run_physical_episode
from netzero.facility import load_facility
from netzero.fuzzy import get_crop_model
from netzero.screen_data import build, synergy, validate

FACILITY = "evaluation_greenhouse"


@pytest.fixture(scope="module")
def episode():
    return run_physical_episode(FACILITY, "A", days=1)


@pytest.fixture(scope="module")
def criteria():
    return Criteria.from_crop(get_crop_model("basil"))


@pytest.fixture(scope="module")
def data(episode, criteria):
    return build("t", "Test", [(episode, load_facility(FACILITY), "basic")], criteria)


def test_file_matches_the_episode(data, episode):
    run = json.loads(json.dumps(data, allow_nan=False))["runs"][0]
    assert data["steps"] == 96 and run["controller"] == "standard"
    assert run["cumulative"]["electricity_kwh"][-1] == pytest.approx(episode.metrics["total_load_kwh"], abs=1e-3)
    assert run["cumulative"]["co2e_kg"][-1] == pytest.approx(episode.metrics["co2e_total_kg"], abs=1e-3)
    assert run["state"]["air_c"][-1] == pytest.approx(episode.series["air_temperature"][-1], abs=1e-4)
    assert set(run["device_on"]["main_pump"]) == {1}
    # humidity is the true air state, not the noisy sensor
    last = episode.environment_trace[-1]["state"]
    assert run["state"]["rh_pct"][-1] == pytest.approx(relative_humidity_pct(
        last["air_temperature_c"], last["air_humidity_ratio_kg_kg"], 101.325), abs=1e-3)


def test_initial_state_is_the_state_before_the_first_step(data, episode):
    config, initial = episode.episode_config["config"], data["initial"]
    assert initial["air_c"] == config["initial_air_temperature_c"]
    assert initial["water_c"] == config["initial_water_temperature_c"]
    assert initial["lai"] == config["crop"]["initial_lai"]
    assert initial["do_mg_l"] == pytest.approx(config["reservoir"]["initial_do_mg_l"], abs=1e-4)
    # reset fills the house with air at the first weather point's relative humidity
    assert initial["rh_pct"] == pytest.approx(data["weather"]["rh_pct"][0], abs=1e-2)
    assert initial["dli_mol_m2"] == 0 and initial["co2_ppm"] == data["weather"]["co2_ppm"][0]
    assert data["synergy"] is None


def test_targets_follow_day_and_night(data, criteria):
    for i, sun in enumerate(data["weather"]["solar_w_m2"]):
        lo, hi = criteria.bounds["air_day" if sun > 0 else "air_night"]
        assert (data["targets"]["air_c"]["lo"][i], data["targets"]["air_c"]["hi"][i]) == (lo, hi)


def test_broken_files_are_refused(data):
    def broken(edit):
        bad = copy.deepcopy(data)
        edit(bad)
        with pytest.raises(ValueError):
            validate(bad)

    broken(lambda d: d["weather"]["air_c"].pop())
    broken(lambda d: d["runs"][0]["state"]["air_c"].__setitem__(3, float("nan")))
    broken(lambda d: d["runs"][0]["summary"].__setitem__("electricity_kwh", 0.0))
    broken(lambda d: d["runs"].append(d["runs"][0]))
    broken(lambda d: d["runs"].clear())
    broken(lambda d: d["runs"][0]["state"].__setitem__("lai", None))
    broken(lambda d: d["runs"][0]["state"].pop("lai"))
    broken(lambda d: d["runs"][0]["state"].__setitem__("co2_ppm", None))
    broken(lambda d: d["runs"][0]["device_output"].__setitem__("vent_fan", None))
    broken(lambda d: d["runs"][0]["device_on"].pop("vent_fan"))
    broken(lambda d: d["initial"].__setitem__("rh_pct", None))


def test_wrong_facility_weather_or_device_specification_is_refused(episode, criteria):
    facility = load_facility(FACILITY)
    with pytest.raises(ValueError, match="not the one that was run"):
        build("t", "Test", [(episode, facility.without("vent_fan"), "basic")], criteria)

    def second(edit):
        other = copy.deepcopy(episode)
        edit(other)
        with pytest.raises(ValueError, match="condition"):
            build("t", "Test", [(episode, facility, "basic"), (other, facility, "extended")], criteria)

    second(lambda r: r.environment_trace[5]["exogenous"]["weather"].__setitem__("solar_w_m2", 1.0))
    second(lambda r: r.environment_trace[5]["exogenous"]["weather"].__setitem__("timestamp", "x"))
    second(lambda r: r.episode_config["config"]["equipment"][0].__setitem__("rated_power_w", 1.0))


def test_runs_under_different_conditions_are_refused(episode, criteria):
    other = run_physical_episode(FACILITY, "A", days=1, aeration_scale=0.5)
    facility = load_facility(FACILITY)
    for device_set in ("basic", "extended"):
        with pytest.raises(ValueError, match="condition"):
            build("t", "Test", [(episode, facility, "basic"), (other, facility, device_set)], criteria)


def test_synergy_is_the_difference_in_differences():
    def run(controller, devices, rate, kwh, ok=True):
        return {"controller": controller, "device_set": devices, "summary": {
            "in_range_rate": rate, "electricity_kwh": kwh, "co2e_kg": kwh / 2, "safety_pass": ok}}

    runs = [run("standard", "basic", .5, 10), run("standard", "extended", .6, 16),
            run("adaptive", "basic", .5, 8), run("adaptive", "extended", .8, 9)]
    s = synergy(runs)
    assert s["in_range_pp"] == pytest.approx(20)
    assert s["electricity_saved_kwh"] == pytest.approx(5)
    assert s["co2e_saved_kg"] == pytest.approx(2.5) and s["claim_allowed"] is True
    runs[1]["summary"]["safety_pass"] = False
    assert synergy(runs)["claim_allowed"] is False
    assert synergy(runs[:3]) is None
