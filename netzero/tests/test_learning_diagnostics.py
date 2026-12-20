"""08 학습 신뢰성: 출력 변동 부족과 예측식 표현력 부족을 나눠 진단한다."""
import math

import numpy as np
import pytest

from netzero.facility import Device, Facility
from netzero.model import LearnedDynamics


def _facility(devices):
    return Facility(facility_id="t", name="t", description="", step_minutes=60,
                    devices=[Device.from_dict(d) for d in devices])


DOSER = {"id": "doser", "functions": ["ec_up"], "levels": [0, 1], "unit": "min",
         "effects": {"EC": {"model": "direct", "prior": 0.01}}}
DOSER_B = dict(DOSER, id="doser_b")


def _x(ec, wt=24.0):
    return {"water_temperature": wt, "flow_ratio": 1.0, "EC": ec, "turbidity": 0.2}


def _feed(model, n, control_at, ec_step, rng=None):
    rng = rng or np.random.default_rng(0)
    ec = 1.3
    for k in range(n):
        u = control_at(k)
        nxt = ec + ec_step(u, ec) + float(rng.normal(0, 0.005))
        model.update(_x(ec), u, 20.0, 0.0, _x(nxt))
        ec = nxt


def test_constant_output_is_reported_as_no_variation_not_as_a_model_error():
    model = LearnedDynamics(_facility([DOSER]))
    _feed(model, 60, lambda k: {"doser": 1.0}, lambda u, ec: 0.02 * u["doser"] - 0.015)
    d = model.diagnostics()["EC"]
    assert d["features"]["doser"]["status"] == "no_variation"     # always on: indistinguishable from bias
    assert d["expressiveness"] == "inputs_do_not_vary"
    assert d["updates"] == 60


def test_varying_output_is_identifiable_and_linear_data_fits():
    model = LearnedDynamics(_facility([DOSER]))
    _feed(model, 80, lambda k: {"doser": float(k % 2)}, lambda u, ec: 0.02 * u["doser"] - 0.005)
    d = model.diagnostics()["EC"]
    assert d["features"]["doser"]["status"] == "identifiable"
    assert d["expressiveness"] == "ok"
    assert d["features"]["doser"]["coefficient"] == pytest.approx(0.02, abs=0.004)


def test_a_form_the_model_cannot_express_is_flagged_while_inputs_vary():
    model = LearnedDynamics(_facility([DOSER]))
    # the dose effect changes sign with EC and EC reverts to a set point: neither is in phi
    _feed(model, 120, lambda k: {"doser": float(k % 3 == 0)},
          lambda u, ec: 0.2 * u["doser"] * math.cos(30.0 * ec) - 0.3 * (ec - 1.3))
    d = model.diagnostics()["EC"]
    assert d["features"]["doser"]["status"] == "identifiable"
    assert d["expressiveness"] == "suspect"


def test_duplicate_features_are_reported_as_collinear():
    model = LearnedDynamics(_facility([DOSER, DOSER_B]))
    _feed(model, 60, lambda k: {"doser": float(k % 2), "doser_b": float(k % 2)},
          lambda u, ec: 0.02 * u["doser"] - 0.005)
    d = model.diagnostics()["EC"]
    assert d["features"]["doser"]["status"] == "collinear:doser_b"
    assert d["features"]["doser_b"]["status"] == "collinear:doser"
    assert d["collinear"][0][2] == pytest.approx(1.0)


def test_missing_sensor_is_skipped_not_learned_as_zero():
    model = LearnedDynamics(_facility([DOSER]))
    before = model.coefficients()["EC"]
    nxt = _x(1.4)
    del nxt["EC"]
    model.update(_x(1.3), {"doser": 1.0}, 20.0, 0.0, nxt)
    model.update(_x(float("nan")), {"doser": 1.0}, 20.0, 0.0, _x(1.4))
    d = model.diagnostics()
    assert d["EC"]["missing"] == 2 and d["EC"]["updates"] == 0
    assert model.coefficients()["EC"] == before                    # nothing learned from a missing value
    assert d["water_temperature"]["updates"] == 2                  # the other variables still learn
    model.note_skipped("invalid_observation")
    assert model.diagnostics()["_transitions"]["skipped"] == {"invalid_observation": 1}


def test_no_new_observation_after_a_change_keeps_the_prior_and_says_so():
    model = LearnedDynamics(_facility([DOSER]))
    _feed(model, 40, lambda k: {"doser": float(k % 2)}, lambda u, ec: 0.02 * u["doser"] - 0.005)
    learned = model.coefficients()["EC"]["doser"]
    model.rebuild(_facility([DOSER, DOSER_B]))                     # hardware change
    d = model.diagnostics()["EC"]
    assert d["features"]["doser_b"]["status"] == "no_data_since_change"
    assert d["features"]["doser_b"]["coefficient"] == pytest.approx(0.01)   # still the prior
    assert d["features"]["doser"]["status"] == "no_data_since_change"     # statistics restart at the change
    assert model.coefficients()["EC"]["doser"] == learned                  # the learned value is kept
    assert d["expressiveness"] == "insufficient_data"


def test_controller_counts_transitions_skipped_for_invalid_sensors():
    from types import SimpleNamespace

    from hydroponic_env.config import netzero_facility_for_interval
    from netzero.controllers import Context, make_controller
    from netzero.facility import load_facility
    from netzero.fuzzy import get_crop_model
    from netzero.grid import load_grid

    class Obs(dict):
        valid_mask = {"water_temperature": True, "flow_ratio": True, "EC": False, "turbidity": True}

    ctrl = make_controller("C", netzero_facility_for_interval(load_facility("evaluation_greenhouse"), 15),
                           get_crop_model("basil"))
    clim = SimpleNamespace(outdoor_temp=lambda h: 20.0, sun=lambda h: 0.0)
    ctx = Context(t=0, climate=clim, grid=load_grid("kr_stylized"), time_h=0.0, step_h=0.25)
    ctrl.observe(Obs(_x(1.3)), {}, ctx, Obs(_x(1.3)))
    assert ctrl.last_update["updated"] is False
    assert ctrl.model.diagnostics()["_transitions"]["skipped"] == {"invalid_observation": 1}
