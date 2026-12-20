"""16 RLS 안정성과 학습 기록: 변수별 갱신 결과, 공분산 수치 방어와 복구, 일반 입력의 기존 동작 보존."""
from __future__ import annotations

import math

import numpy as np
import pytest

from netzero.controllers import make_controller
from netzero.facility import load_facility
from netzero.fuzzy import get_crop_model
from netzero.model import COV_CAP_X_PRIOR, MODELED_VARS, LearnedDynamics

FAC = load_facility("small_rack")


def _model():
    return LearnedDynamics(FAC, learn=True)


def _x(rng=None, **over):
    x = {"water_temperature": 22.0, "flow_ratio": 1.0, "EC": 1.4, "turbidity": 0.5}
    if rng is not None:
        x = {k: v + rng.normal(0, 0.05) for k, v in x.items()}
    x.update(over)
    return x


def _u(rng):
    return {d.id: float(rng.choice(d.levels)) for d in FAC.devices}


def _reference_rls(theta, P, phi, y, lam):
    """Plain RLS as before step 16 (no guards)."""
    err = y - theta @ phi
    Pphi = P @ phi
    k = Pphi / (lam + phi @ Pphi)
    return theta + k * err, (P - np.outer(k, Pphi)) / lam


def test_normal_inputs_follow_the_plain_rls_exactly():
    m, rng = _model(), np.random.default_rng(1)
    ref = {v: (m.models[v].theta.copy(), m.models[v].P.copy()) for v in MODELED_VARS}
    for _ in range(200):
        x, u = _x(rng), _u(rng)
        nxt = m.predict(x, u, 18.0, 0.4)
        nxt = {k: v + rng.normal(0, 0.01) for k, v in nxt.items()}
        for var in MODELED_VARS:
            vm = m.models[var]
            phi = m._phi(vm, x, u, 18.0, 0.4)
            y = nxt[var] - x[var]
            if abs(y - ref[var][0] @ phi) <= 6.0 * 0.03 + 0.5 * abs(y):   # spike rule as before
                ref[var] = _reference_rls(ref[var][0], ref[var][1], phi, y, m.lam)
        res = m.update(x, u, 18.0, 0.4, nxt)
        assert all(r["updated"] for r in res.values()) or any(r.get("reason") == "spike" for r in res.values())
    for var in MODELED_VARS:
        vm = m.models[var]
        assert vm.cov_capped == 0 and vm.guard_rejected == 0 and vm.recoveries == 0
        np.testing.assert_allclose(vm.theta, ref[var][0], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(vm.P, (ref[var][1] + ref[var][1].T) / 2, rtol=1e-9, atol=1e-12)


def test_unexcited_direction_covariance_is_capped_not_exploding():
    m = _model()
    x, u = _x(), {d.id: 0.0 for d in FAC.devices}          # 장치 출력 무변동(항상 0)
    for _ in range(4000):
        m.update(x, u, 22.0, 0.0, x)
    vm = m.models["EC"]
    cap = COV_CAP_X_PRIOR * float(np.max(np.diag(vm.P0)))
    eig = np.linalg.eigvalsh(vm.P)
    assert np.all(np.isfinite(vm.P)) and eig.max() <= cap * (1 + 1e-9) and eig.min() >= -1e-9
    assert vm.cov_capped > 0
    assert (1 / 0.995) ** 4000 > 1e8                       # 방어 없으면 이만큼 커진다
    np.testing.assert_allclose(vm.P, vm.P.T)


def test_duplicate_features_stay_psd():
    m, rng = _model(), np.random.default_rng(2)
    a, b = [d.id for d in FAC.devices if any(e.var == "water_temperature" for e in d.effects)][:2]
    for _ in range(500):
        level = float(rng.choice([0.0, 30.0, 60.0]))
        u = {d.id: 0.0 for d in FAC.devices}
        u[a] = u[b] = level                                 # 두 특징이 늘 같다
        x = _x(rng)
        m.update(x, u, 20.0, 0.0, m.predict(x, u, 20.0, 0.0))
    vm = m.models["water_temperature"]
    assert np.linalg.eigvalsh(vm.P).min() >= -1e-9 and np.all(np.isfinite(vm.theta))
    diag = m.diagnostics()["water_temperature"]
    assert any({a, b} <= set(pair[:2]) or (a in pair[0] and b in pair[1]) for pair in diag["collinear"]) \
        or diag["features"][a]["status"].startswith("collinear")


def test_all_missing_is_not_an_update_and_partial_reports_each_variable():
    m = _model()
    res = m.update(_x(), {}, 20.0, 0.0, {k: math.nan for k in _x()})
    assert all(not r["updated"] and r["reason"] == "missing_value" for r in res.values())
    assert m.n_updates == 0
    res = m.update(_x(), {}, 20.0, 0.0, _x(EC=math.nan, turbidity=math.nan))
    assert res["EC"]["reason"] == "missing_value" and res["turbidity"]["reason"] == "missing_value"
    assert res["water_temperature"]["updated"] and res["flow_ratio"]["updated"]
    assert m.n_updates == 1


def test_spike_is_skipped_and_reported():
    m = _model()
    res = m.update(_x(), {}, 20.0, 0.0, _x(water_temperature=32.0))
    assert res["water_temperature"] == {"updated": False, "reason": "spike", "error": pytest.approx(10.0, abs=0.5)}


@pytest.mark.parametrize("corrupt", ["nan", "huge_negative_eigen", "coefficient"])
def test_extreme_covariance_or_coefficient_is_recovered(corrupt):
    m, rng = _model(), np.random.default_rng(3)
    vm = m.models["EC"]
    if corrupt == "nan":
        vm.P = vm.P.copy(); vm.P[0, 0] = math.nan
    elif corrupt == "huge_negative_eigen":
        vm.P = -1e6 * np.eye(len(vm.names))
    else:
        vm.theta = vm.theta.copy(); vm.theta[0] = 1e9
    for _ in range(3):
        x, u = _x(rng), _u(rng)
        m.update(x, u, 20.0, 0.0, m.predict(x, u, 20.0, 0.0))
    assert vm.recoveries >= 1
    assert np.all(np.isfinite(vm.P)) and np.linalg.eigvalsh(vm.P).min() >= -1e-9
    assert np.all(np.abs(vm.theta) < 1e3)
    before = vm.n
    x, u = _x(rng), _u(rng)
    assert m.update(x, u, 20.0, 0.0, m.predict(x, u, 20.0, 0.0))["EC"]["updated"]   # 학습 재개
    assert vm.n == before + 1


def test_rebuild_after_removing_a_device_keeps_a_valid_covariance():
    m, rng = _model(), np.random.default_rng(4)
    for _ in range(100):
        x, u = _x(rng), _u(rng)
        m.update(x, u, 20.0, 0.3, m.predict(x, u, 20.0, 0.3))
    kept = {v: dict(zip(m.models[v].names, m.models[v].theta)) for v in MODELED_VARS}
    removed = next(d.id for d in FAC.devices if d.effects)
    m.rebuild(FAC.without(removed))
    for var, vm in m.models.items():
        assert all(removed not in name for name in vm.names)
        np.testing.assert_allclose(vm.P, vm.P.T)
        assert np.linalg.eigvalsh(vm.P).min() > 0 and vm.P0.shape == vm.P.shape
        for name, th in zip(vm.names, vm.theta):
            assert th == pytest.approx(kept[var][name])


def test_controller_records_per_variable_results_and_only_real_updates():
    from netzero.tests.test_safety_alignment import _ctx
    ctrl = make_controller("C", FAC, get_crop_model("basil"))
    obs = dict(_x(), pH=6.0)
    ctrl.observe(obs, {}, _ctx(), {**obs, **{k: math.nan for k in MODELED_VARS}})
    assert ctrl.last_update["updated"] is False and ctrl.last_update["reason"] == "모든 변수 제외"
    assert ctrl.last_update["variables"]["EC"]["reason"] == "missing_value"
    assert ctrl.model.skipped_transitions.get("all_variables_excluded") == 1
    ctrl.observe(obs, {}, _ctx(), {**obs, "EC": math.nan})
    assert ctrl.last_update["updated"] is True
    assert "EC" not in ctrl.last_update["updated_vars"] and "water_temperature" in ctrl.last_update["updated_vars"]


def test_exploration_stays_disabled():
    ctrl = make_controller("C", FAC, get_crop_model("basil"))
    assert not getattr(ctrl, "explore", False)


# ---------------------------------------------------------------------------
# seq 60 반려: 나누기 전에 분모 검사, 망각계수 검증, eigh 실패 복구
@pytest.mark.parametrize("lam", [0.0, -0.5, 1.5, math.nan, math.inf])
def test_forgetting_factor_must_be_finite_in_0_1(lam):
    with pytest.raises(ValueError):
        LearnedDynamics(FAC, forgetting=lam)
    assert LearnedDynamics(FAC, forgetting=1.0).lam == 1.0


def test_zero_denominator_is_refused_before_dividing_without_warnings():
    m = _model()
    vm = m.models["EC"]
    vm.P = np.zeros_like(vm.P)
    vm.P[0, 0] = -m.lam                               # bias 대각만 −λ → 분모 λ + φᵀPφ = 0
    x = _x()
    with np.errstate(all="raise"):
        res = m.update(x, {}, 20.0, 0.0, dict(x, EC=x["EC"] + 0.001))
    assert res["EC"] == {"updated": False, "reason": "numeric_guard"}
    assert vm.guard_rejected == 1 and vm.recoveries == 1
    with np.errstate(all="raise"):
        again = m.update(x, {}, 20.0, 0.0, dict(x, EC=x["EC"] + 0.001))
    assert again["EC"]["updated"]                     # 다음 정상 갱신


def test_eigh_failure_recovers_only_that_variable(monkeypatch):
    m, rng = _model(), np.random.default_rng(5)
    original = np.linalg.eigh
    calls = {"n": 0}

    def failing(a, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:                            # 세 번째 변수(EC)의 분해만 실패
            raise np.linalg.LinAlgError("synthetic")
        return original(a, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "eigh", failing)
    x, u = _x(rng), _u(rng)
    res = m.update(x, u, 20.0, 0.0, m.predict(x, u, 20.0, 0.0))
    monkeypatch.setattr(np.linalg, "eigh", original)
    order = list(m.models)
    failed = order[2]
    assert res[failed] == {"updated": False, "reason": "numeric_guard"}
    assert m.models[failed].recoveries == 1
    assert all(res[v]["updated"] for v in order if v != failed)
