"""Learned environment dynamics:  x_{t+1} = x_t + A(d_t - x_t) + B u_t + s*sun_t + c.

One recursive-least-squares (RLS) estimator per modeled variable. Device
effects start from the priors in the facility profile and are refined from
observed transitions, so the same code adapts to each facility.

Features per variable
  bias                  constant drift (uptake, clogging, ...)
  ambient               (outdoor - x)          [water_temperature only]
  sun                   solar intensity 0..1   [water_temperature, EC, turbidity]
  <device>              u_i                    (effect model "direct")
  <device>:exchange     u_i * (outdoor - x)    (effect model "exchange")
  <device>:dilution     u_i * x                (effect model "dilution", e.g. fresh water lowering EC)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from .facility import Facility

MODELED_VARS = ("water_temperature", "flow_ratio", "EC", "turbidity")
BOUNDS = {
    "water_temperature": (0.0, 45.0),
    "flow_ratio": (0.0, 1.5),
    "EC": (0.0, 6.0),
    "turbidity": (0.0, 30.0),
    "pH": (3.0, 9.5),
}
# measurement noise scale used to normalise the RLS covariance
NOISE_SD = {"water_temperature": 0.15, "flow_ratio": 0.015, "EC": 0.03, "turbidity": 0.06}
# 1-sigma prior uncertainty for non-device terms
BASE_PRIOR_SD = {
    "bias": {"water_temperature": 0.3, "flow_ratio": 0.05, "EC": 0.02, "turbidity": 0.05},
    "ambient": {"water_temperature": 0.1},
    "sun": {"water_temperature": 0.6, "EC": 0.02, "turbidity": 0.05},
}


@dataclass
class _VarModel:
    var: str
    features: List[Tuple[str, Optional[str]]]  # (kind, device_id)
    theta: np.ndarray
    P: np.ndarray
    names: List[str] = field(default_factory=list)
    # input-reliability statistics since the feature set was (re)built
    n: int = 0
    s1: Optional[np.ndarray] = None  # sum of phi
    s2: Optional[np.ndarray] = None  # sum of phi phi^T
    sq_err: float = 0.0
    missing: int = 0
    spike_skipped: int = 0


# a device output that never changes cannot be told apart from the bias term
NO_VARIATION_STD = 1e-6
COLLINEAR_CORR = 0.98
MIN_UPDATES_FOR_FIT = 30
EXPRESSIVENESS_RESIDUAL_X_NOISE = 3.0


class LearnedDynamics:
    def __init__(self, facility: Facility, learn: bool = True, forgetting: float = 0.995) -> None:
        self.learn = learn
        self.lam = float(forgetting)
        self.step_fraction_of_hour = float(facility.step_minutes) / 60.0
        self.models: Dict[str, _VarModel] = {}
        self.n_updates = 0
        self.skipped_transitions: Dict[str, int] = {}
        self.rebuild(facility)

    # ------------------------------------------------------------------
    def rebuild(self, facility: Facility) -> None:
        """(Re)build feature sets from the facility, keeping learned values of
        devices that still exist (hardware change scenario)."""
        old = self.models
        self.facility = facility
        self.models = {}
        for var in MODELED_VARS:
            feats: List[Tuple[str, Optional[str]]] = [("bias", None)]
            prior: List[float] = [0.0]
            sd: List[float] = [BASE_PRIOR_SD["bias"].get(var, 0.05) * self.step_fraction_of_hour]
            if var == "water_temperature":
                feats.append(("ambient", None))
                prior.append(float(facility.prior_thermal_coupling) * self.step_fraction_of_hour)
                sd.append(BASE_PRIOR_SD["ambient"]["water_temperature"] * self.step_fraction_of_hour)
            if var in BASE_PRIOR_SD["sun"]:
                feats.append(("sun", None))
                prior.append(0.0)
                sd.append(BASE_PRIOR_SD["sun"][var] * self.step_fraction_of_hour)
            for d in facility.devices:
                for e in d.effects:
                    if e.var != var:
                        continue
                    kind = e.model if e.model in ("exchange", "dilution") else "direct"
                    feats.append((kind, d.id))
                    prior.append(e.prior)
                    sd.append(max(abs(e.prior) * 0.8, 1e-4))
            theta = np.array(prior, dtype=float)
            P = np.diag((np.array(sd) / NOISE_SD[var]) ** 2)
            names = [k if dev is None else (dev if k == "direct" else f"{dev}:{k}") for k, dev in feats]
            # carry over learned parameters
            if var in old:
                om = old[var]
                for i, nm in enumerate(names):
                    if nm in om.names:
                        j = om.names.index(nm)
                        theta[i] = om.theta[j]
                        P[i, i] = om.P[j, j]
            vm = _VarModel(var, feats, theta, P, names)
            vm.s1, vm.s2 = np.zeros(len(feats)), np.zeros((len(feats), len(feats)))
            self.models[var] = vm

    # ------------------------------------------------------------------
    @staticmethod
    def _phi(vm: _VarModel, x: Mapping[str, float], u: Mapping[str, float], outdoor: float, sun: float) -> np.ndarray:
        xv = float(x.get(vm.var, 0.0))
        out = []
        for kind, dev in vm.features:
            if kind == "bias":
                out.append(1.0)
            elif kind == "ambient":
                out.append(outdoor - xv)
            elif kind == "sun":
                out.append(sun)
            elif kind == "direct":
                out.append(float(u.get(dev, 0.0)))
            elif kind == "exchange":
                out.append(float(u.get(dev, 0.0)) * (outdoor - xv))
            elif kind == "dilution":
                out.append(float(u.get(dev, 0.0)) * xv)
        return np.array(out, dtype=float)

    def predict(self, x: Mapping[str, float], u: Mapping[str, float], outdoor: float, sun: float) -> Dict[str, float]:
        nxt = dict(x)
        for var, vm in self.models.items():
            v = float(x.get(var, 0.0)) + float(vm.theta @ self._phi(vm, x, u, outdoor, sun))
            lo, hi = BOUNDS[var]
            nxt[var] = min(max(v, lo), hi)
        return nxt

    def note_skipped(self, reason: str) -> None:
        """A whole transition the caller did not learn from (e.g. invalid sensors)."""
        self.skipped_transitions[reason] = self.skipped_transitions.get(reason, 0) + 1

    @staticmethod
    def _value(m: Mapping[str, float], key: str) -> Optional[float]:
        try:
            v = float(m[key])
        except (KeyError, TypeError, ValueError):
            return None
        return v if math.isfinite(v) else None

    def update(self, x: Mapping[str, float], u: Mapping[str, float], outdoor: float, sun: float, x_next: Mapping[str, float]) -> None:
        if not self.learn:
            return
        for var, vm in self.models.items():
            # a missing reading is not a zero: skip this variable for this transition
            before, after = self._value(x, var), self._value(x_next, var)
            if before is None or after is None:
                vm.missing += 1
                continue
            phi = self._phi(vm, x, u, outdoor, sun)
            if not np.all(np.isfinite(phi)):
                vm.missing += 1
                continue
            y = after - before
            err = y - float(vm.theta @ phi)
            # robust: ignore implausible jumps (sensor spikes)
            if abs(err) > 6.0 * NOISE_SD[var] + 0.5 * abs(y):
                vm.spike_skipped += 1
                continue
            vm.n += 1
            vm.s1 += phi
            vm.s2 += np.outer(phi, phi)
            vm.sq_err += err * err
            Pphi = vm.P @ phi
            denom = self.lam + float(phi @ Pphi)
            k = Pphi / denom
            vm.theta = vm.theta + k * err
            vm.P = (vm.P - np.outer(k, Pphi)) / self.lam
        self.n_updates += 1

    # ------------------------------------------------------------------
    def coefficients(self) -> Dict[str, Dict[str, float]]:
        return {var: {nm: round(float(th), 5) for nm, th in zip(vm.names, vm.theta)} for var, vm in self.models.items()}

    def diagnostics(self) -> Dict[str, Dict[str, object]]:
        """Separate 'the inputs did not vary' from 'the model cannot express the data'.

        Per variable, since its feature set was last built (a hardware change
        rebuilds it):
          features[name].status
            no_data_since_change  no accepted transition yet: the coefficient is the prior
            no_variation          the input never changed (e.g. a device always on or
                                  always off): its effect cannot be told from the bias
            collinear:<other>     moves together with another input (|corr| >= 0.98):
                                  only their sum is identified
            identifiable          varied on its own
          expressiveness
            insufficient_data     fewer than MIN_UPDATES_FOR_FIT accepted transitions
            inputs_do_not_vary    no device input varied: a large residual says nothing
                                  about the model form
            suspect               residual RMS above 3 x sensor noise while inputs vary
            ok
          (one-step residuals are taken before each update: in-sample, optimistic)
        """
        out: Dict[str, Dict[str, object]] = {}
        for var, vm in self.models.items():
            n = vm.n
            mean = vm.s1 / n if n else np.zeros(len(vm.names))
            cov = (vm.s2 / n - np.outer(mean, mean)) if n else np.zeros((len(vm.names),) * 2)
            std = np.sqrt(np.clip(np.diag(cov), 0.0, None))
            feats: Dict[str, Dict[str, object]] = {}
            varying = [i for i, (kind, _) in enumerate(vm.features) if kind != "bias" and std[i] > NO_VARIATION_STD]
            collinear = []
            for a_i, i in enumerate(varying):
                for j in varying[a_i + 1:]:
                    corr = cov[i, j] / (std[i] * std[j])
                    if abs(corr) >= COLLINEAR_CORR:
                        collinear.append((vm.names[i], vm.names[j], round(float(corr), 4)))
            for i, (kind, dev) in enumerate(vm.features):
                name = vm.names[i]
                if kind == "bias":
                    status = "bias"
                elif n == 0:
                    status = "no_data_since_change"
                elif std[i] <= NO_VARIATION_STD:
                    status = "no_variation"
                else:
                    partners = [b if a == name else a for a, b, _ in collinear if name in (a, b)]
                    status = f"collinear:{','.join(partners)}" if partners else "identifiable"
                feats[name] = {"status": status, "device": dev, "mean": round(float(mean[i]), 6),
                               "std": round(float(std[i]), 6), "coefficient": round(float(vm.theta[i]), 6)}
            rms = math.sqrt(vm.sq_err / n) if n else None
            device_varies = any(vm.features[i][1] is not None for i in varying)
            if n < MIN_UPDATES_FOR_FIT:
                expressiveness = "insufficient_data"
            elif not device_varies:
                expressiveness = "inputs_do_not_vary"
            elif rms > EXPRESSIVENESS_RESIDUAL_X_NOISE * NOISE_SD[var]:
                expressiveness = "suspect"
            else:
                expressiveness = "ok"
            out[var] = {"updates": n, "missing": vm.missing, "spike_skipped": vm.spike_skipped,
                        "residual_rms": None if rms is None else round(rms, 6), "noise_sd": NOISE_SD[var],
                        "expressiveness": expressiveness, "collinear": collinear, "features": feats}
        out["_transitions"] = {"skipped": dict(self.skipped_transitions), "updates": self.n_updates}
        return out

    def device_effect(self, var: str, device_id: str) -> Optional[float]:
        vm = self.models.get(var)
        if vm is None:
            return None
        for nm, th in zip(vm.names, vm.theta):
            if nm in (device_id, f"{device_id}:exchange", f"{device_id}:dilution"):
                return float(th)
        return None
