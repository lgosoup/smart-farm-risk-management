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
    # numeric guards (step 16)
    P0: Optional[np.ndarray] = None       # prior covariance of the current feature set
    theta0: Optional[np.ndarray] = None   # prior coefficients
    guard_rejected: int = 0               # updates undone because the result was not finite / not PSD
    recoveries: int = 0                   # covariance reset to the prior
    cov_capped: int = 0                   # covariance eigenvalues capped (forgetting windup)


# a device output that never changes cannot be told apart from the bias term
NO_VARIATION_STD = 1e-6
COLLINEAR_CORR = 0.98
MIN_UPDATES_FOR_FIT = 30
EXPRESSIVENESS_RESIDUAL_X_NOISE = 3.0

# numeric guards (step 16). With forgetting lambda < 1 the covariance of a direction
# the inputs never excite grows by 1/lambda per update (0.995: x1.6 per day of 15-min
# steps, x10^76 per year). Its eigenvalues are capped at COV_CAP_X_PRIOR times the
# largest prior variance, which ordinary (excited) inputs never reach.
COV_CAP_X_PRIOR = 100.0
PSD_TOLERANCE = 1e-9
COEFFICIENT_LIMIT = 1e3   # |theta| above this is not a physical per-step effect


class LearnedDynamics:
    def __init__(self, facility: Facility, learn: bool = True, forgetting: float = 0.995) -> None:
        self.learn = learn
        self.lam = float(forgetting)
        if not (math.isfinite(self.lam) and 0.0 < self.lam <= 1.0):
            raise ValueError("forgetting factor must be finite and in (0, 1]")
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
            vm.P0 = np.diag((np.array(sd) / NOISE_SD[var]) ** 2)
            vm.theta0 = np.array(prior, dtype=float)
            if not self._covariance_ok(vm.P):
                self._recover(vm)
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

    # ------------------------------------------------------------------
    @staticmethod
    def _covariance_ok(P: np.ndarray) -> bool:
        """Finite, symmetric and positive semi-definite (within tolerance)."""
        if not np.all(np.isfinite(P)):
            return False
        if not np.allclose(P, P.T, rtol=1e-9, atol=1e-12):
            return False
        scale = max(1.0, float(np.max(np.abs(np.diag(P)))))
        return float(np.min(np.linalg.eigvalsh((P + P.T) / 2.0))) >= -PSD_TOLERANCE * scale

    @staticmethod
    def _recover(vm: "_VarModel") -> None:
        """Recovery policy: reset the covariance to the prior; keep the coefficients
        if they are finite and bounded, otherwise return to the prior coefficients."""
        vm.P = vm.P0.copy()
        if not (np.all(np.isfinite(vm.theta)) and np.all(np.abs(vm.theta) <= COEFFICIENT_LIMIT)):
            vm.theta = vm.theta0.copy()
        vm.recoveries += 1

    def _checked_covariance(self, vm: "_VarModel", P: np.ndarray) -> Optional[np.ndarray]:
        """One eigen-decomposition: None if P is not finite or not PSD; otherwise P
        with its eigenvalues capped at COV_CAP_X_PRIOR x the largest prior variance."""
        if not np.all(np.isfinite(P)):
            return None
        try:
            w, V = np.linalg.eigh(P)
        except np.linalg.LinAlgError:
            return None   # treated like a broken covariance: this variable is recovered
        scale = max(1.0, float(np.max(np.abs(w))))
        if float(np.min(w)) < -PSD_TOLERANCE * scale:
            return None
        cap = COV_CAP_X_PRIOR * float(np.max(np.diag(vm.P0)))
        if float(np.max(w)) <= cap:
            return P
        vm.cov_capped += 1
        P = (V * np.clip(w, 0.0, cap)) @ V.T
        return (P + P.T) / 2.0

    def update(self, x: Mapping[str, float], u: Mapping[str, float], outdoor: float, sun: float,
               x_next: Mapping[str, float]) -> Dict[str, Dict[str, object]]:
        """One RLS step per variable. Returns, per variable, whether it was updated
        and, if not, why: missing_value, non_finite_feature, spike, numeric_guard.
        n_updates counts transitions in which at least one variable was updated."""
        results: Dict[str, Dict[str, object]] = {}
        if not self.learn:
            return {var: {"updated": False, "reason": "learning_off"} for var in self.models}
        any_updated = False
        for var, vm in self.models.items():
            # a missing reading is not a zero: skip this variable for this transition
            before, after = self._value(x, var), self._value(x_next, var)
            if before is None or after is None:
                vm.missing += 1
                results[var] = {"updated": False, "reason": "missing_value"}
                continue
            phi = self._phi(vm, x, u, outdoor, sun)
            if not np.all(np.isfinite(phi)):
                vm.missing += 1
                results[var] = {"updated": False, "reason": "non_finite_feature"}
                continue
            # the stored covariance was checked when it was stored; only a value set
            # from outside (or a corrupted one) can fail here
            if not (np.all(np.isfinite(vm.P)) and np.all(np.isfinite(vm.theta))
                    and np.all(np.abs(vm.theta) <= COEFFICIENT_LIMIT)):
                self._recover(vm)
            y = after - before
            err = y - float(vm.theta @ phi)
            # robust: ignore implausible jumps (sensor spikes)
            if abs(err) > 6.0 * NOISE_SD[var] + 0.5 * abs(y):
                vm.spike_skipped += 1
                results[var] = {"updated": False, "reason": "spike", "error": err}
                continue
            Pphi = vm.P @ phi
            denom = self.lam + float(phi @ Pphi)
            checked = theta = None
            if math.isfinite(denom) and denom > 0:   # checked before dividing by it
                k = Pphi / denom
                theta = vm.theta + k * err
                P = (vm.P - np.outer(k, Pphi)) / self.lam
                P = (P + P.T) / 2.0
                checked = self._checked_covariance(vm, P)
            if (checked is None or theta is None or not np.all(np.isfinite(theta))
                    or np.any(np.abs(theta) > COEFFICIENT_LIMIT)):
                # undo: keep the previous estimate (the update is not applied). If the
                # covariance itself is broken, reset it so that learning can resume.
                vm.guard_rejected += 1
                if checked is None:
                    self._recover(vm)
                results[var] = {"updated": False, "reason": "numeric_guard"}
                continue
            vm.theta, vm.P = theta, checked
            vm.n += 1
            vm.s1 += phi
            vm.s2 += np.outer(phi, phi)
            vm.sq_err += err * err
            results[var] = {"updated": True, "error": err}
            any_updated = True
        if any_updated:
            self.n_updates += 1
        return results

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
            eig = np.linalg.eigvalsh(vm.P) if np.all(np.isfinite(vm.P)) else np.array([math.nan])
            out[var] = {"updates": n, "missing": vm.missing, "spike_skipped": vm.spike_skipped,
                        "guard_rejected": vm.guard_rejected, "recoveries": vm.recoveries,
                        "cov_capped": vm.cov_capped, "cov_max_eigenvalue": float(np.max(eig)),
                        "cov_min_eigenvalue": float(np.min(eig)),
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
