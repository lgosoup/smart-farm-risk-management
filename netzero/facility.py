"""Function-based device abstraction.

A facility is described only by data (profiles/facilities/*.json). Each device
declares which functions it performs, how strongly it is expected to move each
environment variable (a prior that the learned model refines), its control
levels and its power draw. Control candidates and hardware commands are derived
from this data, so the optimizer never refers to a concrete device by name.
"""
from __future__ import annotations

import copy
import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

FACILITIES_DIR = Path(__file__).resolve().parent / "profiles" / "facilities"

# function name -> (environment variable, direction)
FUNCTIONS: Dict[str, Tuple[Optional[str], int]] = {
    "water_temp_down": ("water_temperature", -1),
    "water_temp_up": ("water_temperature", +1),
    "air_temp_down": ("air_temperature", -1),
    "air_temp_up": ("air_temperature", +1),
    "flow_up": ("flow_ratio", +1),
    "ec_up": ("EC", +1),
    "ec_down": ("EC", -1),
    "turbidity_down": ("turbidity", -1),
    "oxygen_supply": (None, 0),
    "air_exchange": (None, 0),
    "humidity_down": ("RH", -1),
    "light_up": ("DLI", +1),
    "shading": (None, 0),
}

# A direct role also serves these roles indirectly. Heat put into the air reaches
# the nutrient solution through air-water heat transfer (water_air_ua in the
# physical environment), so an air heater is a fallback for "water_temp_up".
# The size of that indirect effect is the device's learned water_temperature
# coefficient; it is not a separate actuator.
INDIRECT_FUNCTIONS: Dict[str, Tuple[str, ...]] = {
    "air_temp_up": ("water_temp_up",),
    "air_temp_down": ("water_temp_down",),
}

# Physical presets whose heat goes into the air (hydroponic_env.config._physical_preset).
AIR_THERMAL_PRESETS = {"heat_pump_heating", "heat_pump_cooling", "fuel_heater", "electric_heater_air"}
# Legacy profiles labelled these devices by the water role they were meant for.
_LEGACY_WATER_TO_AIR = {"water_temp_up": "air_temp_up", "water_temp_down": "air_temp_down"}
# Device types that share one outdoor unit when the profile names no group.
_DEFAULT_EXCLUSIVE_TYPES = {"heat_pump": "heat_pump"}

Control = Dict[str, float]


@dataclass(frozen=True)
class Effect:
    var: str
    model: str  # "direct": dx = k*u  |  "exchange": dx = k*u*(outdoor - x)  |  "dilution": dx = k*u*x
    prior: float


@dataclass
class Device:
    id: str
    name: str
    type: str
    functions: List[str]
    levels: List[float]
    unit: str = "min"
    power_w: float = 0.0
    energy_wh_per_unit: float = 0.0
    resource_per_unit: Dict[str, float] = field(default_factory=dict)
    min_level: float = 0.0
    effects: List[Effect] = field(default_factory=list)
    hardware: Dict[str, object] = field(default_factory=dict)
    exclusive_group: Optional[str] = None
    # how roles and group were decided: "profile" or the compatibility rule applied
    role_source: str = "profile"
    group_source: Optional[str] = None

    @classmethod
    def from_dict(cls, d: Mapping[str, object]) -> "Device":
        effects = []
        for var, spec in (d.get("effects") or {}).items():
            if isinstance(spec, (int, float)):
                spec = {"model": "direct", "prior": float(spec)}
            effects.append(Effect(var=str(var), model=str(spec.get("model", "direct")), prior=float(spec.get("prior", 0.0))))
        functions = list(d.get("functions", []))
        unknown = [f for f in functions if f not in FUNCTIONS]
        if unknown:
            raise ValueError(f"device {d.get('id')}: unknown functions {unknown}")
        # Compatibility: older profiles gave air heaters/coolers the water role they
        # were used for. Their physical preset heats the air, so the direct role is
        # the air role; the water role is kept as the indirect one (INDIRECT_FUNCTIONS).
        role_source = "profile"
        preset = str(((d.get("physical") or {}) if isinstance(d.get("physical"), Mapping) else {}).get("preset", ""))
        if preset in AIR_THERMAL_PRESETS and any(f in _LEGACY_WATER_TO_AIR for f in functions):
            functions = [_LEGACY_WATER_TO_AIR.get(f, f) for f in functions]
            functions = list(dict.fromkeys(functions))
            role_source = f"legacy water role -> air role (physical preset {preset})"
        group = d.get("exclusive_group")
        group_source = "profile" if group else None
        if not group and str(d.get("type", "")) in _DEFAULT_EXCLUSIVE_TYPES:
            group = _DEFAULT_EXCLUSIVE_TYPES[str(d.get("type"))]
            group_source = "default: one outdoor unit per facility for type heat_pump"
        min_level = float(d.get("min_level", 0.0))
        levels = sorted({float(x) for x in d.get("levels", [0.0]) if float(x) >= min_level} | {min_level})
        return cls(
            id=str(d["id"]),
            name=str(d.get("name", d["id"])),
            type=str(d.get("type", "generic")),
            functions=functions,
            levels=levels,
            unit=str(d.get("unit", "min")),
            power_w=float(d.get("power_w", 0.0)),
            energy_wh_per_unit=float(d.get("energy_wh_per_unit", 0.0)),
            resource_per_unit={str(k): float(v) for k, v in (d.get("resource_per_unit") or {}).items()},
            min_level=min_level,
            effects=effects,
            hardware=dict(d.get("hardware") or {}),
            exclusive_group=str(group) if group else None,
            role_source=role_source,
            group_source=group_source,
        )

    def serves(self, function: str) -> bool:
        """Direct role, or a role reached indirectly (air heat -> water)."""
        return function in self.functions or any(
            function in INDIRECT_FUNCTIONS.get(f, ()) for f in self.functions
        )

    def roles(self) -> List[str]:
        out = list(self.functions)
        for f in self.functions:
            out.extend(r for r in INDIRECT_FUNCTIONS.get(f, ()) if r not in out)
        return out

    def energy_wh(self, level: float) -> float:
        if level <= 0:
            return 0.0
        if self.unit == "min":
            return self.power_w * level / 60.0
        return self.energy_wh_per_unit * level

    def resources(self, level: float) -> Dict[str, float]:
        return {k: v * level for k, v in self.resource_per_unit.items()}

    def directions(self) -> Dict[str, int]:
        """Variable -> sign for direct and indirect roles."""
        out: Dict[str, int] = {}
        for f in self.roles():
            var, sign = FUNCTIONS[f]
            if var is not None:
                out[var] = sign
        return out


@dataclass
class Facility:
    facility_id: str
    name: str
    description: str
    devices: List[Device]
    step_minutes: int = 60
    prior_thermal_coupling: float = 0.1
    raw: Dict[str, object] = field(default_factory=dict, repr=False)
    last_candidate_report: Dict[str, object] = field(default_factory=dict, repr=False, compare=False)

    # ------------------------------------------------------------------
    def device(self, device_id: str) -> Device:
        for d in self.devices:
            if d.id == device_id:
                return d
        raise KeyError(device_id)

    def without(self, device_id: str) -> "Facility":
        """Copy of this facility with one device removed (hardware change scenario)."""
        f = copy.deepcopy(self)
        f.devices = [d for d in f.devices if d.id != device_id]
        return f

    def idle_control(self) -> Control:
        return {d.id: d.min_level for d in self.devices}

    def providers(self, function: str, unavailable: Iterable[str] = ()) -> List[Device]:
        off = set(unavailable)
        return [d for d in self.devices if d.serves(function) and d.id not in off]

    def exclusive_conflicts(self, control: Mapping[str, float]) -> Dict[str, List[str]]:
        """Groups in which more than one device runs (level > 0)."""
        active: Dict[str, List[str]] = {}
        for d in self.devices:
            if d.exclusive_group and float(control.get(d.id, d.min_level)) > 0.0:
                active.setdefault(d.exclusive_group, []).append(d.id)
        return {g: ids for g, ids in active.items() if len(ids) > 1}

    # ------------------------------------------------------------------
    def candidates(
        self, needed_functions: Optional[Iterable[str]] = None, unavailable: Iterable[str] = ()
    ) -> List[Control]:
        """Enumerate physically possible control candidates.

        Devices that serve none of the needed functions (directly or indirectly)
        stay at their minimum level, which keeps the search space small.
        Passing None enumerates every device. Unavailable (failed) devices are
        fixed at 0. Combinations that run two devices of one exclusive group
        (e.g. heating and cooling of one outdoor unit) are removed.
        What was removed and why is kept in last_candidate_report.
        """
        needed = None if needed_functions is None else set(needed_functions)
        off = set(unavailable)
        axes: List[Sequence[float]] = []
        for d in self.devices:
            if d.id in off:
                axes.append([0.0])
            elif needed is None or any(d.serves(f) for f in needed):
                axes.append(d.levels)
            else:
                axes.append([d.min_level])
        ids = [d.id for d in self.devices]
        groups = [d.exclusive_group for d in self.devices]
        out: List[Control] = []
        # depth-first in device order = itertools.product order; a partial assignment that
        # already runs two devices of one group is cut with everything below it, and the
        # cut combinations are still counted in removed_exclusive
        tail = [1] * (len(axes) + 1)
        for i in range(len(axes) - 1, -1, -1):
            tail[i] = tail[i + 1] * len(axes[i])
        removed = 0
        combo: List[float] = []
        running: Dict[str, int] = {}

        def walk(i: int) -> None:
            nonlocal removed
            if i == len(axes):
                out.append(dict(zip(ids, combo)))
                return
            group = groups[i]
            for level in axes[i]:
                on = group is not None and float(level) > 0.0
                if on and running.get(group, 0) >= 1:
                    removed += tail[i + 1]
                    continue
                if on:
                    running[group] = running.get(group, 0) + 1
                combo.append(level)
                walk(i + 1)
                combo.pop()
                if on:
                    running[group] -= 1

        walk(0)
        unserved = sorted(f for f in (needed or ()) if not self.providers(f, off))
        self.last_candidate_report = {
            "candidates": len(out),
            "removed_exclusive": removed,
            "unavailable": sorted(off & {d.id for d in self.devices}),
            "unserved_functions": unserved,
        }
        if not out:
            self.last_candidate_report["reason"] = "모든 조합이 동시 작동 금지에 걸림"
        return out

    def energy_wh(self, control: Mapping[str, float]) -> float:
        return sum(d.energy_wh(float(control.get(d.id, 0.0))) for d in self.devices)

    def resources(self, control: Mapping[str, float]) -> Dict[str, float]:
        total: Dict[str, float] = {}
        for d in self.devices:
            for k, v in d.resources(float(control.get(d.id, 0.0))).items():
                total[k] = total.get(k, 0.0) + v
        return total

    # ------------------------------------------------------------------
    def build_commands(self, control: Mapping[str, float]) -> Dict[str, Dict[str, object]]:
        """Translate abstract device levels into hardware commands.

        Pin numbers, drivers and protection sequences live in each device's
        `hardware` block, so swapping hardware only means editing the profile.
        """
        commands: Dict[str, Dict[str, object]] = {}
        for d in self.devices:
            level = float(control.get(d.id, 0.0))
            hw = d.hardware or {}
            cmd: Dict[str, object] = {
                "type": d.type,
                "enabled": level > 0,
                "level": level,
                "unit": d.unit,
                "estimated_wh": round(d.energy_wh(level), 4),
                "functions": list(d.functions),
            }
            if d.unit == "min":
                cmd["duration_sec"] = int(round(level * 60))
            else:
                cmd["target_amount"] = level
            if hw.get("pins"):
                cmd["pins"] = hw["pins"]
            if hw.get("driver"):
                cmd["driver"] = hw["driver"]
            prot = hw.get("protection")
            if isinstance(prot, dict) and level > 0:
                support = hw.get("support_pins") or {}
                delay = int(prot.get("startup_delay_sec", 0))
                cooldown = int(prot.get("cooldown_sec", 0))
                main_pins = list((hw.get("pins") or {}).values())
                support_pins = list(support.values())
                cmd["sequence"] = {
                    "start": [{"pins": support_pins, "action": "ON"}, {"wait_sec": delay}, {"pins": main_pins, "action": "ON"}],
                    "stop": [{"pins": main_pins, "action": "OFF"}, {"wait_sec": cooldown}, {"pins": support_pins, "action": "OFF"}],
                }
                cmd["support_duration_sec"] = int(round(level * 60)) + delay + cooldown
            commands[d.id] = cmd
        return commands


def _read_profile(name_or_path: str | Path) -> Tuple[Path, Dict[str, object]]:
    """A profile with "extends" is that basic profile plus "add_devices", nothing else."""
    p = Path(name_or_path)
    if not p.suffix:
        p = FACILITIES_DIR / f"{name_or_path}.json"
    data = json.loads(p.read_text(encoding="utf-8"))
    if "extends" not in data:
        return p, data
    unknown = set(data) - {"extends", "add_devices", "facility_id", "name", "description"}
    if unknown:
        raise ValueError(f"facility {p.stem}: an extended profile may only add devices, not {sorted(unknown)}")
    basic = _read_profile(p.parent / f"{data['extends']}.json")[1]
    ids = [d["id"] for d in [*basic["devices"], *data["add_devices"]]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"facility {p.stem}: an added device repeats a basic one")
    return p, {**basic, "basic_facility_id": basic["facility_id"], "facility_id": data["facility_id"], "name": data["name"],
               "description": data["description"], "devices": basic["devices"] + data["add_devices"]}


def load_facility(name_or_path: str | Path) -> Facility:
    p, data = _read_profile(name_or_path)
    devices = [Device.from_dict(d) for d in data.get("devices", [])]
    # a group whose members must all run (min_level > 0) can never satisfy exclusivity
    forced: Dict[str, List[str]] = {}
    for d in devices:
        if d.exclusive_group and d.min_level > 0:
            forced.setdefault(d.exclusive_group, []).append(d.id)
    bad = {g: ids for g, ids in forced.items() if len(ids) > 1}
    if bad:
        raise ValueError(f"facility {p.stem}: exclusive groups with several always-on devices {bad}")
    return Facility(
        facility_id=str(data.get("facility_id", p.stem)),
        name=str(data.get("name", p.stem)),
        description=str(data.get("description", "")),
        devices=devices,
        step_minutes=int(data.get("step_minutes", 60)),
        prior_thermal_coupling=float(data.get("prior_thermal_coupling", 0.1)),
        raw=data,
    )


def shade_fractions(facility: Facility) -> Dict[str, float]:
    """Share of the sunlight each curtain stops when closed (its data sheet)."""
    out = {}
    for d in facility.raw.get("devices") or []:
        if d.get("type") == "shade_curtain" and any(x.id == d["id"] for x in facility.devices):
            out[str(d["id"])] = float(d["physical"]["effects_per_hour_at_full_output"]["shade_fraction"])
    return out


def simulator_truth(name_or_path: str | Path) -> Dict[str, object]:
    """Hidden physical parameters of a facility. Only the simulator reads this."""
    data = _read_profile(name_or_path)[1]
    return dict(data.get("simulator_truth") or {})


def available_facilities() -> List[str]:
    return sorted(p.stem for p in FACILITIES_DIR.glob("*.json"))
