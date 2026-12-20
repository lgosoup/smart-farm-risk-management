# Controller I/O Contract Plan

## Status

Phases 0-5 focused compatibility/leakage work implemented and exercised. The repository-wide pytest suite remains unrun because pytest is not installed in `~/venv`. Results are tracked in `controller_io_contract_report.md`.

## Objective

Define a versioned, typed interface between controllers and environments so one controller can run against either `HydroponicEnvironment` or legacy `VirtualFarm` through adapters. The contract covers decision context, observations, forecasts, equipment capabilities, requested actions, and transition feedback.

Physical truth, evaluation-only state, simulator parameters, rewards, and internal model state are not controller inputs.

## Current Gap

- Existing controllers accept flat `Mapping[str, float]` observations plus a `Context` exposing climate/grid objects, and return `device_id -> float` controls plus untyped info.
- `hydroponic_env` has typed `Action`, `Observation`, and `StepResult`, but `NetZeroAdapter` flattens observations for legacy controllers.
- Flattening drops validity metadata at the controller call site; the threshold controller currently holds stale values through sensor dropout without seeing `valid_mask`.
- Action units are implicit in the selected facility profile. Battery commands use special mapping keys.
- The physical runner currently uses an issue-time-filtered forecast wrapper, but legacy mode exposes the full `Climate` object and grid profile to controllers.
- No schema version, migration policy, or shared compatibility test suite exists.

## Pipeline Alignment

The contract must be introduced into the current experiment workflow, not through a third contract-only controller loop. `netzero/experiment.py` remains the public CLI/reporting orchestration for controller creation, episode timing, scenario events, evaluation, replicate pairing, and trace output. It currently has separate legacy and physical episode functions; the contract work must map both paths and may factor their shared controller lifecycle without changing either environment's transition equations.

The existing step order is the integration baseline:

```text
reset environment -> get observation -> controller.decide -> environment.step
                  -> controller.observe/feedback -> score and trace -> next decision
```

One controller decision maps to exactly one `decision_interval_minutes` interval. The environment performs its internal 1/2/5-minute physics substeps without calling the controller between them. `TransitionFeedback` is emitted once per decision interval and contains the environment's substep-aggregated actuator/resource diagnostics.

In legacy mode, the legacy adapter wraps `VirtualFarm.observe/step`; in physical mode, the physical adapter wraps `HydroponicEnvironment.reset/step`. Both produce the same controller-facing contract objects. Do not add a third episode implementation or fork event scheduling, crop-risk scoring, paired-seed logic, or summary generation. The current `legacy`, `physical`, and `compare` command modes stay usable throughout migration.

Forecast construction also stays in the scenario/runner path. The contract receives only the forecast bundle eligible at the current decision timestamp. It must not pass the full `Climate` object or future realized grid arrays through a compatibility object.

### Existing Call Map

| Stage | Legacy `run_episode()` | Physical `run_physical_episode()` | Contract target |
|---|---|---|---|
| Start | Build `VirtualFarm`, controller, climate/grid | Build `NetZeroAdapter`, controller, scenario | `ControllerRunInfo`, adapter reset |
| Input | `farm.observe()` plus `Context` | flattened adapter observation plus issued-forecast `Context` | `DecisionContext` |
| Decision | `ctrl.decide(obs, ctx)` | `ctrl.decide(obs, ctx)` | `Controller.decide(context)` |
| Transition | `farm.step(control)` | `adapter.step(control, weather, grid, restrictions)` | environment adapter consumes validated commands |
| Feedback | `farm.observe()` then `ctrl.observe(...)` | `StepResult.observation` then `ctrl.observe(...)` | `TransitionFeedback` once at interval end |
| Evaluation | fuzzy score from `VirtualFarm.state`, metrics/trace | fuzzy score from physical state, metrics/trace | stays in `netzero/experiment.py`; truth stays out of controller inputs |

This maps existing behavior only. No runner or controller migration is part of Phases 0-2.

## Proposed API

```python
class Controller:
    def reset(self, run: ControllerRunInfo) -> None: ...
    def decide(self, context: DecisionContext) -> ControllerDecision: ...
    def observe(self, feedback: TransitionFeedback) -> None: ...
```

`DecisionContext` is immutable and contains a unique decision ID, ISO-8601 timestamp, decision interval, typed observation, capability set, and forecasts available at that timestamp. `ControllerDecision` contains explicit device commands and optional diagnostics. `TransitionFeedback` contains the next observation and requested/feasible/actual command results, but no evaluation-only truth.

## Observation Contract

Each signal includes `value`, `unit`, `valid`, `age_seconds`, `uncertainty`, and `source`. A missing value is represented with `valid=false`, never by replacing it with zero. Values use documented unit identifiers. Timestamps include a timezone.

```json
{
  "schema_version": "1.0",
  "decision_id": "episode-7:step-12",
  "timestamp": "2026-12-13T03:00:00Z",
  "decision_interval_seconds": 900,
  "signals": {
    "water_temperature": {
      "value": 22.4,
      "unit": "Cel",
      "valid": true,
      "age_seconds": 0,
      "uncertainty": 0.1,
      "source": "probe-1"
    }
  }
}
```

Forecast items require both `issued_at` and `valid_time`. A context may contain only forecasts issued no later than the context timestamp. Perfect-profile forecasts must carry explicit provenance/quality and must not be described as operational forecasts.

## Capability and Action Contract

For each device, capabilities include facility-scoped `device_id`, functions/roles, availability, command unit, allowed values or range, safe default, and limits. An unavailable device remains listed with `available=false`.

Commands use explicit `set` or `hold` modes, with value and unit for `set`. Battery charge/discharge use power units and cannot both be positive in one interval. An omitted command uses a declared device `safe_default`; it never silently means zero or an undocumented previous value.

```json
{
  "schema_version": "1.0",
  "decision_id": "episode-7:step-12",
  "issued_at": "2026-12-13T03:00:00Z",
  "valid_for_seconds": 900,
  "commands": {
    "peltier_bank": {"mode": "set", "value": 5, "unit": "min"},
    "main_pump": {"mode": "hold"}
  }
}
```

The environment owns feasibility and safety. It reports each device command as requested, feasible after validation/interlocks, actual actuator output, and physical effect, with clipping/rejection reasons.

## Work Plan

### Phase 0 - Freeze the Existing Pipeline Boundary

- [x] Record the exact legacy and physical episode call sequence and map each existing call to a contract object.
- [x] Keep `netzero/experiment.py` as the public orchestration/CLI and identify the shared controller-lifecycle boundary across its legacy and physical episode functions.
- [x] Do not add a third contract-only episode loop; factor shared lifecycle code only as needed while leaving each environment's transition implementation separate.
- [x] Specify that one `decide` call corresponds to one decision interval; physics substeps remain private to the environment adapter.
- [x] Keep scenario events, controller construction, crop-risk scoring, paired seeds, metrics, and JSON output in their current runner stages.
- [x] Define the physical/legacy adapters as boundary conversions only; they may not change transition equations or controller policy behavior.

**Status:** Complete; the original pipeline was mapped before adapter implementation. Runner changes from Phases 3-4 are recorded in the report.

**Exit:** sequence diagrams or examples show the same controller lifecycle across both current episode paths, and the existing legacy/physical/compare CLI modes remain intact.

### Phase 1 - Freeze the Contract

- [x] Choose schema versioning and compatibility rules: v1.0; incompatible versions are rejected.
- [x] Freeze timezone-bearing ISO-8601 timestamps, unit identifiers, signal fields, valid ranges, and missing-value semantics.
- [x] Define action semantics: `set`/`hold`, omitted available devices use declared safe defaults, and battery commands are explicit and mutually exclusive.
- [x] Define forecast provenance, issue-time eligibility, valid-time expiry, and uncertainty fields.

**Status:** Complete; schema and examples are frozen here and in `hydroponic_env/contract.py`.

**Exit:** reviewed examples cover sensor readings, invalid/stale readings, device capabilities, forecasts, and actions.

### Phase 2 - Types and Validation

- [x] Add typed `DecisionContext`, `SignalObservation`, `ForecastBundle`, `CapabilitySet`, `DeviceCommand`, `ControllerDecision`, and `TransitionFeedback`.
- [x] Validate schema version, units, finite values, ranges, IDs, timezone-aware timestamps, command duration, and capability availability.
- [x] Return structured validation results for clipped/rejected commands rather than silently coercing them.
- [x] Add JSON serialization/parsers for observation, context, controller decision, run info, forecast bundle, and transition feedback.

**Status:** Complete; these DTOs became the adapter payloads in Phase 3.

**Exit:** malformed inputs fail with field-specific errors; valid payloads round-trip through JSON serialization.

### Phase 3 - Environment and Controller Adapters

- [x] Add `HydroponicEnvironmentContractAdapter` from runner I/O to `HydroponicEnvironment.reset/step()` and typed observations/feedback.
- [x] Add `VirtualFarmContractAdapter` for `VirtualFarm.observe/step()`; it declares legacy units and no actuator lag, and does not expose `simulator_truth`.
- [x] Add `LegacyControllerAdapter` from `decide(obs, ctx) -> (control, info)` to typed `ControllerDecision`/`TransitionFeedback`.
- [x] Keep old controller/environment APIs behind adapters; convert `mL`/`ml` explicitly.
- [x] Route both experiment paths through issue-filtered weather/grid views; neither controller path receives the full realized `Climate`/grid object.
- [x] Preserve controller `observe` timing: once after each environment decision interval with the same decision context.
- [x] Keep scoring, trace, and reporting in `netzero/experiment.py`; no third episode loop was added.

**Exit:** the same controller can use either environment by selecting an adapter; one and only one controller action is issued per decision interval; no controller code imports environment internals; there is no third episode loop.

**Status:** Complete at the adapter boundary. The built-in policy implementations still use their legacy internal method through `LegacyControllerAdapter`.

### Phase 4 - Migrate Controllers

- [x] Route controller A through the typed bridge and make it fall back to idle when required sensor signals are invalid.
- [x] Route B/C/D through the bridge and keep their validity masks available; skip RLS updates when modeled input signals are invalid.
- [x] Scale the hourly autonomous RLS priors/uncertainties by `decision_minutes / 60`; retain device priors whose command features are still in their profile units.
- [x] Add `SafeDefaultController`, a stateless example using only contract DTOs.
- [x] Document legacy controller method compatibility and defer removal until all callers migrate.
- [x] Exercise A/B/C/D through both environment adapters for one decision; run one-day A/B/C/D episodes in both modes.

**Status:** Complete for contract routing and bridge validation. The existing policy bodies are not rewritten; C/D's prior scaling is an initial timestep adjustment, not a facility calibration.

**Exit:** A/B/C/D run through both adapters; controller input validity is preserved; RLS time-step handling is explicit; remaining performance/calibration work is reported separately.

### Phase 5 - Compatibility and Leakage Tests

- [x] Test unknown device IDs, unavailable devices, omitted commands, hold/default semantics, invalid units/ranges, NaN/inf, and battery mutual exclusion.
- [x] Test missing/stale sensor handling without treating zero as missing.
- [x] Test that evaluation truth and `simulator_truth` never appear in controller context or feedback payloads.
- [x] Test that unissued future weather/grid values cannot be read, including midnight and forecast-expiry boundaries.
- [x] Test deterministic replay, JSON serialization, version mismatch errors, and both environment adapters.
- [x] Record legacy-versus-contract behavior on fixed seeds before changing controller policy behavior.
- [x] Run comparisons through the existing `netzero.experiment` modes and verify event timing, metric aggregation, traces, and paired-seed grouping are unchanged for legacy runs.
- [x] Run focused contract tests with `~/venv/bin/python -m unittest discover -s hydroponic_env/tests -v`.
- [ ] Run the established repository pytest suite through `~/venv` (pytest is not installed in that environment).

**Status:** Focused Phase 5 complete; repository-wide pytest suite remains unrun because `~/venv` lacks pytest.

**Exit:** the contract test suite passes for all supported controllers and both environments; migration differences are recorded, with the full repository suite still required when pytest is available in `~/venv`.

## Migration Order

1. Capture current runner behavior and golden fixed-seed outputs before changing interfaces.
2. Add contract DTOs and validation without changing the runner's control flow.
3. Add adapters at the existing `decide`/`step`/`observe` boundaries and run the same episodes through legacy mode.
4. Switch controllers incrementally via a runner flag or adapter selection; keep policy implementation unchanged while validating I/O.
5. Only after compatibility passes, update forecast access and C/D RLS time units as separately measured changes.

Do not combine an I/O migration with model, reward, timestep, or policy tuning in one change; otherwise a result difference cannot be attributed to one cause.

## Acceptance Criteria

- Every observation and action has explicit schema version, timestamp, identity, and units.
- Sensor validity, age, uncertainty, and source survive the entire path to the controller.
- Forecasts are filtered by issue time and are labeled by provenance/quality.
- Environment truth and evaluation-only data remain inaccessible to controllers.
- The environment consistently reports requested, feasible, actual, and physical-effect action stages.
- Legacy behavior remains available until migration and fixed-seed compatibility checks are complete.

## Known Migration Risks

- Existing C/D RLS priors and update units were designed around hourly steps; a typed wrapper does not make them valid at 15 minutes.
- The current legacy controller interface assumes facility-specific floating-point levels. Mapping those to explicit units must be tested device by device.
- A schema cannot turn estimated or assumed facility parameters into measured values; provenance must be preserved in capabilities/configuration.
