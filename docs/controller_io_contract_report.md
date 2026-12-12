# Controller I/O Contract Report

## Status

**Phases 0-4 implemented and exercised.** Schema v1.0 is wired into both existing experiment paths through boundary adapters. Phase 5 broader compatibility/leakage testing remains.

## Baseline Audit

- Legacy policy methods still accept a Mapping-compatible observation and `Context`; `LegacyControllerAdapter` wraps their float-level outputs as typed decisions.
- `VirtualFarmContractAdapter` and `HydroponicEnvironmentContractAdapter` convert both environment APIs to `ObservationFrame` and `TransitionFeedback`.
- `LegacyObservationView` retains validity, age, and uncertainty attributes while supporting old value indexing. Built-in A/B/C/D check required sensor validity and fall back to idle on invalid required signals; C/D skip RLS updates for invalid modeled signals.
- `CapabilitySet` declares canonical units, levels, availability, safe defaults, and battery limits. Validation clips supported out-of-range values with warnings and rejects unknown, unavailable, or wrong-unit commands.
- Both episode paths pass issue-filtered weather/grid forecast views; raw full `Climate`/grid profiles are no longer passed into controllers by the runner.
- No simulator was deleted. `netzero/experiment.py`, `netzero/controllers.py`, `netzero/model.py`, and new `hydroponic_env` adapter/example modules changed.
- Phases 0-2 froze/mapped the pipeline and implemented v1.0 DTOs; Phases 3-4 connected adapters and routed A/B/C/D through the contract bridge.
- Built-in policy algorithms remain behind a compatibility adapter; the native typed example is `SafeDefaultController`.

## Current Pipeline Boundary

The contract migration must preserve this controller lifecycle in `netzero/experiment.py`:

```text
create controller and environment -> reset -> observation -> decide -> step
                                  -> observe/feedback -> score/trace -> repeat
```

There remain separate `run_episode()` and `run_physical_episode()` transition loops in the same module. Both now build a `DecisionContext`, call `LegacyControllerAdapter.decide()`, step through the relevant environment adapter, then send `TransitionFeedback` to `LegacyControllerAdapter.observe()`. `netzero/experiment.py` still owns CLI/reporting, events, risk evaluation, metrics, seeds, and results. No third episode loop was added.

Current cadence is one controller action per decision interval. The physical environment integrates internal substeps and returns one observation/transition result at the decision boundary. Legacy mode remains hourly. Compare mode runs both; scenario events accepted only by the physical environment are explicitly marked unmatched.

## Implementation Record

Update this section when work starts:

- Implemented schema version: `1.0`
- Files added/changed: `hydroponic_env/contract.py`, `hydroponic_env/controller_adapters.py`, `hydroponic_env/examples.py`, `hydroponic_env/__init__.py`, `hydroponic_env/tests/test_controller_contract.py`, `netzero/experiment.py`, `netzero/controllers.py`, `netzero/model.py`.
- Legacy adapters: `LegacyControllerAdapter`, `VirtualFarmContractAdapter`, and `HydroponicEnvironmentContractAdapter`.
- Controllers migrated: A/B/C/D are routed through the typed bridge; policy algorithms remain legacy implementations. Added native `SafeDefaultController` example.
- Compatibility changes/deprecations: old controller/environment APIs and CLI modes remain available; none deprecated yet.

## Verification Record

Record the exact test command/environment and results here:

- Contract tests: `~/venv/bin/python -m unittest discover -s hydroponic_env/tests -v` — 28 tests passed, including contract and adapter tests.
- Existing runner flow preserved: A/B/C/D one-step tests pass against both adapters; one-day A/B/C/D runs completed in both modes; no third loop was introduced.
- Controller/environment adapter tests: legacy seed 7 threshold remained at `1.0778 kWh`, matching the pre-bridge baseline. Physical A/B/C/D one-day run completed with seed 17.
- Forecast-leakage tests: DTO rejects forecasts issued after decision time; both runner paths now receive only issued-time-filtered forecast views.
- Legacy fixed-seed comparison: seed 7 small-rack A, one day, safe-range `100%`, energy `1.0778 kWh` before/after bridge.
- Full-run smoke: ran separately with `--environment legacy` and `--environment physical`, each using `--facility small_rack --controllers A B C D --days 1 --seed 17 --replicates 1 --no-series`; both completed.
- Known failures or deferred items:
- Built-in controller methods remain legacy APIs inside `LegacyControllerAdapter`; only `SafeDefaultController` implements the v1 DTO API natively.
- C/D RLS autonomous drift priors and uncertainty scale by `decision_minutes / 60`; device-effect priors retain their facility command units. This is a timestep adjustment, not facility calibration.
- Legacy controller code can inspect validity via `LegacyObservationView.valid_mask`; this is not a typed-native controller migration.
- Forecast values in demo scenarios remain perfect-profile assumptions, not measured forecast-error performance.

### One-Day Controller Smoke Results (Seed 17)

These are integration smoke values for `small_rack`, `basil`, `summer_south`, and `kr_stylized`, not a fair performance comparison between environments. The equations and assumed parameters differ; each cell is one seed.

| Controller | Legacy safe-range | Legacy kWh | Physical safe-range | Physical kWh |
|---|---:|---:|---:|---:|
| A threshold | 100% | 1.2621 | 100% | 0.8970 |
| B alert-only | 4.17% | 0.0984 | 6.25% | 0.1635 |
| C learned | 100% | 0.9666 | 100% | 0.6117 |
| D carbon-aware | 100% | 0.9391 | 100% | 0.6287 |

The B result is low in-range time because that controller only acts at alert level; it is recorded as an observed one-day outcome, not a general ranking. A/B/C/D also completed a one-decision adapter test against both environments. The native `SafeDefaultController` was tested separately.

### One-Day Smoke Results (Seed 17)

These values verify that every controller completed the runner path; they are not a paired performance claim because the two environments use different dynamics and assumed parameters.

| Controller | Legacy safe-range | Legacy kWh | Physical safe-range | Physical kWh |
|---|---:|---:|---:|---:|
| A threshold | 100% | 1.2621 | 100% | 0.8970 |
| B alert-only | 4.17% | 0.0984 | 6.25% | 0.1635 |
| C learned | 100% | 0.9666 | 100% | 0.6117 |
| D carbon-aware | 100% | 0.9391 | 100% | 0.6287 |

The low B safe-range fraction is an observed result of its alert-only strategy in this one-day run. It is recorded as-is, not interpreted as a general ranking. Each result uses one seed and assumed physical parameters.
