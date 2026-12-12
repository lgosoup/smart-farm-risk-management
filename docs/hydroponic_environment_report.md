# Hydroponic Environment - Milestone 5 Demo Report

## What Changed

Added the `hydroponic_env/` package. It contains configuration and facility adaptation, physical state, actions/observations, the substepped environment, root-zone/crop transitions, energy dispatch, scenarios, metrics, validation helpers, and focused tests. `netzero/experiment.py` was modified to add `--environment legacy|physical|compare`, physical episode execution, scenario events, replicate aggregation, and trace output.

**No simulator or controller files were deleted.** `netzero/simulator.py`, its `VirtualFarm`, the existing controllers, dashboards, and legacy experiment path remain available. The default `netzero.experiment` mode is still `legacy`.

The adapter reuses facility device IDs, units, command levels, rated power, resource rates, and some device-effect priors. It scales the old per-hour command levels to a 15-minute decision interval and converts selected priors to approximate per-hour effects marked `assumed`. It does **not** import `simulator_truth`; old hidden coefficients such as the true thermal coupling, EC uptake, process noise, and per-device true effects are not transferred. The new environment has its own assumed reservoir and thermal defaults. The crop profile contributes fuzzy target ranges, while growth coefficients remain assumed.

## How A Step Works

There is no learned “environment inference” model in `hydroponic_env`. Given the current internal state, action, configured parameters, and current weather/grid point, the transition equations calculate the next state:

1. The controller receives an observation and requests an action.
2. The environment applies availability, level bounds, interlocks, actuator lag/dead time/ramp, and power limits. It records requested, feasible, and actual output separately.
3. The decision interval is integrated using physics substeps. The transition updates water volume and configured ion masses, air/water temperature, flow, humidity/VPD, DO, pH/EC where configured, crop proxies, and energy/grid/battery accounting.
4. The environment returns simulated sensor observations with validity and uncertainty metadata. Exact internal state is kept in the evaluation trace and is not passed through the normal controller observation.

The crop model's fuzzy risk score is used by the existing controller/evaluator; it is not the physical crop-growth model. Biomass/LAI and harvest remain proxies without facility calibration and harvest measurements.

The main transition calculations are: actuator output follows an exact first-order response; reservoir volume and ion mass use inflow minus uptake, evaporation, drain, leak, and overflow; air and water temperatures use lumped heat-capacity/UA balances; humidity is stored as humidity ratio and RH/VPD are derived; DO uses saturation transfer and demand; crop growth uses intercepted PAR, RUE, and stress factors; electrical dispatch balances device load, PV, battery, grid import/export, curtailment, and unmet load. pH changes only if buffer/alkalinity parameters are configured. EC is ion-derived only if conductivity coefficients are configured; otherwise the starting EC remains a proxy.

The old controller's RLS model (`netzero/model.py`) still learns parameters from observations when controllers C/D run. That learning is separate from `HydroponicEnvironment`: the environment itself does not estimate hidden facility parameters.

| | Old `VirtualFarm` | New `HydroponicEnvironment` |
|---|---|---|
| Clock | One update per hourly experiment iteration | 15-minute action interval with configurable 1/2/5-minute physics substeps |
| Climate | Hourly sinusoidal `Climate` generator | Timestamped weather points produced from a scenario trajectory; demo repeats hourly climate values at 15-minute resolution |
| Physical state | Water temperature, flow ratio, EC, turbidity, pH; air values are refreshed from outside temperature plus a solar offset | Reservoir volume/ion mass, air/water/canopy, humidity/VPD, DO, pH/EC where configured, crop proxies, actuators, battery/grid/energy |
| Transitions | Direct hourly coefficients from `simulator_truth` | Substepped mass/heat/moisture/crop/energy balances using environment config |
| Truth and sensing | `VirtualFarm.state` plus a noisy `observe()` dictionary | Normal observation includes sensor quality fields; truth is in a separate evaluation trace |
| Evaluation | `netzero.experiment.run_episode()` | `run_physical_episode()` through `NetZeroAdapter` |

The old model is smaller, faster, and is retained as the reproducible legacy baseline. The new model has more state and conservation accounting but also more parameters that require calibration.

## Running Controllers

Run only the legacy simulator:

```bash
~/venv/bin/python -m netzero.experiment --environment legacy \
  --facility small_rack --controllers A --days 1
```

Run the new environment with an existing controller:

```bash
~/venv/bin/python -m netzero.experiment --environment physical \
  --facility small_rack --controllers A --days 1 --seed 7
```

`--controllers A` is exercised in the compound demo; `--controllers D` was smoke-tested for one seed. B/C were not run in the reported demo. C/D reuse the existing RLS controller model, whose priors and update cadence were designed around the old hourly model. The adapter scales action levels to 15 minutes but does not recalibrate those RLS coefficients or their time units. Therefore the D run only proves the integration path executes; its action quality is unvalidated. Change `--physics-step-minutes` to `1`, `2`, or `5`; the decision interval remains 15 minutes. Set `--replicates` to run consecutive seeds.

`--environment compare` runs both simulator paths. Day-level `--event` degradation/removal events are translated to both paths. `--scenario-event` is currently physical-only for grid outage, water restriction, and sensor faults; when used, the CLI intentionally suppresses paired legacy/physical deltas. The old and new equations also use different parameters, so cross-model results are descriptive even when seeds match.

## What Was Run

Python environment: `~/venv`.

Focused suite:

```bash
~/venv/bin/python -m unittest discover -s hydroponic_env/tests -v
```

Result: **16 tests passed**.

Timestep and deterministic replay report:

```bash
~/venv/bin/python -m hydroponic_env.validation
```

Physical/legacy comparison with two seeds and a compound event in the physical simulator:

```bash
~/venv/bin/python -m netzero.experiment \
  --environment compare --facility small_rack --controllers A \
  --crop basil --climate summer_south --grid kr_stylized \
  --days 1 --seed 7 --replicates 2 \
  --scenario-event degrade:peltier_bank:0.5@48 \
  --scenario-event grid_outage@48:4 \
  --scenario-event water_restriction:0@48:4 \
  --scenario-event sensor_dropout:water_temperature@48:4 \
  --out /tmp/hydroponic_m5_demo_final.json
```

The physical run used 96 decision steps at 15 minutes each and saved 96 state/action/resource trace rows per seed. Weather and grid timelines, issued forecast records, scenario events, and parameter-quality notes are included in the JSON. Replicate summaries include empirical lower/upper tail means (CVaR-style), but with only two samples these tails reduce to extreme observations.

## Measurements

Full-day convergence schedule, same 96 actions/weather at each substep resolution:

| Physics step | Device energy | Final water temp | Final flow ratio |
|---:|---:|---:|---:|
| 5 min | 0.971999 kWh | 16.4321 C | 0.88867 |
| 2 min | 0.971990 kWh | 16.4382 C | 0.88917 |
| 1 min | 0.971981 kWh | 16.4381 C | 0.88953 |

The 5-minute versus 1-minute differences were 0.000018 kWh, 0.0060 C water temperature, and 0.00085 flow ratio. All were within the explicit report tolerances. Water and power balance residuals were zero in these runs. These are simulator self-consistency results, not comparisons against measured greenhouse data.

Compound demo, physical environment only, two seeds:

| Seed | Safe-range fraction | Device energy | Grid import | Operational CO2e | Cost | Unmet load |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 100% | 1.161946 kWh | 1.161946 kWh | 0.515137 kg | 214.10 KRW | 0.013952 kWh |
| 8 | 100% | 1.256946 kWh | 1.256946 kWh | 0.559274 kg | 230.32 KRW | 0.013952 kWh |

The fault begins at physical decision step 48 (trace row 49): peltier effect is reduced to 50%, grid availability is zero for four steps, freshwater availability is zero for those steps, and the water-temperature sensor drops out for those steps. The outage produces reported unmet load. The crop score uses the repository fuzzy basil profile; EC, pH, and turbidity remain proxy inputs where the profile has no chemistry calibration.

In these two runs, `water_in_l` stayed at zero, so the water restriction did not change water use. The sensor dropout appears in the trace validity mask, but the existing threshold controller API receives flattened values and ignores that mask; it holds the last reading during dropout.

Carbon-aware controller smoke run, one seed, same physical environment and nominal scenario: threshold used 0.879992 kWh; carbon-aware used 0.641483 kWh. Both scored 100% in range in this run. This is a single smoke result with assumed physical parameters and a perfect-profile forecast. It is not evidence of a repeatable saving or a validated performance improvement.

The one-seed carbon-aware run reported 0.275954 kg operational CO2e and 107.13 KRW versus 0.386649 kg and 150.72 KRW for threshold under the stylized grid profile. Since `n=1`, there is no meaningful estimate of between-seed uncertainty.

## Comparison Limits

The legacy simulator cannot represent the grid outage, water restriction, or sensor-dropout events used in the compound physical run. The CLI therefore labels cross-environment results descriptive and does not compute paired differences when `--scenario-event` is supplied. The legacy and physical simulators also use different equations and parameterizations.

The legacy nominal runs in this command used 1.0778 kWh (seed 7) and 1.4090 kWh (seed 8); the physical runs included the compound events and used 1.1619 and 1.2569 kWh. Those rows are intentionally not converted into savings percentages because the applied scenarios differ.

The weather trajectory is generated from the repository's stylized `summer_south` climate profile. It repeats hourly sinusoidal conditions at 15-minute resolution; rain and wind remain at defaults. Grid carbon intensity and tariff come from `kr_stylized.json`. Reservoir, thermal, actuator, crop-growth, and other unavailable facility parameters are assumptions. Forecast records are issued-time-filtered but use perfect future values from the scenario trajectory, so forecast error and real-world forecast availability are not validated.

The 95% confidence interval is a normal approximation. With two seeds, it is not a robust statistical guarantee. No claim of global applicability, calibrated yield, real-facility energy saving, or Net-Zero performance follows from this demo.

