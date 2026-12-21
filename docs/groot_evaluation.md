# GROOT Physical Evaluation

## Purpose

GROOT is the paired evaluation pipeline in `netzero/batch.py`. It compares the existing threshold controller (`A`) with the learned carbon-aware controller (`D`) on the **new physical environment**.

It evaluates electricity, operational carbon, PV/storage scenarios, outages and crop safety. It is a simulation evaluation; it does not run a real greenhouse or real hardware.

## Commands

```bash
python -m netzero.batch
```

```bash
python -m netzero.batch \
  --facility evaluation_greenhouse \
  --aux-w 60 \
  --workers 2 \
  --out netzero/results/groot.csv
```

For a continuous annual run:

```bash
python -m netzero.batch --annual --out netzero/results/groot_year.csv
```

Safety policy options:

```bash
python -m netzero.batch \
  --minimum-rate 1.0 \
  --allowed-danger-h 0 \
  --unmet-scope all
```

## Execution Path

`netzero.batch` calls `run_physical_episode()`. It does not call the legacy `VirtualFarm` from `netzero/simulator.py`.

For each paired case it:

1. Runs controller `A` on the physical environment with normal grid power.
2. Sizes PV and battery from the baseline demand and the same weather window.
3. Runs `A` and `D` for normal, renewable and outage scenarios.
4. Computes safety, energy, carbon, water, fuel, PV, battery and area-normalized metrics.
5. Calculates savings only when both baseline and candidate pass the safety policy.

`A` is the threshold baseline. `D` is the learned carbon-aware controller. Both use the physical environment adapter and controller I/O contract.

## Facility and Sites

The default facility is `evaluation_greenhouse`:

- Cultivation area: `8 m2`
- Geometry: `4 x 3 x 2.5 m`
- Cover area: `47 m2`
- Volume: `30 m3`
- Reference delivered flow: `10 L/min`
- Devices: heat-pump heating, heat-pump cooling, diesel backup heater, circulation pump, aerator, ventilation fan, nutrient doser and fresh-water valve

The profile is `netzero/profiles/facilities/evaluation_greenhouse.json`. Geometry, flow calibration and several physical coefficients are assumptions unless explicitly marked otherwise.

GROOT evaluates:

| Site | Coordinates | Grid profile |
|---|---|---|
| `jeju` | 33.50 N, 126.53 E, UTC+9 | `kr_annual_2023` |
| `danang` | 16.05 N, 108.20 E, UTC+7 | `vn_annual_2024` |

Default jobs vary crop (`lettuce`, `basil`), January/August windows, and auxiliary load (`60 W` by default).

## Weather Data

`netzero/power.py` loads hourly NASA POWER data. Requested fields are:

- `T2M`: air temperature
- `RH2M`: relative humidity
- `ALLSKY_SFC_SW_DWN`: surface shortwave radiation
- `WS2M`: wind speed

The first run downloads local-calendar 2023 data and caches the raw response in:

```text
netzero/results/jeju.json
netzero/results/danang.json
```

Future runs reuse those files. Missing, non-finite or fill-value records fail the loader instead of being silently invented.

## Forecast Handling

NASA POWER data in GROOT is a **historical realized trajectory**, not a weather forecast.

The hourly weather record is repeated for four 15-minute controller decisions. For `hourly_weather` runs, the scenario intentionally creates no future forecast records because historical observations are not forecasts. The controller-facing forecast view therefore persists the current weather/grid value when it requests a future value.

Consequently, GROOT does not evaluate forecast skill or forecast error. It evaluates controller behavior on a fixed historical trajectory with persistence-style forecast fallback.

## Grid Data

GROOT uses annual constant grid factors:

- Jeju: `0.4173 kgCO2e/kWh`
- Da Nang: `0.6187 kgCO2/kWh`

Each annual grid file contains 24 repeated hourly values. Since the factor is constant, shifting load between hours cannot change grid carbon. The annual files do not include electricity prices, so cost is unavailable/excluded for those runs.

## Scenarios S1-S3

| Scenario | Power system | Faults | Meaning |
|---|---|---|---|
| S1 | Normal grid | None | Baseline grid operation |
| S2 | PV + battery | None | Renewable supply and storage |
| S3 | PV + battery or grid setup | One-hour grid outage every seven days | Reliability under outage |

Rows marked `primary=True` are the intended comparison rows. Normal-grid rows shared between S1 and S2 are cross-checks, not independent statistical samples.

## PV and Battery Sizing

PV and storage are sized per weather window from controller `A`:

1. Run `A` with normal grid power.
2. Measure baseline total load over the same weather window.
3. Estimate PV yield from irradiance and temperature.
4. Size PV to cover approximately `60%` of baseline demand.
5. Size battery capacity for approximately four mean-load hours plus one hour of essential pump/aerator demand.
6. Start the battery at `10% SOC`.

This is an evaluation assumption, not an installed-system design or measured PV/battery specification.

## Physical State Transition

Each episode uses a 15-minute controller decision interval and a default 5-minute physics substep. One controller action is held for the full decision interval; the controller is not called for each substep.

For every physics substep, `HydroponicEnvironment`:

1. Applies device availability, command limits, actuator lag, dead time, ramp limits and interlocks.
2. Calculates device electrical load, thermal output, fuel use and resource use.
3. Dispatches PV, battery and grid power, recording import, export, curtailment and unmet load.
4. Updates reservoir volume with inflow, crop uptake, evaporation, drain, leak and overflow.
5. Updates configured ion masses and nutrient dosing/losses.
6. Updates greenhouse air and water temperatures using thermal capacity and UA balances.
7. Updates flow, humidity ratio, RH, VPD, canopy temperature and condensation.
8. Updates dissolved oxygen using saturation transfer and oxygen demand.
9. Updates pH/EC when the required buffer or ion calibration data are configured.
10. Updates crop proxy state: biomass, LAI, DLI, GDD and stress dose.
11. Generates sensor observations with configured bias, uncertainty, dropout and validity metadata.

The environment returns one observation and one aggregated transition result at the end of the 15-minute interval. Internal truth is used for evaluation and safety metrics, not passed to the controller.

## Safety Gate

`netzero/safety.py` checks numeric ranges for:

- Air temperature, day and night
- Water temperature
- Relative humidity
- Dissolved oxygen
- pH
- EC
- DLI
- Crop-specific danger limits
- Wetness/condensation duration
- Unmet electrical load

It reports per-variable compliance, maximum and longest deviation, `crop_danger_h`, `crop_hazards`, `unmet_load_kwh`, `essential_unmet_kwh`, `safety_pass` and `safety_failures`.

GROOT savings are safety-gated. `netzero.batch.savings()` returns no saving percentage when either baseline or candidate fails the policy, or when the baseline metric is zero.

## Output CSV

Default output:

```text
netzero/results/groot.csv
```

Important fields include:

- `site`, `crop`, `period`, `facility`
- `scenario`, `primary`, `label`
- `grid`, `aux_w`
- `total_load_kwh`, `grid_import_kwh`, `grid_export_kwh`
- `pv_kwh`, `battery_throughput_kwh`
- `co2e_total_kg`, `co2_kg_m2_day`
- `electricity_saving_pct`, `carbon_saving_pct`
- `numeric_in_range_rate`, `crop_danger_h`, `safety_pass`
- `safety_failures`, `unmet_load_kwh`, `essential_unmet_kwh`
- `kwh_m2_day`, `scr`, `ssr`

The current batch labels controller `D` as `ours`.

## What GROOT Does Not Prove

GROOT results are not field validation. They do not prove:

- Real greenhouse energy savings
- Real crop yield or quality improvement
- Forecast accuracy
- Correctness of assumed facility geometry or device coefficients
- Lifecycle carbon neutrality
- Correct operation of physical hardware

Those claims require measured facility data, calibrated parameters, real forecast records, power meters and harvest observations.
