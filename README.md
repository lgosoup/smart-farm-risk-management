# Net-Zero Smart Farm: Adaptive, Carbon-Aware Control for Hydroponics

Smart farms protect crops from an unstable climate, but they pay for it with electricity: chillers, pumps, fans and nutrient dosing run around the clock, and most of that power still comes from fossil fuels. This project keeps hydroponic crops in their safe range **while using as little energy and carbon as possible**. It learns how each farm actually behaves, predicts what each device plan would do, and picks a low-energy plan among those with the lowest predicted risk.

> This repository started as a smart-farm **risk management** system (fuzzy-logic risk scoring, alerts, plain-language LLM explanations). The net-zero control in `netzero/` was built on top of it, which is why the repository name and the title differ.

**In one sentence:** *safety first, then the least energy and carbon, learned per farm instead of hand-tuned.*

**Results at a glance** (simulation, basil, physical greenhouse model, compared with standard rule-based control in the same greenhouse):

| Mode | What it does | CO₂ | Hours of crop danger |
|---|---|---|---|
| Saving | protects the crop about as well as standard control, with less energy | **−25 %** (2,343 → 1,752 kg) | 716 → 290 h |
| Protecting | uses about as much carbon as standard control, protects the crop more | −4 % (2,343 → 2,260 kg) | **−86 %** (716 → 98 h) |

- Totals of 18 test periods of 21 days: 9 months in Jeju and 9 in Da Nang (NASA POWER weather, 2023), mean of 2 random seeds. None of these months was used to choose the settings.
- With the same solar panels (4 kWp) and battery (6 kWh) on both, the saving mode leaves 45 % less carbon (463 → 254 kg).
- The saving mode emitted less in all 18 periods. Its danger hours were higher than standard control in 6 of them.
- This needs a greenhouse with a dehumidifier and LED lamps. With basic devices only, the adaptive controller emitted 18 % **more**.

These are simulation results with assumed facility parameters, not field measurements. Net zero is not reached: operating carbon remains, and the carbon of making panels and batteries is not counted. Details: [`docs/절약형_제어.md`](docs/절약형_제어.md) (Korean).

## The problem

1. **Net-zero needs agriculture to change too.** Heatwaves and irregular weather push more food into controlled environments such as hydroponic smart farms.
2. **Smart farms protect crops, but run on electricity.** Chillers, pumps, fans and dosing run all day. Electricity becomes the main climate cost of the farm, and it peaks in hot summers, exactly when cooling is needed most.
3. **Conventional control wastes that energy.** The usual rule is "above X °C, run the chiller for a fixed time". It runs devices longer than needed, cannot tell an efficient chiller from a weak old one, and ignores *when* the power is used.
4. **Every farm is different.** Insulation, device age and layout change how much each device actually helps, so a hand-tuned controller has to be redesigned for every site.

So the goal is a controller that **(1) keeps the crop safe first, (2) learns each facility by itself, and (3) among the safe options uses the least energy and carbon.**

## Architecture

### Whole system

```mermaid
flowchart LR
    subgraph IN["Inputs"]
        S["Sensors<br/>water temp, pH, EC,<br/>flow, turbidity"]
        CP["Crop profile<br/>(safe ranges from<br/>Nongsaro + papers)"]
        FP["Facility profile<br/>(device list by role)"]
        GP["Grid profile<br/>(CO₂/kWh, price)"]
        CAM["Camera<br/>(leaf images)"]
    end

    subgraph RISK["Risk assessment — fuzzyLogic/"]
        FZ["Fuzzy engine<br/>28 rules → risk 0–100"]
    end

    subgraph NZ["Net-zero control — netzero/"]
        LM["Learned farm model<br/>(RLS)"]
        OPT["Optimizer<br/>safety first → least<br/>energy/CO₂/cost"]
    end

    subgraph OPS["Field loop — orchestrator.py"]
        AP["Alert-time device plan<br/>(fuzzyLogic/control)"]
        LLM["LLM explanation"]
        BAN["Daily rule tuning<br/>(bandit)"]
    end

    subgraph SIM["Evaluation"]
        VF["Virtual farm<br/>(netzero/simulator.py)"]
        HE["Physical environment<br/>(hydroponic_env/)"]
        EXP["Experiments<br/>netzero/experiment.py"]
    end

    S --> FZ
    CP --> FZ
    FZ --> OPT
    FP --> OPT
    GP --> OPT
    LM <--> OPT
    FZ --> AP --> CMD["Device commands<br/>(Arduino pins)"]
    OPT --> CMD
    FZ --> LLM
    CAM --> BAN --> FZ
    OPT <-->|"I/O contract v1.0"| VF
    OPT <-->|"I/O contract v1.0"| HE
    VF --> EXP
    HE --> EXP
```

There are two control paths. Both use the same fuzzy risk engine to decide whether the crop is safe.

| Path | Code | Runs | Status |
|---|---|---|---|
| Alert-time device plan | `fuzzyLogic/control/` | only when the risk level is **Warning or higher** | driven by `orchestrator.py`, the hourly loop for the real Arduino rack |
| Continuous energy/carbon-aware control | `netzero/` | **every hour**, alert or not | evaluated **in simulation only**; not yet connected to `orchestrator.py` |

All energy and carbon results in this README come from the continuous path. It decides every 15 minutes in the physical model and every hour in the older virtual farm. Claiming field performance would additionally need command delivery, acknowledgement, actuation, sensor feedback and power metering to be verified on real hardware.

### One control step

```mermaid
sequenceDiagram
    participant Env as Farm (real or simulated)
    participant C as Controller
    participant M as Learned model
    participant F as Fuzzy engine
    Env->>C: sensor readings (+ validity), weather & grid forecast issued so far
    C->>C: list candidate device plans (only devices whose role is needed now)
    loop each candidate
        C->>M: predict water state 1–3 h ahead
        C->>F: risk and safe-range check of the prediction
        C->>C: cost = energy·CO₂·price + nutrients/water + switching − value of pre-cooling
    end
    C->>Env: safest plan first, then the cheapest among the safe ones
    Env->>C: what actually happened
    C->>M: update the model with the prediction error (RLS)
```

## How it works — and why

### 1. Fuzzy risk assessment: "how safe is the crop?"
- **Principle.** Each sensor value belongs to overlapping sets such as *stable*, *rising*, *warning* with a degree from 0 to 1. Twenty-eight rules (Mamdani inference) combine the five water variables into one risk score from 0 to 100 and a level: Stable / Watch / Caution / Warning / Danger / Emergency.
- **Why this way.** Crop stress is gradual and comes from combinations ("warm water *and* low flow" is worse than either alone). Hard thresholds jump from fine to alarm at one decimal; fuzzy sets give a smooth score and every result records which rules fired, so a grower can see why.
- **What it adds.** One readable number that both controllers and the LLM explanation use; spike, trend and slow-recovery checks; suspicious sensor values are flagged instead of trusted.

### 2. Learned farm model: "what will happen if I run this device?"
- **Principle.** For each water variable the controller keeps a small linear model: next value = current value + heat exchange with outside air + sun + the effect of each device. After every hour it compares prediction with reality and corrects the coefficients with recursive least squares (RLS), a few multiplications per update.
- **Why this way.** The device's spec sheet says what it *should* do; the farm shows what it *actually* does. Learning from the farm's own data replaces per-site hand tuning. A linear model is enough because one hour of change is small, and its coefficients stay readable (for example, how many °C one minute of a given chiller removes).
- **What it adds.** It discovers that an old chiller is weaker than its spec and moves load to the efficient one — the main source of the ~40% saving in the two-chiller greenhouse. Water-temperature prediction error roughly halves after the first day (about 0.15 → 0.08 °C), and it re-adapts when a device degrades or is removed.

### 3. Optimizer: "safe first, then cheapest"
- **Principle.** Every hour the controller lists candidate device plans, predicts 1–3 hours ahead with the learned model, and ranks them in two stages: first by predicted safe-range violation (lexicographic, so energy can never buy away safety), then by a weighted cost of electricity, carbon, price, nutrients, water, switching wear and over-control.
- **Why this way.** A single weighted sum lets a big enough saving outweigh crop risk; putting safety in a separate first stage removes that trade. Only devices whose *role* is needed right now are varied, which keeps the exhaustive search small.
- **What it adds.** Devices run only as long as the prediction says they are needed — the source of the ~20% saving even in the small rack, which has a single cooler.

### 4. Carbon-aware scheduling and pre-cooling: "use power when it is cleaner"
- **Principle.** The same kWh emits more CO₂ in a fossil-heavy evening peak than at sunny midday. The carbon-aware controller weights energy by the hour's carbon intensity and price, and if the model predicts the water will need cooling soon, it may cool the reservoir a little earlier, in a cleaner hour, using the water as a thermal battery (minus what leaks back through the walls).
- **Why this way.** A nutrient reservoir is a large mass of water that changes temperature slowly, so it can store "cold" for a few hours at no hardware cost.
- **What it adds.** About +2 percentage points of CO₂ and cost reduction under the assumed Korean hourly profile. With a flat annual-average factor the gain is zero by definition; it grows with real hourly grid data, time-of-use prices or on-site solar.

### 5. Plug-and-play facilities: "describe devices by role"
- **Principle.** A facility is a JSON list of devices with a *role* (`water_temp_down`, `flow_up`, `ec_up`, ...), power, allowed levels and a rough prior effect. Controllers look for roles, never for device names.
- **Why this way.** Farms differ mainly in which devices they have. Separating "what the farm has" from "how to control it" lets the same controller run a one-cooler rack and a two-chiller greenhouse.
- **What it adds.** Adding, removing or replacing a device is a one-file change; the learned model rebuilds for the new list.

### 6. Two simulators behind one interface: "test without a farm"
- **Virtual farm** (`netzero/simulator.py`): hourly, simple coefficients plus noise; its true parameters are hidden from the controller. Fast and reproducible — the main benchmark.
- **Physical environment** (`hydroponic_env/`): 15-minute decisions with 1–5-minute physics substeps; separate air, water and canopy temperatures, water and nutrient mass balance, humidity, dissolved oxygen, crop growth proxy, solar, battery and grid. More realistic structure, but every parameter is an assumption until calibrated.
- **I/O contract v1.0** (`hydroponic_env/contract.py`): every sensor value carries its unit, validity, age and uncertainty; every command has a unit; controllers only see forecasts already issued at decision time and never the simulator's hidden truth. The same controller runs on either simulator, and later on real hardware, without changes.
- The two simulators use different equations, so results are compared within one simulator, never across them.

### 7. Field-loop helpers (`orchestrator.py`)
- **LLM explanations** (`llm/`): a local Qwen3-4B explains the current state and the decision in plain language. It only explains; it never changes the risk level.
- **Daily rule tuning** (`fuzzyLogic/improvement/`): once a day a UCB1 bandit tries one small, bounded change to the risk rules and keeps it if leaf health (camera green index) and alert counts improve.
- **Crop profiles** (`smartfarm/`, `research/`): safe ranges for each crop are extracted from Korean agricultural documents (Nongsaro) and papers, so a new crop does not need hand-written thresholds.

## Results

### Standard against adaptive control (physical model, latest)

The adaptive controller decides every 15 minutes. It predicts each device plan 45 minutes ahead, keeps the plans with the lowest predicted risk, and among those picks the smallest `deviation from the target + strength × energy`. Strength is the only difference between the two modes: 8 for saving, 1 for protecting. Both were chosen on Jeju January and Da Nang August, then fixed.

**Hours of crop danger** (basil): air below 12 °C or above 35 °C by day, humidity 85 % or more, leaves wet for 4 hours or more, water above 30 °C, dissolved oxygen or pH out of limits, or a day with too little light.

| 18 test periods | Standard | Saving | Protecting |
|---|---|---|---|
| CO₂ (kg) | 2,343 | 1,752 | 2,260 |
| Jeju / Da Nang | 1,036 / 1,307 | 741 / 1,010 | 931 / 1,329 |
| Energy used (kWh) | 4,588 | 3,409 | 4,359 |
| Hours of crop danger | 716 | 290 | 98 |

Sudden changes, saving mode, neither controller told in advance (these months had been looked at before with another setting, so this is a check, not a test):

| | CO₂ (kg) | Hours of crop danger |
|---|---|---|
| Da Nang June, +4 °C on days 8 to 12 | 193 → 181 (−6 %) | 115 → 86 (−25 %) |
| Jeju December, heat pump at 70 % from day 8 | 190 → 134 (−29 %) | 65 → 24 (−63 %) |

Standard control is a set of common rules that we put together, not a measured farm. Tuned separately for each region, it can come close to the adaptive controller or beat it in some cases. No run of either controller met the strict safety policy (every variable in range 100 % of the time), so these are comparisons, not proof of safe operation.

```bash
python -m netzero.two_comparisons test 0,1 netzero/results/two_comparisons_test.json      # the 18 periods
python -m netzero.self_supply run netzero/results/self_supply_loads.json 0,1              # same solar and battery for both
python -m netzero.changing_conditions netzero/results/changing_conditions.json            # heat wave, weaker heat pump
python -m netzero.replay_export jeju 2                                                    # playback file for the 3D view in unity/
```

### Earlier prototype (hourly virtual farm)

These older numbers come from a simpler simulator. Do not compare them with the results above.

Virtual farm, basil, southern-summer weather, 7 days, assumed hourly Korean grid profile (`kr_stylized`). Savings are relative to the threshold controller.

- **Threshold (baseline):** turns devices on when a sensor crosses a fixed limit, for a fixed time. Common practice today.
- **Learning:** optimizes every hour with the learned farm model.
- **Carbon-aware:** Learning + hourly carbon intensity, price and reservoir pre-cooling.

| Scenario | Controller | Safe-range time | Electricity (kWh) | Energy saved | CO₂ reduced | Cost saved |
|---|---|---|---|---|---|---|
| Small Arduino rack | Threshold | 100% | 8.6 | - | - | - |
| | Learning | 100% | 6.7 | 21.6% | 23.0% | 19.2% |
| | Carbon-aware | 100% | 6.8 | 20.9% | 22.3% | 18.6% |
| Mid-size greenhouse (2 chillers) | Threshold | 100% | 53.0 | - | - | - |
| | Learning | 100% | 31.5 | 40.5% | 41.5% | 41.3% |
| | Carbon-aware | 100% | 30.6 | **42.2%** | **42.9%** | **43.3%** |
| Poorly insulated greenhouse | Threshold | 64.9% | 51.6 | - | - | - |
| | Learning | 61.9% | 42.4 | 17.8% | 17.7% | 19.2% |
| | Carbon-aware | 62.5% | 42.5 | 17.7% | 17.6% | 19.4% |
| Mid-size greenhouse + heatwave + chiller A drops to 50% on day 3 | Threshold | 100% | 77.6 | - | - | - |
| | Learning | 81.5% | 52.8 | 31.9% | 33.2% | 31.7% |
| | Carbon-aware | 81.5% | 52.5 | 32.3% | 33.3% | 32.8% |
| Small rack + strawberry + vent fan removed on day 2 | Threshold | 100% | 12.6 | - | - | - |
| | Learning | 100% | 10.3 | 18.4% | 19.6% | 16.2% |
| | Carbon-aware | 100% | 10.4 | 17.7% | 19.0% | 16.0% |

How to read it:
- **Safe-range time** = share of hours in which all five water variables (water temperature, pH, EC, flow, turbidity) are at least half inside the crop's fuzzy *stable* set. It is a fuzzy-membership measure, not a guarantee of crop health.
- **Most of the saving comes from learning the facility** (running devices only as long as needed, and preferring the efficient chiller). Carbon-aware scheduling adds about 2 points on top, and only because the grid profile has hour-to-hour differences.
- **Where it is weaker.** In the leaky greenhouse safe-range time is 2–3 points below the baseline, and a sudden chiller failure during a heatwave lowers it to 81.5% while the threshold controller, which simply runs everything longer, keeps 100%. Faster fault detection and a fallback when no plan can stay in range are the next steps.
- **Grid data.** `kr_stylized` is an assumed scenario. The published annual averages `kr_annual_2023` (0.4173 kg/kWh) and `vn_annual_2024` (0.6187 kg/kWh) are included; with them CO₂ follows electricity one-to-one and load shifting gains nothing.

## Features

| Module | What it does |
|---|---|
| Risk assessment (`fuzzyLogic/`) | 28 fuzzy rules (Mamdani inference, centroid defuzzification) over water temperature, pH, EC, flow and turbidity. Risk levels: Stable / Watch / Caution / Warning / Danger / Emergency. Detects spikes, worsening trends and slow recovery; flags suspicious sensor values; escalates to Emergency after three consecutive Danger results. Every result records which rules fired. |
| Device planning (`netzero/`, `fuzzyLogic/control/`) | Compares combinations of chiller, circulation pump, air pump, vent fan, nutrient pump and fresh-water valve with a 3-hour lookahead. Converts the chosen plan into Arduino pin commands, with a safe chiller sequence (pump and fan on first, off last). |
| Facility profiles (`netzero/profiles/facilities/`) | Device lists by role, power and effect. Included: small Arduino rack, mid-size greenhouse with two chillers, poorly insulated greenhouse, and `heated_rack` (heat pump heating/cooling with a diesel backup heater; its size is a placeholder). A device can carry a `physical` block (heat in watts, COP, fuel) and a facility an `envelope` block (cover area, volume, air changes) for the physical simulator. |
| Learned dynamics (`netzero/model.py`) | RLS model of heat loss, per-device cooling effect and nutrient change. Re-adapts when a device degrades or is removed. |
| Grid profiles (`netzero/profiles/grid/`) | Hourly CO₂ intensity (kg/kWh) and optional time-of-use price. `kr_annual_2023` (0.4173) and `vn_annual_2024` (0.6187) are published annual averages with no price; `kr_stylized` (default) is an assumed hourly scenario. With an annual constant, shifting load between hours does not change CO₂. |
| Virtual farm & experiments (`netzero/simulator.py`, `netzero/experiment.py`) | Simulated farm whose true parameters are hidden from the controller. Scenarios: heatwave, device degradation, device removal, crop change. Results report CO₂ by scope (electricity, heating fuel, fertilizer, embodied) and KPIs; items not modeled yet are `null` and listed under `excluded`. |
| Physical environment (`hydroponic_env/`) | A second, more detailed simulator: 15-minute decisions with 1/2/5-minute physics substeps, separate air/water/canopy temperatures, water and nutrient mass balance, humidity/VPD, dissolved oxygen, crop growth proxy, PV, battery and grid. Heating and cooling are computed in watts with COP curves (heat pump COP falls with outdoor temperature and at full output), fuel heaters report fuel CO₂ separately, pump and LED power become heat, the air pump sets dissolved oxygen through kLa, and sensors have datasheet-based noise and a per-run bias. Device and sensor values come from the team's equipment research; facility sizes and the remaining parameters are assumptions. Controllers talk to both simulators through a versioned I/O contract (`hydroponic_env/contract.py`). |
| Self-tuning rules (`fuzzyLogic/improvement/`) | Once a day a UCB1 bandit tries one small, bounded change to the risk rules and scores it by leaf health and alert counts. |
| Leaf health (`smartfarm/vision/`) | Green index (ExG) and saturation from camera images, compared with the previous day. |
| Plain-language explanations (`llm/`) | A local LLM (Qwen3-4B, 4-bit) explains the decision and its reasons. It only explains; it never changes the risk level. Falls back to a simple summary without a GPU. |
| Crop profiles (`smartfarm/`, `research/`) | Extracts optimal ranges (e.g. "water temperature 20–25 °C") from Korean agricultural documents (Nongsaro) and papers (Semantic Scholar). Included: basil, lettuce, strawberry, tomato, wasabi. |
| Automation & dashboards | `orchestrator.py` runs the hourly loop (read sensors → assess → log → plan devices → answer explanation requests) and the daily tuning after 3 a.m. `streamlit_app.py` and `netzero_app.py` are interactive dashboards. |

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Risk assessment | Fuzzy logic (Mamdani, centroid), implemented from scratch |
| Optimization | Exhaustive multi-objective search: crop safety as a hard constraint, then energy, carbon, cost, resources and switching |
| Online learning | Recursive least squares (RLS) |
| Rule tuning | UCB1 multi-armed bandit |
| Simulation | Swappable facility, climate and grid profiles (JSON) |
| LLM | Qwen3-4B, Hugging Face Transformers, bitsandbytes 4-bit, PyTorch |
| Vision | OpenCV, NumPy |
| Data sources | RDA Nongsaro API, Semantic Scholar API |
| UI | Streamlit, Matplotlib |
| Hardware | Arduino, BTS7960 pump driver, Peltier cooler, fans, LEDs |
| Tests | pytest |

## Project structure

```
├── orchestrator.py          # hourly automation loop
├── app.py                   # one-shot risk assessment + LLM explanation
├── streamlit_app.py         # risk dashboard
├── netzero_app.py           # controller comparison dashboard
├── fuzzyLogic/              # fuzzy risk assessment
│   ├── rules.py             # fuzzy rules
│   ├── control/             # device plan used when an alert is raised
│   ├── improvement/         # daily rule tuning
│   └── tests/
├── netzero/                 # continuous energy/carbon-aware control, learned model, virtual farm
│   ├── facility.py          # device profiles, candidate plans, device commands
│   ├── model.py             # learned dynamics (RLS)
│   ├── controllers.py       # Threshold / Learning / Carbon-aware controllers
│   ├── simulator.py         # virtual farm and weather
│   ├── grid.py              # hourly carbon intensity and price
│   ├── experiment.py        # comparison experiments
│   ├── two_comparisons.py   # standard against adaptive: saving and protecting mode, 18 test periods
│   ├── self_supply.py       # the same solar panels and battery under each mode
│   ├── changing_conditions.py # heat wave and weaker heat pump
│   ├── replay_export.py     # playback files for the 3D view
│   └── profiles/            # facilities, climate, grid
├── hydroponic_env/          # physical environment simulator and controller I/O contract
├── unity/                   # 3D playback program (Unity 6, Windows), see unity/README.md
├── llm/                     # LLM explanations
├── smartfarm/               # crop profiles, leaf image analysis
├── research/                # paper search
├── tests/                   # automation and dashboard tests
├── data/                    # sensor input, current crop, run logs
└── docs/                    # project notes (Korean) and environment/contract reports
```

## Getting started

### Install
```bash
# Windows: create a virtual environment and install packages
setup.bat
# or PowerShell
.\setup.ps1

# manual install
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# optional: LLM explanations (NVIDIA GPU required)
setup.bat gpu
# or
pip install -r requirements-gpu.txt --extra-index-url https://download.pytorch.org/whl/cu118
```

### Run
```bash
# risk dashboard
streamlit run streamlit_app.py

# controller comparison dashboard
streamlit run netzero_app.py

# hourly automation (Ctrl+C to stop)
python orchestrator.py

# one-shot assessment with an LLM explanation
python app.py "Explain the current state and the reasons in detail"
```

### GROOT paired physical evaluation (2023)

Run from the repository root. The first run fetches NASA POWER hourly data for
Jeju and Da Nang into `netzero/results/{jeju,danang}.json`. Keep those files to
reproduce the weather offline. Delete a cached response to refresh it.

```bash
python -m netzero.batch
python -m netzero.batch --aux-w 60 10 110 --out netzero/results/groot_aux.csv
python -m netzero.batch --annual --out netzero/results/groot_year.csv
```

The default `netzero/results/groot.csv` has 96 rows. One worker runs by default.
Use `--workers 2` to run two groups concurrently. January and August each
start from reset with seed 0. The annual option runs continuously. POWER uses
T2M, RH2M, ALLSKY_SFC_SW_DWN and WS2M at 33.50 N 126.53 E and 16.05 N 108.20 E.
The UTC download includes 31 December 2022 to cover the first local hours.
Each of the 8,760 local hours supplies four decisions with the same weather.
Forecasts persist current observations. The grid factors are annual averages.
Jeju uses 0.4173 kg CO2e/kWh pending KPX data. Vietnam uses 0.6187 kg CO2/kWh
for 2024 per 11232/BNNMT-BĐKH dated 2026-09-30.

Filter `primary=True` for the 48 meeting cases. S1 uses the normal grid alone,
S2 adds PV and storage, and S3 uses the same equipment with an assumed one-hour
outage at 18:00 local every seven days starting on day one. The other rows
allow matched power comparisons within each scenario. The normal-grid runs
are shared across S1 and S2, so these rows are duplicates for statistical
purposes. A is the thermostat and ours is controller D (learning with carbon
weighting). Compare each controller pair within a site, crop, month, power
source and auxiliary setting.

Engineering assumptions for this evaluation:

- The double PE greenhouse is 4 × 3 × 2.5 m with 8 m² cultivated. Walls and roof
  cover 47 m². UA = 4 × 47 + 0.335 × 0.5 × 30 = 193.025 W/K. Device ratings
  come from heated_rack with binary settings and continuous circulation and
  aeration. Auxiliary demand is 10 W for controls plus 50 W for computing,
  varied equally for both controllers.
- In each window, size PV for 60% of A's normal-grid electricity using the
  observed irradiance and outdoor temperature. Battery nameplate capacity
  covers four mean-load hours plus one hour of rated pump demand (22 Wh).
  The margin increases capacity without withholding charge from normal use.
  Start at 10% SOC. SCR counts direct use and PV charging divided by generation.
  SSR counts locally served electricity divided by requested electricity,
  including unmet demand in the denominator. Empty ratios are undefined.
- `in_range_rate` is the original five-variable fuzzy score. Numeric compliance
  uses physical state every 15 minutes, crop targets from agreement 1.6,
  flow and turbidity stable cores, daylight when irradiance is positive,
  and the final DLI for each complete day. Lettuce has a 24 °C upper water
  limit and a separate 20–24 °C fuzzy control band around 22 °C.
  Zero canopy VPD estimates leaf wetness. The model has no wetness sensor.
- Flow ratio uses delivered pump flow divided by reference flow when the
  facility supplies both rates. The evaluation profile assumes 10 L/min for
  each at nominal duty. Replace both values with calibrated measurements.
  Actuator output and degradation scale delivery. Other facilities retain
  their original flow dynamics.
- Both runs must pass the selected policy for savings to appear.
  `safety_failures` and per-variable rates explain failures.
  Electricity includes auxiliary demand in `total_load_kwh` and `kwh_m2_day`.
  `co2e_total_kg` and `co2_kg_m2_day` include grid and heating fuel emissions.
  Fertilizer and embodied emissions are excluded. Historical simulated
  percentages elsewhere in this README predate this evaluation.

#### Which model and conditions produced a result

Every result records `episode_config.run_info`: the environment (`physical`
evaluation model or `legacy_virtual_farm` screen demo, never the operational
`orchestrator.py` path), the controller and its energy cost source, the crop
and improvement settings that were applied, the safety policy and the git
commit (`base_commit`, with a flag for uncommitted changes). `netzero.batch`
writes the same as CSV columns, plus `run_key` and `shared_scenarios`: S1 and
S2 rows on the normal grid repeat the same runs, so do not add their savings
together. See `docs/평가_조건과_인계.md` for the base commits, what changed in
the KPIs and what to re-run. Section 9 there hands over the model-integration
reviews 11–19 (approved up to commit 68cad62): each problem with its code,
tests and open limits, the result fields whose meaning changed, and the
experiments that were not run here (water-temperature re-measurement, long-run
stability, the S1–S3 performance evaluation). Results made before 68cad62 do
not include these changes; none of the 11–19 steps measured savings or safety
performance.

#### Configurable safety policy

Both `netzero.batch` and physical `netzero.experiment` accept these options.
Defaults preserve the strict policy. The experiment team selects the values.

| Option | Default | CSV column and meaning |
|---|---|---|
| `--minimum-rate` | 1.0 | `minimum_rate` is the minimum fraction for each observed variable, from 0 to 1. For example, 0.95 means 95%. |
| `--allowed-danger-h` | 0 | `allowed_danger_h` is the inclusive limit in hours per episode. |
| `--unmet-scope` | all | `unmet_scope` checks either `all` demand or `essential` circulation and aeration only. |

The model counts simultaneous hazards once in `crop_danger_h`. An unsafe DLI
covers the local day. A wetness hazard starts at the first sample reaching
the profile duration threshold. Only declared crop danger limits apply.
`crop_hazards` records observed hazards even within the time allowance.
`numeric_in_range_rate` reports joint compliance separately.
Both `unmet_load_kwh` and `essential_unmet_kwh` are reported regardless of
the policy. Selecting essential loads leaves dispatch unchanged.

### Net-zero experiments
```bash
# 3 facilities × 3 controllers, 7 days
python -m netzero.experiment --days 7

# heatwave, chiller A drops to 50% on day 3
python -m netzero.experiment --facility mid_greenhouse --climate heatwave --event degrade:chiller_a:0.5@3

# switch to strawberry and remove the vent fan on day 2
python -m netzero.experiment --facility small_rack --crop strawberry --event remove:vent_fan@2

# Vietnam annual grid factor, physical environment, 3 seeds
python -m netzero.experiment --environment physical --facility small_rack --controllers A C D --grid vn_annual_2024 --days 1 --replicates 3
```

`--environment` is `legacy` (default, the hourly virtual farm), `physical` (`hydroponic_env`) or `compare` (both). The two simulators use different equations, so do not compute savings across them.

Physical-simulator options: `--hp-curve premium|typical|budget` (heat pump COP curve), `--aeration-scale` (air-stone transfer efficiency relative to 1 %), `--sensor-bias on|off`, `--sensor-stress none|mild|severe` (sensor drift and dropout) and `--water-temp-limit` (reports hours above the limit). The physical simulator is slower: about 30 seconds per controller per simulated day for `heated_rack`.

Results are saved to `netzero/results/`. To test a new facility, add a device list to `netzero/profiles/facilities/`. Its `simulator_truth` block holds the hidden true parameters that only the virtual farm reads. To use other grid data, add a file to `netzero/profiles/grid/` with 24 hourly `emission_factor_kg_per_kwh` values (and `price_krw_per_kwh` if known) and pass its name with `--grid`.

### Change the crop
```bash
# switch to an included crop
python -m smartfarm.activate_crop basil

# list crops and show the current one
python -m smartfarm.generate_crop_profile --list
python -m smartfarm.generate_crop_profile --status

# build a new crop profile (Nongsaro API key required; crop names are in Korean, e.g. 바질 = basil)
python -m smartfarm.generate_crop_profile --crop 바질 --activate
```

| Environment variable | Purpose |
|---|---|
| `NONGSARO_API_KEY` | Nongsaro API key (from data.go.kr) |
| `SEMANTIC_SCHOLAR_API_KEY` | Paper search API key (optional) |

### Test
```bash
python -m pytest -q fuzzyLogic/tests smartfarm/tests tests netzero/tests hydroponic_env/tests
```

## Data files

| File | Content |
|---|---|
| `data/inputs.json` | Current sensor values (water temperature, pH, EC, flow, turbidity, air temperature, humidity) |
| `data/crop_config.json` | Current crop and its optimal ranges |

Running the system creates risk results (`outputs.json`), device plans (`device_control_outputs.json`), tuning state (`improvement_state.json`) and logs (`history_*.jsonl`, `alerts.jsonl`) in `data/`. These change on every run and are not tracked in git.

## Project notes

| File | Content |
|---|---|
| [`docs/전체_방향.md`](docs/전체_방향.md) | Overall direction: goals, background, current system and the long-term roadmap |
| [`docs/해커톤_계획.md`](docs/해커톤_계획.md) | Hackathon plan: target metrics, problem setting and scope |
| [`docs/해커톤_작업내역.md`](docs/해커톤_작업내역.md) | Hackathon work log: what was implemented, experiment results and bug fixes |
| [`docs/hydroponic_environment_report.md`](docs/hydroponic_environment_report.md) | Physical environment: how a step works and what was measured (English) |
| [`docs/controller_io_contract_plan.md`](docs/controller_io_contract_plan.md), [`report`](docs/controller_io_contract_report.md) | Controller I/O contract v1.0: plan and results (English) |
| [`docs/hydroponic_greenhouse_environment_global_en.ipynb`](docs/hydroponic_greenhouse_environment_global_en.ipynb) | Physical model design notebook (English) |

## Glossary

| Term | Meaning |
|---|---|
| Fuzzy logic | Reasoning with degrees ("water is *somewhat* hot") instead of hard yes/no thresholds |
| Mamdani inference, centroid defuzzification | A standard way to combine fuzzy rules and turn the result back into one number (here, a 0–100 risk score) |
| EC | Electrical conductivity of the nutrient solution, a measure of nutrient concentration |
| Safe range | The crop's optimal range for each water variable, taken from the crop profile |
| RLS (recursive least squares) | An online learning method that updates a linear model a little after every new observation |
| UCB1 bandit | A simple method for trying options and favoring the ones that worked, while still exploring others |
| Carbon intensity | CO₂ emitted per kWh of grid electricity (kg/kWh); in reality it changes hour by hour, but published national factors are annual averages |
| Time-of-use price | An electricity price that depends on the hour of the day |
| Pre-cooling | Cooling the water reservoir in advance, during cleaner or cheaper hours, so less cooling is needed later |

> Note: the code comments, dashboards and some output labels are in Korean.
