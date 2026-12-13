# Net-Zero Smart Farm: Adaptive, Carbon-Aware Control for Hydroponics

Smart farms protect crops from an unstable climate, but they pay for it with electricity: chillers, pumps, fans and nutrient dosing run around the clock, and most of that power still comes from fossil fuels. This project keeps hydroponic crops in their safe range **while using as little energy and carbon as possible**. It learns how each farm actually behaves and schedules its devices for the hours when the grid is cleaner and cheaper.

> This repository started as a smart-farm **risk management** system (fuzzy-logic risk scoring, alerts, plain-language LLM explanations). The net-zero control in `netzero/` was built on top of it, which is why the repository name and the title differ.

**Results at a glance** (7-day simulation, basil, southern summer weather, compared with conventional threshold control):

- **18–42% less electricity**, with a matching **18–43% cut in CO₂ emissions** and **16–43% lower power bills**
- Crop safe-range time kept at the same level in standard facilities (100%)
- Works unchanged across a small Arduino rack, a two-chiller greenhouse and a poorly insulated greenhouse: only a device list file changes

## The problem

### 1. Net-zero needs agriculture to change too
Farming both emits greenhouse gases and suffers from climate change. Heatwaves, irregular rain and new pests make open-field yields less stable every year, so more food will be grown in controlled environments.

### 2. Smart farms protect crops, but they run on electricity
A hydroponic smart farm keeps water temperature, nutrients and oxygen in the crop's safe range whatever the weather is, and it saves land and water. The price is energy: chillers, pumps, fans and nutrient dosing run around the clock, and most of that power still comes from fossil fuels. Electricity becomes the main climate cost and a large operating cost, and it is highest in hot summers, exactly when cooling is needed most.

### 3. Conventional control wastes that energy
The common rule is "turn the chiller on when the water is above X °C, for a fixed time". It is simple, but:
- devices often run longer than needed,
- it cannot tell an efficient chiller from an old, weak one,
- it ignores *when* the power is used, although the same kWh emits more CO₂ in the fossil-heavy evening peak than at sunny midday.

### 4. Every farm is different
Insulation, device age and layout change how much each device actually helps. A hand-tuned controller has to be redesigned for every site, which makes better control expensive to roll out.

### 5. What has to be solved
A controller that
1. **keeps the crop safe first**,
2. **learns each facility by itself** instead of being hand-tuned,
3. among the safe options, **uses the least energy and carbon**, and moves load to cleaner, cheaper hours.

That is what this project builds.

## How it works

```
Sensors ─▶ Fuzzy risk assessment ─▶ Alerts & logs
               │
               ├─▶ Energy/carbon-optimal device plan (predict → compare → choose) ─▶ Device commands
               │        ▲
               │        └── learned farm model (updated after every action)
               │        └── hourly grid carbon intensity & tariff
               ├─▶ (on request) LLM explains the decision in plain language
               └─▶ (daily) small, bounded tuning of the risk rules ◀─ leaf health from camera
```

1. **Crop safety first.** A fuzzy-logic engine reads water temperature, pH, EC (nutrient concentration), flow and turbidity together and scores the risk from 0 to 100. Only device plans that keep the crop in its safe range are allowed.
2. **Least energy among safe plans.** For every hour the controller builds candidate device schedules, predicts the water state up to three hours ahead, and picks the plan with the lowest electricity, carbon, nutrient and water use and the fewest on/off cycles.
3. **Learns each farm.** After every action the system compares predicted and actual results and updates its model (recursive least squares). It discovers facts like "this old chiller is weaker than its spec" and shifts load to the efficient device.
4. **Shifts load to clean, cheap hours.** With hourly carbon intensity and time-of-use prices, it pre-cools the reservoir before a hot, high-carbon evening so that less power is needed when the grid is dirtiest.
5. **Plug-and-play facilities.** Devices are described by their *role* ("lowers water temperature", "raises flow"), power rating and rough effect. Adding or removing a device means editing one JSON file, not the code.

### Two control paths

The repository contains two device controllers. Both use the same fuzzy risk engine to judge whether the crop is safe.

| Path | Code | Runs | Used by |
|---|---|---|---|
| Alert-time device plan | `fuzzyLogic/control/` | only when the risk level is **Warning or higher**; otherwise the system only monitors | `orchestrator.py`, the hourly loop that drives the real Arduino rack |
| Continuous energy/carbon-aware control | `netzero/` | **every hour**, whether or not there is an alert | the virtual farm (`netzero/experiment.py`) and `netzero_app.py` |

All results below come from the continuous path (`netzero/`). It is evaluated in simulation and is not yet connected to `orchestrator.py`.

## Results

Virtual farm, basil, southern-summer weather, 7 days. Savings are relative to the conventional threshold controller.

- **Threshold (baseline):** turns devices on when a sensor crosses a fixed limit, for a fixed time. Common practice today.
- **Learning:** optimizes every hour with the learned farm model → uses less electricity.
- **Carbon-aware:** Learning + hourly carbon intensity, tariff and reservoir pre-cooling → uses the same electricity at cleaner, cheaper hours.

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

- **Safe-range time** = share of hours in which water temperature, EC, flow and turbidity were all within the crop's optimal range.
- **The largest savings come from learning the facility.** In the two-chiller greenhouse the controller found that the old chiller was inefficient and ran the new one instead, saving about 40% of electricity.
- **Carbon-aware scheduling adds about 2 percentage points** of CO₂ and cost reduction in the mid-size greenhouse. The grid profile used here is a simplified Korean estimate with small hour-to-hour differences; with real hourly data or on-site solar the gain is expected to grow.
- **Fast adaptation.** Water-temperature prediction error falls from about 0.15 °C on day 1 to about 0.08 °C afterwards.
- **Recovers from over-concentrated nutrients.** Starting at EC 2.3, the fresh-water valve brings EC back into range within 12 hours.
- **Next steps.** In the poorly insulated greenhouse the safe-range time is 2–3 points below the baseline, and a sudden chiller failure during a heatwave lowers it to 81.5%. Faster fault detection is the next improvement.

## Features

| Module | What it does |
|---|---|
| Risk assessment (`fuzzyLogic/`) | 28 fuzzy rules (Mamdani inference, centroid defuzzification) over water temperature, pH, EC, flow and turbidity. Risk levels: Stable / Watch / Caution / Warning / Danger / Emergency. Detects spikes, worsening trends and slow recovery; flags suspicious sensor values; escalates to Emergency after three consecutive Danger results. Every result records which rules fired. |
| Device planning (`netzero/`, `fuzzyLogic/control/`) | Compares combinations of chiller, circulation pump, air pump, vent fan, nutrient pump and fresh-water valve with a 3-hour lookahead. Converts the chosen plan into Arduino pin commands, with a safe chiller sequence (pump and fan on first, off last). |
| Facility profiles (`netzero/profiles/facilities/`) | Device lists by role, power and effect. Included: small Arduino rack, mid-size greenhouse with two chillers, poorly insulated greenhouse. |
| Learned dynamics (`netzero/model.py`) | RLS model of heat loss, per-device cooling effect and nutrient change. Re-adapts when a device degrades or is removed. |
| Grid profiles (`netzero/profiles/grid/`) | Hourly CO₂ intensity (kg/kWh) and optional time-of-use price. `kr_annual_2023` (0.4173) and `vn_annual_2024` (0.681) are published annual averages with no price; `kr_stylized` (default) is an assumed hourly scenario. With an annual constant, shifting load between hours does not change CO₂. |
| Virtual farm & experiments (`netzero/simulator.py`, `netzero/experiment.py`) | Simulated farm whose true parameters are hidden from the controller. Scenarios: heatwave, device degradation, device removal, crop change. Results report CO₂ by scope (electricity, heating fuel, fertilizer, embodied) and KPIs; items not modeled yet are `null` and listed under `excluded`. |
| Physical environment (`hydroponic_env/`) | A second, more detailed simulator: 15-minute decisions with 1/2/5-minute physics substeps, separate air/water/canopy temperatures, water and nutrient mass balance, humidity/VPD, dissolved oxygen, crop growth proxy, PV, battery and grid. Its parameters are assumptions. Controllers talk to both simulators through a versioned I/O contract (`hydroponic_env/contract.py`). |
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
│   └── profiles/            # facilities, climate, grid
├── hydroponic_env/          # physical environment simulator and controller I/O contract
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
