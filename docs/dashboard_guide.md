# TEG-COR dashboard guide

## 1. What the dashboard does

The dashboard plays back a recorded run of the simulated IEEE 33-bus feeder through the trained TEG-COR system, as if it were watching the grid live. It sees only what a control centre would receive: sensor readings that arrive over the network (possibly delayed, lost or falsified), plus network and command records. It never sees the simulator's true state, unless you switch that on for checking.

The dashboard does not operate the grid, and it does not create scenarios itself. You create faults and attacks with the simulator (Section 3), then open them in the dashboard.

## 2. Starting and stopping

Start it from the TEG-COR folder:

```powershell
.venv\Scripts\python.exe main.py dashboard
```

It opens at http://localhost:8501 and can only be reached from this computer. To stop it, press Ctrl+C in the terminal where it runs.

- **Sidebar hidden?** If the window is narrow, the sidebar folds away. Click » at the top left to open it.
- **Light or dark mode:** ⋮ menu at the top right → Settings.
- **First load of a run** takes a few seconds while the detectors and the model run ("Running the detectors and the model on this run..."). After that the run is kept in memory, so switching back to it is instant.

## 3. Creating your own faults and attacks

1. **Copy** `config/my_fault.yaml`, for example to `config/fault_branch20.yaml`.
2. **Edit** the copy:
   - `experiment.name` is the folder name of the run. Give each scenario its own name.
   - `experiment.seed` sets the random sensor noise. Same seed, same run.
   - `actions:` lists what happens in the run.
3. **Simulate** it:
   ```powershell
   .venv\Scripts\python.exe main.py simulate --config config/fault_branch20.yaml --out data/simulated/custom
   ```
4. **Open** it in the dashboard: set **Dataset** to **My own runs**, keep **Model to use** at `challenge_full`, then pick your run as `name/seed_N` under **Run**. If you re-simulate under the same name, the dashboard notices and analyses it again.

### Fault settings (`BRANCH_FAULT`)

| Setting | Meaning |
|---|---|
| `branch` | Faulted line, BRANCH-1 to BRANCH-32. For k up to 17, BRANCH-k joins BUS-k and BUS-(k+1). Everything downstream loses supply when the relay trips. |
| `time` | When the fault starts (s). Keep it between about 30 and 120 s, so the 15 s before and 30 s after fit in the run. |
| `protection_delay_s` | How long until the relay trips the line. |
| `fault_p_mw`, `fault_q_mvar` | Severity: how much power the fault draws. Larger means a deeper voltage sag. |
| `report_pickup`, `report_trip` | `false` means that relay message never reaches the control centre. This makes the fault harder to recognize. |
| `restore` | Optional: close a tie line some seconds after the trip to bring supply back, e.g. `{tie: "BRANCH-33", delay_s: 15.0}`. |

### Other action types

`config/my_fault.yaml` has a ready-made example of each of these. Remove the `#` in front of an example to use it. Combine several actions in one run to make coordinated incidents, for example a fault plus a DoS on the nearby devices.

| Type | What it simulates | Expected verdict |
|---|---|---|
| `LOAD_CHANGE` | Demand goes up or down | No incident |
| `SWITCHING` | Operator opens or closes lines with authorized commands | No incident |
| `COMM_DEGRADATION` | Harmless network congestion | No incident (the most common false alarm) |
| `FDI` | Falsified voltage readings at one bus | Cyberattack: FDI |
| `DOS` | Packets from chosen devices dropped and delayed | Cyberattack: DoS |
| `REPLAY` | Devices resend old recorded readings | Cyberattack: replay |
| `CONTROL_INJECTION` | Unauthorized command opens or closes a line | Cyberattack, or cyber-physical if the line cut supply |

## 4. The sidebar (left)

| Control | What it does |
|---|---|
| **Dataset** | Which collection of runs to open. `challenge_full` is the harder dataset the results in the design document come from. `pilot_full` is the easier first dataset. **My own runs** shows runs you simulated (Section 3). |
| **Model to use** | Only for My own runs: which trained model analyses them. Use `challenge_full`. |
| **Only runs the model never trained on** | On (default): only the 179 test runs, a fair check. Off: all 1,200 runs, including ones the model learned from, so results on those look better than they really are. |
| **Show the true answer (evaluation only)** | Shows what really happened in the simulation, so you can compare it with the system's verdict. The system itself never uses this. Also adds the **Scenario** filter. |
| **Scenario** | Appears with the true answer. Filters runs by what was simulated, for example `BRANCH_FAULT`, `FDI`, `DOS`, `REPLAY`, `CONTROL_INJECTION`, `CI_FDI` (control injection + FDI), `FAULT_DOS`, `LOAD_STEP`, `RECONFIGURATION`, `COMM_DEGRADATION` or `NONE` (normal operation). |
| **Run** | The run to analyse. On opening, it starts on the test run with the strongest alert. |

## 5. Replay controls (top)

- **Replay** plays the run from 0 s, advancing 3 s of run time about every 0.7 s. The button becomes **Pause** while playing.
- **Time in run (s)** slider shows the run at any moment. Everything on the page shows only what had arrived by that moment: alerts, readings, verdict. At the end of the run (right end, the default) you see the final picture.

What you see as time passes:
1. **Before the first alert:** "No alerts so far".
2. **From the first alert:** "Collecting evidence". The system gathers alerts for 30 s and says when it will decide.
3. **When the window closes** (30 s after the first alert): the verdict, location, explanation and report appear.

## 6. The true-answer box (only with the switch on)

A blue box: *True answer (evaluation only): class, scenario, affected buses, start time.* Below the numbers is one extra line: how many seconds after the true start the first alert came. Use this to check the verdict. A real operator would not have it.

## 7. Alert windows (when a run has several)

A run can produce more than one alert window, for example a harmless load change at 40 s and an attack at 70 s. Each window appears as a button labelled with its time and verdict, e.g. "40 s: No incident", "70 s: Cyberattack". Click one to see its details. The page opens on the window most likely to be a real incident.

## 8. Verdict and headline numbers

**Heading**: the verdict.

| Heading | Meaning |
|---|---|
| No incident | Alerts were caused by normal operation (load changes, switching, congestion) |
| Physical fault | A real electrical fault, such as a short circuit tripped by protection |
| Cyberattack: FDI / DOS / REPLAY / CONTROL INJECTION | A cyberattack, with its most likely type |
| Cyber-physical incident | A cyberattack combined with a physical consequence or fault, e.g. a line opened by an unauthorized command, or a fault while communications are flooded |

**Narrative** (the sentence under the heading): when the first alert came, the verdict and its confidence, the evidence counted by type and number of locations, and the most likely location. If confidence is low it says to treat the incident as suspected.

**The five numbers:**

| Number | Meaning |
|---|---|
| **Status** | **Confirmed**: confident enough to act on. **Uncertain**: the top class is below 55% or the classes are too close; an operator should review. **Clear**: no incident. **Pending**: still collecting evidence. A narrow window may cut the word short ("Confir..."). |
| **Confidence in verdict** | Calibrated probability that the heading's class is correct. ">99%" means very confident; the system never shows 100%. |
| **Incident probability** | Probability that something real happened at all (fault or attack) rather than normal operation. It can be high while the confidence is lower, when the system is sure something happened but less sure what. |
| **Most likely location** | Top-ranked bus. "None" when there is no incident. |
| **Alerts collected** | Number of detector alerts in this window that had arrived by the current time. |

## 9. Feeder map

A one-line diagram of the 33-bus feeder: the main line BUS-1 to BUS-18 in the middle row, branches BUS-19 to BUS-22 above, BUS-23 to BUS-33 below. BUS-1 is the substation.

| Element | Meaning |
|---|---|
| **Solid line** | A line reported closed (carrying power). |
| **Dotted line** | A line reported open. The five tie lines (e.g. BUS-8 to BUS-21) are normally open. They close when supply is rerouted. |
| **Circle** | A bus with supply. |
| **✕** | A bus without supply: its reported voltage is below 0.5 p.u. Downstream of a tripped fault you see a row of these. |
| **Colour (blue scale)** | Once there is an incident, how likely each bus is the affected one. Pale or white is likely, dark is unlikely. The bar on the right is the key. |
| **Bold bus name** | Buses the system names as affected. |

Hover over a bus to see its device (IED) and RTU, its last reported voltage, and its location confidence. Hover over the middle of a line to see its name, ends, and reported state. The map shows the state as reported at the current time, so during a DoS or replay it may be stale or wrong. That is what the control centre would see too.

## 10. The six tabs

### 10.1 Location

- **Bus table**: suspected buses with **Confidence** (how likely each is affected), **Device** (the IED, the intelligent electronic device that measures the bus) and **RTU** (the remote terminal unit that collects that IED's data and sends it on).
- **Line table**: suspected lines (**Line**, **Between** which buses, **Confidence**), when there was breaker or relay activity at those buses. Otherwise "No switching evidence on any line at these buses". This is normal for FDI, which falsifies readings without touching a breaker.

### 10.2 Event graph

How the system linked alerts to each other and to grid equipment.

- **Columns**: Cyber alerts, Control alerts, Physical alerts, Location (buses and lines), Devices (IEDs, RTUs).
- **Symbols**: blue circle = cyber alert (network); orange diamond = control alert (commands and relays); green square = physical alert (electrical readings); small grey dot = bus, line or device.
- **Link styles**: solid = *CORRELATES_WITH* (close in time and place); dashed = *PRECEDES* (a command or relay action before a physical change); dotted = *CONFLICTS_WITH* (the readings contradict each other, or a state changed with no command explaining it). Thin grey lines link alerts to their bus, line or device.
- **Thickness**: thicker means stronger. Strength falls with the time gap, the distance in buses, and lower detector confidence.
- **Strongest links shown**: slider for how many links to draw. Fewer is easier to read.
- **Show buses, lines and devices**: hides or shows the equipment columns.
- **Caption**: the strongest group's number of alerts and links, and its **correlation score** (0 to 1; how strongly the alerts are tied together).
- **Table**: every link, with *from* and *to* (alert type and place), *relation*, *weight* (strength, 0 to 1), *time gap* (s, after allowing for clock uncertainty), *distance* (bus hops; 0 = same bus) and the event ids.

Hover over an alert to see its type, place, device, layer, when it happened and when it arrived, its anomaly score, and the observed value against the expected value.

### 10.3 Timeline

- **Chart**: each alert as a dot at the time it happened, one row per alert type, with the same symbols and colours as the event graph. The shaded band is the incident window (15 s before to 30 s after the first alert). Vertical lines mark **First alert** and **Verdict**.
- **Table**: one row per alert, in time order:

| Column | Meaning |
|---|---|
| event_time | When it happened at the device (s) |
| arrival_time | When the control centre received it; later than event_time by network delay |
| clock_uncertainty | How far the device clock might be off (s) |
| layer | cyber, control or physical |
| event_type | Alert type (see the list below) |
| meaning | That type in plain words |
| asset_id | Device that reported it (IED-n, RTU-n, controller or a rogue host) |
| bus_id, branch_id | Where in the grid |
| observed_value, expected_value | What was reported against what the grid model expects |
| anomaly_score | How unusual it is; for readings, the size of the discrepancy in standard deviations |
| confidence | Detector confidence, 0 to 1 |
| detector | Which detector raised it |

**Alert types:**

| event_type | Meaning |
|---|---|
| voltage_residual_high, power_residual_high | Voltage or power readings that contradict the rest of the grid (typical of FDI) |
| voltage_step | Sudden voltage change |
| bus_deenergized, bus_reenergized | Loss of supply; supply restored |
| packet_drop_spike, latency_spike | Lost or delayed packets (DoS or congestion) |
| replay_suspected | Repeated frames (replay) |
| sequence_timestamp_anomaly | Frames out of order or with stale timestamps |
| unauth_command | A command from an unauthorized source |
| command_issued | A normal authorized command |
| command_without_response | A command the breaker never carried out |
| state_change_without_command | A breaker changed state with no command to explain it |
| protection_pickup, protection_trip | Relay detected a fault; relay tripped the line |

### 10.4 Electrical impact

Shown after the verdict. It is computed from the readings the control centre received, so falsified readings are included as reported.

- **Largest voltage change**: the bus, the change, before and after values (p.u.), and when.
- **Buses reported without supply**: count and names.
- **Buses outside 0.95 to 1.05 p.u.**: before the alert and during the incident (buses without supply not counted). The IEEE 33-bus feeder already has some low-voltage buses in normal operation, so "before" is often not zero.
- **Active and reactive load**: total before and during, and the change, in MW and MVAr.
- **Estimated line losses**: power lost in the lines, before and during (MW).
- **Largest power mismatch**: the reading furthest from what the grid model expects.
- **Line thermal loading**: always "not available". The 33-bus model has no real line ratings.
- **Chart**: pick a **Bus** (suspected buses come first) and a **Reading** (voltage in p.u., active power in MW, reactive power in MVAr). Gaps in the line are readings that never arrived. Thin horizontal lines are voltage limits, shown only when the reading comes near them.

*p.u. (per unit)* is a reading divided by its normal value: 1.0 p.u. is nominal voltage (12.66 kV), 0.95 is 5% low.

### 10.5 Explanation

Why the system decided as it did. Shown after the verdict.

- **Left chart, "What drove the machine-learning score"**: the strongest features behind the machine-learning model's vote for this class. Red bars push towards the class, blue bars push against it; longer bars mean more influence (SHAP values). Feature names start with their source: `cyber_` (network), `ctrl_` (commands), `phys_` (electrical), `graph_` (event graph), `S_R_` (rule scores).
- **Right chart, "How the three parts combine"**: how much each part raised (red) or lowered (blue) the probability that this is an incident: **Machine learning**, **Rules** (fixed engineering checks) and **Event graph**. The caption gives each part's raw score from 0 to 1.
- **Strongest evidence links**: the top graph links as text, e.g. *physical alert at BUS-9 --CORRELATES_WITH--> relay trip at BRANCH-8*.

### 10.6 Export

Shown after the verdict.

- **Incident record (JSON)**: the full machine-readable record.
- **Alerts (CSV)**: the alert table, for Excel.
- **Report (PDF)**: a printable report with verdict, location, impact, explanation and alerts.
- Below the buttons is the record itself:

| Section | Contents |
|---|---|
| incident_id | Run name and first-alert time |
| window | start_time, end_time, alert_time (s) |
| detection | Class, attack type, confidence, status, incident probability, and the probability of each of the four classes |
| fusion_breakdown | Raw scores and log-odds contributions of machine learning, rules and graph |
| evidence_path, top_shap_features | As in the Explanation tab |
| source_event_ids | The alerts used |
| localization | Ranked buses and lines, devices, and a score for every bus |
| electrical_impact | As in the Electrical impact tab |
| narrative | The sentence under the heading |

## 11. Things to keep in mind

- Everything is simulated. The scores describe this simulated feeder, not a real grid.
- On test runs the system is right about 92% of the time. Its weakest cases are mild DoS attacks, which look like ordinary congestion. Congestion is also where almost all false alarms come from.
- Treat **Uncertain** as "needs a person to look", not as a verdict.
- The clock tolerance must match the site. With device clocks off by 50 ms or more and the default setting, nearly every harmless window becomes a false alarm.
