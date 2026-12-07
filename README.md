# Edge Blood Pressure Monitor & Hypotension Predictor

A complete, zero-dependency **IoT & Edge AI** prototype in pure Python 3 (standard library only) that monitors blood pressure at 1 Hz, runs local signal filtering and linear-regression forecasting on the edge server, classifies hemodynamic risk, logs all telemetry to CSV, and serves an interactive live dashboard.

> **DISCLAIMER:** This software is an early-warning screening aid and engineering prototype ONLY. It is **not** a medical device and does **not** provide a medical diagnosis.

---

## System Architecture

```text
  [ BP Sensor / Simulation: read_sensor() ]  (1 Hz: SBP, DBP, HR)
                       │
                       ▼
  [ Edge Validation & Spike Rejection ]      (Bounds + sudden jump filter)
                       │
                       ▼
  [ 30-Sample Moving-Average Filter ]        (Noise smoothing)
                       │
                       ▼
  [ MAP & Linear Regression Predictor ]      (MAP = (SBP + 2*DBP)/3, +5 min forecast)
                       │
          ┌────────────┴────────────┐
          ▼                         ▼
  [ CSV Logger ]        [ Local Edge HTTP Server ]
  bp_edge_log.csv        ├─ /        Live Dashboard + SVG Chart + Controls
                         ├─ /data    JSON Telemetry API
                         └─ /log.csv Downloadable CSV Log
```

---

## Quick Start & Self-Test

```bash
# 1. Run automated verification suite (checks all 5 risk states, spike rejection, CSV & HTTP)
python edge_bp_monitor.py --test

# 2. Start the live Edge Server
python edge_bp_monitor.py
```

Open in your browser:
- **Live Dashboard:** `http://localhost:8080/`
- **JSON API:** `http://localhost:8080/data`
- **CSV Export:** `http://localhost:8080/log.csv`

---

## 2-Minute Evaluator Demo Script

1. **Start in `Auto Demo Cycle`:** Point out the baseline `NORMAL` state (`~120/80 mmHg`, `MAP ~93 mmHg`) and show raw vs. 30-sample filtered dots on the SVG chart.
2. **Demonstrate Edge Artifact Rejection:** Click **`Inject Spike Artifact`**. The edge validator immediately blocks the `295/145` spike, increments `Rejected`, and logs it in the **Edge Alert & Rejection Log** without triggering a false alarm.
3. **Demonstrate Early-Warning Prediction:** Watch the automatic decline (or click **`Trigger Decline`**):
   - **`WATCH` (Yellow):** MAP slope becomes negative (`<= -0.5 mmHg/min`).
   - **`WARNING` (Orange):** Linear regression forecasts `Predicted MAP (+5 min) < 65 mmHg` and displays a live **`Est. Time to Hypotension`** countdown *before* actual hypotension occurs.
   - **`HYPOTENSION` (Red):** `SBP < 90` or `MAP < 65 mmHg`.
   - **`CRITICAL` (Dark Crimson):** `SBP < 70` or `MAP < 55 mmHg`.
4. **Show Data Persistence & API:** Open `/data` for live JSON and click **`Download CSV Log`** (or open `bp_edge_log.csv`) to verify every reading, prediction, and risk state is saved locally.

---

## Why `MAP < 65` and `SBP < 90`?

- **`MAP < 65 mmHg`:** Mean Arterial Pressure (`(SBP + 2*DBP)/3`) represents the average perfusion pressure driving blood to vital organs (brain, kidneys, heart). Below `65 mmHg`, organ autoregulation drops sharply, risking hypoperfusion.
- **`SBP < 90 mmHg`:** Standard bedside screening cutoff for acute arterial hypotension, catching dangerous drops in systolic peak pressure even when diastolic pressure briefly keeps MAP near `65 mmHg`.

---

## Replacing Simulation with Real Hardware

Replace only `read_sensor()` in `edge_bp_monitor.py` and return `(sbp, dbp, hr)`:

```python
def read_sensor():
    line = ser.readline().decode("utf-8").strip()  # e.g., "118.4,76.2,74"
    sbp, dbp, hr = map(float, line.split(","))
    return sbp, dbp, hr
```
