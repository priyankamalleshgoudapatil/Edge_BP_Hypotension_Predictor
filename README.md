# Edge Blood Pressure Monitor & Hypotension Predictor

A lightweight, single-file IoT & Edge AI prototype built purely with the Python 3 standard library. It simulates a continuous blood pressure monitor, runs local edge analytics to forecast hypotension up to 5 minutes ahead, logs all metrics to CSV, and serves a live auto-refreshing dashboard.

> **DISCLAIMER:** This software is an early-warning screening aid and engineering prototype only. It is **not** a medical device and does **not** provide a medical diagnosis.

## Quick Start

```bash
python edge_bp_monitor.py
```

- **Live Dashboard:** `http://localhost:8080/`
- **JSON API:** `http://localhost:8080/data`
- **CSV Log:** `bp_edge_log.csv`

## Features

- **Sensor Layer (`read_sensor()`):** Simulates 1 Hz SBP, DBP, and heart rate starting near `120/80` and gradually declining to `~85/50` (easily swapped for Serial/BLE/MQTT hardware).
- **Edge Analytics (`EdgeBPAnalyzer`):**
  - Rejects out-of-range readings and sudden spikes.
  - Applies a 30-sample moving-average filter.
  - Computes Mean Arterial Pressure `MAP = (SBP + 2 * DBP) / 3`.
  - Uses linear regression over recent MAP values to forecast MAP 5 minutes ahead and estimate time-to-hypotension.
  - Classifies risk: `NORMAL`, `WATCH`, `WARNING`, `HYPOTENSION`, `CRITICAL`.
- **Edge HTTP Server:** Built-in `ThreadingHTTPServer` with zero external dependencies.
