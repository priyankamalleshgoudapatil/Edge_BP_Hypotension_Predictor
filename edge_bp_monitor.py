#!/usr/bin/env python3
"""
Edge Blood Pressure Monitor & Hypotension Predictor
===================================================
Single-file IoT & Edge AI prototype using Python 3 standard library only.

DISCLAIMER:
This software is an early-warning screening aid and engineering prototype ONLY.
It is NOT a medical device and does NOT provide a medical diagnosis or clinical
decision. Always rely on validated medical equipment and qualified clinicians.
"""

import argparse
from collections import deque
import csv
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
import random
import threading
import time
from urllib.parse import parse_qs, urlparse

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HOST = "0.0.0.0"
PORT = 8080
SAMPLE_INTERVAL_SEC = 1.0       # 1 Hz for fast live demo
FILTER_WINDOW = 30              # 30-sample moving-average window
FORECAST_MINUTES = 5.0          # Predict MAP 5 minutes ahead
CSV_LOG_FILE = "bp_edge_log.csv"

# Physiological validity bounds & spike-rejection thresholds
SBP_MIN, SBP_MAX = 40.0, 260.0
DBP_MIN, DBP_MAX = 20.0, 160.0
HR_MIN, HR_MAX = 30.0, 220.0
MAX_SBP_JUMP = 35.0             # Max allowed single-step jump (mmHg)
MAX_DBP_JUMP = 25.0             # Max allowed single-step jump (mmHg)
MAX_HR_JUMP = 35.0              # Max allowed single-step jump (bpm)

# Clinical early-warning thresholds
WATCH_SLOPE_THRESHOLD = -0.5    # mmHg/min (falling MAP)
HYPOTENSION_MAP = 65.0          # mmHg
HYPOTENSION_SBP = 90.0          # mmHg
CRITICAL_MAP = 55.0             # mmHg
CRITICAL_SBP = 70.0             # mmHg

DISCLAIMER = (
    "Early-warning screening aid only — NOT a medical diagnosis. "
    "Prototype for educational/engineering demonstration."
)

# Demo controller state (used only by simulated read_sensor)
_SIM_LOCK = threading.Lock()
_SIM_STATE = {
    "mode": "auto",             # auto | normal | decline | critical
    "cycle_start": time.monotonic(),
    "inject_spike": False,
}


def set_demo_mode(mode):
    """Switch simulation scenario or inject a one-shot spike for live demos."""
    with _SIM_LOCK:
        if mode == "spike":
            _SIM_STATE["inject_spike"] = True
            return _SIM_STATE["mode"]
        if mode in ("auto", "normal", "decline", "critical"):
            _SIM_STATE["mode"] = mode
            _SIM_STATE["cycle_start"] = time.monotonic()
        return _SIM_STATE["mode"]


# ---------------------------------------------------------------------------
# 1. Sensor Layer (Swap this single function for real hardware)
# ---------------------------------------------------------------------------
def read_sensor():
    """
    Simulate a blood pressure monitor returning (systolic, diastolic, heart_rate)
    at 1 reading/sec.

    Auto demo cycle (~120 s loop so an evaluator sees every risk level):
      -   0s -  12s : Normal baseline (~120/80, HR ~72)        -> NORMAL
      -  12s -  72s : Gradual decline 120/80 -> 85/50 (HR ~104) -> WATCH -> WARNING -> HYPOTENSION
      -  72s -  92s : Deep drop to ~68/44 (HR ~120)             -> CRITICAL
      -  92s - 100s : Hold critical plateau (~68/44)
      - 100s - 120s : Smooth recovery back to ~120/80 (no step-jump artifacts)

    To integrate a real sensor (Serial / BLE / MQTT), replace the body of this
    function and return (float_sbp, float_dbp, float_hr).
    """
    with _SIM_LOCK:
        if _SIM_STATE["inject_spike"]:
            _SIM_STATE["inject_spike"] = False
            return 295.0, 145.0, 160.0  # Out-of-range / spike test artifact

        mode = _SIM_STATE["mode"]
        elapsed = time.monotonic() - _SIM_STATE["cycle_start"]

    if mode == "normal":
        progress = 0.0
    elif mode == "critical":
        progress = 1.48  # ~68/44
    elif mode == "decline":
        # Immediate decline from 120/80 -> 85/50 over 60 s, then to 68/44
        t = min(1.48, (elapsed / 60.0))
        progress = t
    else:
        # Auto demo loop (120 s with smooth recovery)
        cyc = elapsed % 120.0
        if cyc < 12.0:
            progress = 0.0
        elif cyc < 72.0:
            t = (cyc - 12.0) / 60.0
            progress = 0.5 * (1.0 - math.cos(math.pi * t))
        elif cyc < 92.0:
            t = (cyc - 72.0) / 20.0
            progress = 1.0 + 0.48 * (0.5 * (1.0 - math.cos(math.pi * t)))
        elif cyc < 100.0:
            progress = 1.48
        else:
            t = (cyc - 100.0) / 20.0
            progress = 1.48 * (1.0 - 0.5 * (1.0 - math.cos(math.pi * t)))

    sbp = 120.0 - 35.0 * progress + random.gauss(0.0, 0.7)
    dbp = 80.0 - 30.0 * progress + random.gauss(0.0, 0.5)
    hr = 72.0 + 32.0 * progress + random.gauss(0.0, 0.9)

    return round(sbp, 1), round(dbp, 1), round(hr, 1)


# ---------------------------------------------------------------------------
# 2. Edge Analytics Engine (Runs locally, zero cloud dependency)
# ---------------------------------------------------------------------------
class EdgeBPAnalyzer:
    """Validates, filters, tracks MAP, forecasts hypotension, and logs CSV."""

    def __init__(self, csv_path=CSV_LOG_FILE):
        self.csv_path = csv_path
        self.raw_window = deque(maxlen=FILTER_WINDOW)    # (sbp, dbp, hr)
        self.map_history = deque(maxlen=FILTER_WINDOW)   # (t_min, map_val)
        self.chart_history = deque(maxlen=90)            # Last 90 s for UI
        self.events = deque(maxlen=12)                   # Recent alerts/rejections

        self.last_valid = None
        self.prev_risk = None
        self.consecutive_rejects = 0
        self.sample_count = 0
        self.rejected_count = 0
        self.start_monotonic = time.monotonic()

        self.latest_state = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_sbp": None,
            "raw_dbp": None,
            "raw_hr": None,
            "raw_map": None,
            "sbp": None,
            "dbp": None,
            "hr": None,
            "map": None,
            "slope_per_min": 0.0,
            "predicted_map_5min": None,
            "minutes_to_hypotension": None,
            "risk_level": "NORMAL",
            "accepted": True,
            "reject_reason": "",
            "sample_count": 0,
            "rejected_count": 0,
            "window_fill": 0,
            "demo_mode": "auto",
            "history": [],
            "events": [],
            "disclaimer": DISCLAIMER,
        }
        self._init_csv()

    def _init_csv(self):
        needs_header = (
            not os.path.exists(self.csv_path)
            or os.path.getsize(self.csv_path) == 0
        )
        if needs_header:
            with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "raw_sbp",
                    "raw_dbp",
                    "raw_hr",
                    "accepted",
                    "reject_reason",
                    "filtered_sbp",
                    "filtered_dbp",
                    "filtered_hr",
                    "map_mmhg",
                    "map_slope_mmhg_per_min",
                    "predicted_map_5min",
                    "minutes_to_hypotension",
                    "risk_level",
                ])

    def _record_event(self, level, message):
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        self.events.appendleft({"time": ts, "level": level, "message": message})

    def _validate(self, sbp, dbp, hr):
        """Reject out-of-range physiological readings and sudden spikes."""
        if not (SBP_MIN <= sbp <= SBP_MAX):
            return False, f"SBP out of range ({sbp})"
        if not (DBP_MIN <= dbp <= DBP_MAX):
            return False, f"DBP out of range ({dbp})"
        if dbp >= sbp or (sbp - dbp) < 10.0:
            return False, f"Invalid pulse pressure ({sbp}/{dbp})"
        if not (HR_MIN <= hr <= HR_MAX):
            return False, f"HR out of range ({hr})"

        # Spike rejection against previous valid sample (resets after 3 consecutive
        # rejections so a genuine rapid physiological shift isn't locked out forever)
        if self.last_valid is not None and self.consecutive_rejects < 3:
            prev_sbp, prev_dbp, prev_hr = self.last_valid
            if abs(sbp - prev_sbp) > MAX_SBP_JUMP:
                return False, f"Sudden SBP spike ({prev_sbp} -> {sbp})"
            if abs(dbp - prev_dbp) > MAX_DBP_JUMP:
                return False, f"Sudden DBP spike ({prev_dbp} -> {dbp})"
            if abs(hr - prev_hr) > MAX_HR_JUMP:
                return False, f"Sudden HR spike ({prev_hr} -> {hr})"

        return True, ""

    @staticmethod
    def _linear_regression_slope(points):
        """
        Compute ordinary least-squares slope (mmHg / min) for [(t_min, map), ...].
        Returns 0.0 if fewer than 5 samples are available.
        """
        n = len(points)
        if n < 5:
            return 0.0

        sum_x = sum(p[0] for p in points)
        sum_y = sum(p[1] for p in points)
        mean_x = sum_x / n
        mean_y = sum_y / n

        num = sum((p[0] - mean_x) * (p[1] - mean_y) for p in points)
        den = sum((p[0] - mean_x) ** 2 for p in points)
        if den <= 1e-9:
            return 0.0
        return num / den

    @staticmethod
    def _classify_risk(sbp, map_val, slope, predicted_map_5min):
        """Classify hemodynamic risk in descending order of clinical severity."""
        if sbp < CRITICAL_SBP or map_val < CRITICAL_MAP:
            return "CRITICAL"
        if sbp < HYPOTENSION_SBP or map_val < HYPOTENSION_MAP:
            return "HYPOTENSION"
        if predicted_map_5min is not None and predicted_map_5min < HYPOTENSION_MAP and slope < 0:
            return "WARNING"
        if slope <= WATCH_SLOPE_THRESHOLD:
            return "WATCH"
        return "NORMAL"

    def process_reading(self, raw_sbp, raw_dbp, raw_hr):
        now_iso = datetime.now(timezone.utc).isoformat()
        t_min = (time.monotonic() - self.start_monotonic) / 60.0
        self.sample_count += 1

        accepted, reason = self._validate(raw_sbp, raw_dbp, raw_hr)

        with _SIM_LOCK:
            demo_mode = _SIM_STATE["mode"]

        if not accepted:
            self.rejected_count += 1
            self.consecutive_rejects += 1
            self._record_event("REJECTED", f"Artifact blocked: {reason}")
            state = dict(self.latest_state)
            state.update({
                "timestamp": now_iso,
                "raw_sbp": raw_sbp,
                "raw_dbp": raw_dbp,
                "raw_hr": raw_hr,
                "accepted": False,
                "reject_reason": reason,
                "sample_count": self.sample_count,
                "rejected_count": self.rejected_count,
                "demo_mode": demo_mode,
                "events": list(self.events),
            })
            self.latest_state = state
            self._append_csv(state)
            return state

        # Accepted reading
        self.consecutive_rejects = 0
        self.last_valid = (raw_sbp, raw_dbp, raw_hr)
        self.raw_window.append((raw_sbp, raw_dbp, raw_hr))

        # 30-sample moving average filter
        n = len(self.raw_window)
        filt_sbp = sum(x[0] for x in self.raw_window) / n
        filt_dbp = sum(x[1] for x in self.raw_window) / n
        filt_hr = sum(x[2] for x in self.raw_window) / n

        raw_map = (raw_sbp + 2.0 * raw_dbp) / 3.0
        map_val = (filt_sbp + 2.0 * filt_dbp) / 3.0
        self.map_history.append((t_min, map_val))

        # Linear regression on recent MAP values (clamped >= 0 mmHg)
        slope = self._linear_regression_slope(self.map_history)
        predicted_map_5min = max(0.0, map_val + slope * FORECAST_MINUTES)

        # Estimate time-to-hypotension (minutes until MAP crosses 65 mmHg)
        if filt_sbp < HYPOTENSION_SBP or map_val < HYPOTENSION_MAP:
            minutes_to_hypo = 0.0
        elif slope < -0.1:
            minutes_to_hypo = max(0.0, (HYPOTENSION_MAP - map_val) / slope)
        else:
            minutes_to_hypo = None

        risk_level = self._classify_risk(
            filt_sbp, map_val, slope, predicted_map_5min
        )

        if risk_level != self.prev_risk:
            self._record_event(
                risk_level,
                f"State -> {risk_level} (BP {filt_sbp:.0f}/{filt_dbp:.0f}, MAP {map_val:.1f})",
            )
            self.prev_risk = risk_level

        self.chart_history.append({
            "t": round(t_min * 60.0, 1),
            "map": round(map_val, 1),
            "raw_map": round(raw_map, 1),
            "sbp": round(filt_sbp, 1),
            "dbp": round(filt_dbp, 1),
        })

        state = {
            "timestamp": now_iso,
            "raw_sbp": raw_sbp,
            "raw_dbp": raw_dbp,
            "raw_hr": raw_hr,
            "raw_map": round(raw_map, 1),
            "sbp": round(filt_sbp, 1),
            "dbp": round(filt_dbp, 1),
            "hr": round(filt_hr, 1),
            "map": round(map_val, 1),
            "slope_per_min": round(slope, 2),
            "predicted_map_5min": round(predicted_map_5min, 1),
            "minutes_to_hypotension": (
                round(minutes_to_hypo, 1) if minutes_to_hypo is not None else None
            ),
            "risk_level": risk_level,
            "accepted": True,
            "reject_reason": "",
            "sample_count": self.sample_count,
            "rejected_count": self.rejected_count,
            "window_fill": n,
            "demo_mode": demo_mode,
            "history": list(self.chart_history),
            "events": list(self.events),
            "disclaimer": DISCLAIMER,
        }
        self.latest_state = state
        self._append_csv(state)
        return state

    def _append_csv(self, s):
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                s["timestamp"],
                s["raw_sbp"],
                s["raw_dbp"],
                s["raw_hr"],
                s["accepted"],
                s["reject_reason"],
                s["sbp"],
                s["dbp"],
                s["hr"],
                s["map"],
                s["slope_per_min"],
                s["predicted_map_5min"],
                s["minutes_to_hypotension"],
                s["risk_level"],
            ])


# ---------------------------------------------------------------------------
# 3. Built-in Edge HTTP Dashboard & JSON API
# ---------------------------------------------------------------------------
DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Edge BP &amp; Hypotension Early-Warning Monitor</title>
<style>
  :root {
    --bg: #0b1120; --card: #162032; --border: #26354d;
    --text: #f8fafc; --muted: #94a3b8;
    --normal: #16a34a; --watch: #ca8a04; --warning: #ea580c;
    --hypo: #dc2626; --critical: #991b1b;
  }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; padding: 18px; background: var(--bg); color: var(--text); }
  .wrap { max-width: 1060px; margin: 0 auto; }
  .banner {
    background: #1e293b; border-left: 4px solid #38bdf8; padding: 10px 14px;
    border-radius: 8px; font-size: 0.85rem; color: #e2e8f0; margin-bottom: 14px;
    display: flex; justify-content: space-between; align-items: center; gap: 12px; flex-wrap: wrap;
  }
  .risk-bar {
    padding: 18px 22px; border-radius: 12px; display: flex;
    justify-content: space-between; align-items: center; margin-bottom: 14px;
    background: var(--normal); transition: background 0.3s ease;
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
  }
  .risk-bar.pulse { animation: pulse 1.1s infinite; }
  @keyframes pulse { 0%,100% { filter: brightness(1); } 50% { filter: brightness(1.22); } }
  .risk-label { font-size: 2rem; font-weight: 800; letter-spacing: 0.5px; }
  .controls {
    display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; align-items: center;
  }
  .btn {
    background: #1e293b; color: #e2e8f0; border: 1px solid var(--border);
    padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 0.82rem; font-weight: 600;
  }
  .btn:hover { background: #27364f; }
  .btn.active { border-color: #38bdf8; color: #38bdf8; background: #0f2942; }
  .btn.warn { border-color: #f97316; color: #fdba74; }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px; margin-bottom: 14px;
  }
  .card {
    background: var(--card); border: 1px solid var(--border);
    padding: 15px; border-radius: 10px;
  }
  .label { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; }
  .value { font-size: 1.9rem; font-weight: 700; margin-top: 6px; }
  .sub { font-size: 0.82rem; color: var(--muted); margin-top: 5px; }
  .two-col { display: grid; grid-template-columns: 2fr 1fr; gap: 12px; }
  @media (max-width: 820px) { .two-col { grid-template-columns: 1fr; } }
  svg { width: 100%; height: 220px; background: #090e1a; border-radius: 8px; display: block; }
  .legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.78rem; color: var(--muted); margin-top: 8px; }
  .events { max-height: 220px; overflow-y: auto; font-size: 0.8rem; }
  .ev { padding: 6px 0; border-bottom: 1px solid var(--border); display: flex; gap: 8px; }
  .badge {
    padding: 2px 6px; border-radius: 4px; font-weight: 700; font-size: 0.7rem;
    min-width: 82px; text-align: center; background: #334155;
  }
  .footer { font-size: 0.8rem; color: var(--muted); margin-top: 12px; }
  a { color: #38bdf8; text-decoration: none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="banner">
    <div>
      <strong>DISCLAIMER:</strong> Early-warning screening aid only — NOT a medical diagnosis.
      100% Local Edge Analytics (No Cloud).
    </div>
    <button id="audioBtn" class="btn" onclick="toggleAudio()">Alarm Sound: OFF</button>
  </div>

  <div id="riskBar" class="risk-bar">
    <div>
      <div style="font-size:0.78rem; opacity:0.9;">EDGE RISK CLASSIFICATION</div>
      <div id="riskLevel" class="risk-label">INITIALIZING...</div>
    </div>
    <div style="text-align:right;">
      <div id="clock" style="font-size:0.95rem; font-weight:600;">--</div>
      <div id="counts" style="font-size:0.82rem; opacity:0.92;">Samples: 0</div>
    </div>
  </div>

  <div class="controls">
    <span style="font-size:0.8rem; color:var(--muted); margin-right:4px;">Demo Controls:</span>
    <button id="btn-auto" class="btn active" onclick="setMode('auto')">Auto Demo Cycle</button>
    <button id="btn-normal" class="btn" onclick="setMode('normal')">Normal (~120/80)</button>
    <button id="btn-decline" class="btn" onclick="setMode('decline')">Trigger Decline</button>
    <button id="btn-critical" class="btn" onclick="setMode('critical')">Critical (~68/44)</button>
    <button class="btn warn" onclick="setMode('spike')">Inject Spike Artifact</button>
    <a class="btn" href="/log.csv" download="bp_edge_log.csv">Download CSV Log</a>
  </div>

  <div class="grid">
    <div class="card">
      <div class="label">Current BP (30-Sample Filtered)</div>
      <div id="bp" class="value">-- / --</div>
      <div id="hr" class="sub">HR: -- bpm</div>
    </div>
    <div class="card">
      <div class="label">Mean Arterial Pressure (MAP)</div>
      <div id="map" class="value">--</div>
      <div id="slope" class="sub">Trend: -- mmHg/min</div>
    </div>
    <div class="card">
      <div class="label">Predicted MAP (+5 min)</div>
      <div id="predMap" class="value">--</div>
      <div class="sub">Cutoff: 65 mmHg (Critical: 55)</div>
    </div>
    <div class="card">
      <div class="label">Est. Time to Hypotension</div>
      <div id="tth" class="value">--</div>
      <div id="rawNote" class="sub">Raw: --</div>
    </div>
  </div>

  <div class="two-col">
    <div class="card">
      <div class="label" style="margin-bottom:8px;">
        Real-Time MAP &amp; 5-Min Linear Forecast (mmHg)
      </div>
      <svg id="chart" viewBox="0 0 640 220" preserveAspectRatio="none"></svg>
      <div class="legend">
        <span style="color:#38bdf8;">&#9644; Filtered MAP</span>
        <span style="color:#64748b;">&#9679; Raw Sensor MAP</span>
        <span style="color:#facc15;">- - 5-Min Forecast</span>
        <span style="color:#ef4444;">- - 65 mmHg Cutoff</span>
        <span style="color:#991b1b;">- - 55 mmHg Critical</span>
      </div>
    </div>

    <div class="card">
      <div class="label" style="margin-bottom:8px;">Edge Alert &amp; Rejection Log</div>
      <div id="events" class="events"></div>
    </div>
  </div>

  <div class="footer">
    Endpoints: <a href="/data">/data</a> (Live JSON) &bull;
    <a href="/log.csv">/log.csv</a> (CSV Download) &bull;
    Local file: <code>bp_edge_log.csv</code> &bull; Window: <span id="winFill">0</span>/30
  </div>
</div>

<script>
const RISK_COLORS = {
  NORMAL: "#16a34a",
  WATCH: "#ca8a04",
  WARNING: "#ea580c",
  HYPOTENSION: "#dc2626",
  CRITICAL: "#991b1b"
};

let audioEnabled = false;
let audioCtx = null;

function toggleAudio() {
  audioEnabled = !audioEnabled;
  if (audioEnabled && !audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
  document.getElementById("audioBtn").textContent =
    audioEnabled ? "Alarm Sound: ON" : "Alarm Sound: OFF";
}

function beep(freq) {
  if (!audioEnabled || !audioCtx) return;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = "sine";
  osc.frequency.value = freq;
  gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.18);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + 0.2);
}

async function setMode(mode) {
  await fetch(`/control?mode=${encodeURIComponent(mode)}`);
  refresh();
}

function renderChart(history, pred5m) {
  const svg = document.getElementById("chart");
  if (!history || history.length < 2) { svg.innerHTML = ""; return; }
  const W = 640, H = 220, minY = 40, maxY = 115;
  const yOf = v => H - ((Math.max(minY, Math.min(maxY, v)) - minY) / (maxY - minY)) * H;

  const histW = W * 0.78; // Reserve right 22% for 5-min forecast cone
  const pts = history.map((pt, i) => {
    const x = (i / Math.max(1, history.length - 1)) * histW;
    return `${x.toFixed(1)},${yOf(pt.map).toFixed(1)}`;
  }).join(" ");

  const rawDots = history.map((pt, i) => {
    const x = (i / Math.max(1, history.length - 1)) * histW;
    return `<circle cx="${x.toFixed(1)}" cy="${yOf(pt.raw_map).toFixed(1)}" r="2" fill="#64748b" opacity="0.65" />`;
  }).join("");

  const lastPt = history[history.length - 1];
  const forecastLine = pred5m !== null
    ? `<line x1="${histW.toFixed(1)}" y1="${yOf(lastPt.map).toFixed(1)}" x2="${W}" y2="${yOf(pred5m).toFixed(1)}"
             stroke="#facc15" stroke-width="2.2" stroke-dasharray="5,4" />`
    : "";

  const y65 = yOf(65), y55 = yOf(55);
  svg.innerHTML = `
    <line x1="0" y1="${y65}" x2="${W}" y2="${y65}" stroke="#ef4444" stroke-width="1.3" stroke-dasharray="6,4" />
    <text x="6" y="${y65 - 4}" fill="#ef4444" font-size="11">65 mmHg</text>
    <line x1="0" y1="${y55}" x2="${W}" y2="${y55}" stroke="#991b1b" stroke-width="1.3" stroke-dasharray="4,4" />
    <text x="6" y="${y55 - 4}" fill="#fca5a5" font-size="11">55 mmHg</text>
    <line x1="${histW}" y1="0" x2="${histW}" y2="${H}" stroke="#334155" stroke-width="1" />
    ${rawDots}
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${pts}" />
    ${forecastLine}
  `;
}

async function refresh() {
  try {
    const res = await fetch("/data");
    const d = await res.json();

    const bar = document.getElementById("riskBar");
    bar.style.background = RISK_COLORS[d.risk_level] || "#334155";
    bar.classList.toggle("pulse", d.risk_level === "HYPOTENSION" || d.risk_level === "CRITICAL");

    document.getElementById("riskLevel").textContent = d.risk_level;
    document.getElementById("clock").textContent = new Date(d.timestamp).toLocaleTimeString();
    document.getElementById("counts").textContent =
      `Samples: ${d.sample_count} | Rejected: ${d.rejected_count}`;
    document.getElementById("winFill").textContent = d.window_fill;

    ["auto", "normal", "decline", "critical"].forEach(m => {
      const el = document.getElementById(`btn-${m}`);
      if (el) el.classList.toggle("active", d.demo_mode === m);
    });

    document.getElementById("bp").textContent =
      d.sbp !== null ? `${d.sbp} / ${d.dbp}` : "-- / --";
    document.getElementById("hr").textContent =
      d.hr !== null ? `HR: ${d.hr} bpm` : "HR: --";
    document.getElementById("map").textContent =
      d.map !== null ? `${d.map} mmHg` : "--";
    document.getElementById("slope").textContent =
      `Trend: ${d.slope_per_min >= 0 ? "+" : ""}${d.slope_per_min} mmHg/min`;
    document.getElementById("predMap").textContent =
      d.predicted_map_5min !== null ? `${d.predicted_map_5min} mmHg` : "--";

    if (d.minutes_to_hypotension === 0) {
      document.getElementById("tth").textContent = "NOW (0.0 min)";
    } else if (d.minutes_to_hypotension !== null) {
      document.getElementById("tth").textContent = `${d.minutes_to_hypotension} min`;
    } else {
      document.getElementById("tth").textContent = "Stable / N/A";
    }

    document.getElementById("rawNote").textContent = d.accepted
      ? `Raw: ${d.raw_sbp}/${d.raw_dbp} HR ${d.raw_hr}`
      : `REJECTED: ${d.reject_reason}`;

    renderChart(d.history, d.predicted_map_5min);

    const evBox = document.getElementById("events");
    evBox.innerHTML = (d.events || []).map(ev => `
      <div class="ev">
        <span style="color:#64748b;">${ev.time}</span>
        <span class="badge" style="background:${RISK_COLORS[ev.level] || '#475569'}">${ev.level}</span>
        <span>${ev.message}</span>
      </div>
    `).join("") || '<div style="color:#64748b;">No events yet.</div>';

    if (d.risk_level === "WARNING") beep(660);
    if (d.risk_level === "HYPOTENSION" || d.risk_level === "CRITICAL") beep(880);
  } catch (err) {
    console.error("Dashboard poll error:", err);
  }
}
refresh();
setInterval(refresh, 1000);
</script>
</body>
</html>
"""


def make_handler(analyzer, lock):
    class EdgeRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/data":
                with lock:
                    payload = json.dumps(analyzer.latest_state).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif parsed.path == "/control":
                params = parse_qs(parsed.query)
                mode = params.get("mode", [""])[0]
                active_mode = set_demo_mode(mode)
                payload = json.dumps({"ok": True, "mode": active_mode}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif parsed.path == "/log.csv":
                with lock:
                    if os.path.exists(analyzer.csv_path):
                        with open(analyzer.csv_path, "rb") as f:
                            data = f.read()
                    else:
                        data = b""
                self.send_response(200)
                self.send_header("Content-Type", "text/csv; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="bp_edge_log.csv"')
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404, "Not Found")

        def log_message(self, format, *args):
            # Silence per-second polling logs so console output stays readable
            return

    return EdgeRequestHandler


def sensor_loop(analyzer, lock, stop_event):
    while not stop_event.is_set():
        sbp, dbp, hr = read_sensor()
        with lock:
            state = analyzer.process_reading(sbp, dbp, hr)
        status = "OK" if state["accepted"] else f"REJECTED({state['reject_reason']})"
        print(
            f"[{state['risk_level']:11s}] {status:14s} "
            f"BP={state['sbp']}/{state['dbp']} HR={state['hr']} "
            f"MAP={state['map']} Slope={state['slope_per_min']:+.2f}/min "
            f"Pred5m={state['predicted_map_5min']} TTH={state['minutes_to_hypotension']}m",
            flush=True,
        )
        stop_event.wait(SAMPLE_INTERVAL_SEC)


# ---------------------------------------------------------------------------
# 4. Self-Verification Suite (--test)
# ---------------------------------------------------------------------------
def run_self_tests():
    """Verify validation, filtering, regression prediction, risk levels, CSV & HTTP."""
    import http.client

    test_csv = "_self_test_bp_log.csv"
    if os.path.exists(test_csv):
        os.remove(test_csv)

    fake_t = [1000.0]
    orig_monotonic = time.monotonic
    time.monotonic = lambda: fake_t[0]
    _SIM_STATE["cycle_start"] = 1000.0
    _SIM_STATE["mode"] = "auto"

    try:
        analyzer = EdgeBPAnalyzer(test_csv)

        for sec in range(8):
            fake_t[0] = 1000.0 + sec
            st = analyzer.process_reading(120.0, 80.0, 72.0)
        assert st["risk_level"] == "NORMAL", st

        # Spike & range rejection
        assert not analyzer.process_reading(350.0, 80.0, 72.0)["accepted"]
        assert not analyzer.process_reading(190.0, 80.0, 72.0)["accepted"]

        seen = set()
        for sec in range(8, 105):
            fake_t[0] = 1000.0 + sec
            sbp, dbp, hr = read_sensor()
            st = analyzer.process_reading(sbp, dbp, hr)
            seen.add(st["risk_level"])

        assert {"NORMAL", "WATCH", "WARNING", "HYPOTENSION", "CRITICAL"} == seen, seen
    finally:
        time.monotonic = orig_monotonic

    lock = threading.Lock()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(analyzer, lock))
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/")
        r_root = conn.getresponse()
        r_root.read()
        assert r_root.status == 200

        conn.request("GET", "/data")
        r_data = conn.getresponse()
        payload = json.loads(r_data.read().decode("utf-8"))
        assert r_data.status == 200 and payload["rejected_count"] == 2

        conn.request("GET", "/log.csv")
        r_csv = conn.getresponse()
        csv_text = r_csv.read().decode("utf-8")
        assert r_csv.status == 200 and "predicted_map_5min" in csv_text
        conn.close()
    finally:
        srv.shutdown()
        srv.server_close()
        if os.path.exists(test_csv):
            os.remove(test_csv)

    print("SELF-TEST PASSED: All 5 risk levels, spike rejection, CSV & HTTP verified.")


def main():
    parser = argparse.ArgumentParser(
        description="Edge Blood Pressure Monitor & Hypotension Predictor"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Run automated verification suite and exit",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=PORT,
        help=f"HTTP server port (default: {PORT})",
    )
    args = parser.parse_args()

    if args.test:
        run_self_tests()
        return

    print("=" * 72)
    print("Edge Blood Pressure Monitor & Hypotension Predictor")
    print(f"DISCLAIMER: {DISCLAIMER}")
    print(f"Dashboard : http://localhost:{args.port}/")
    print(f"JSON API  : http://localhost:{args.port}/data")
    print(f"CSV Export: http://localhost:{args.port}/log.csv")
    print(f"CSV Log   : {os.path.abspath(CSV_LOG_FILE)}")
    print("Press Ctrl+C to stop.")
    print("=" * 72)

    analyzer = EdgeBPAnalyzer(CSV_LOG_FILE)
    lock = threading.Lock()
    stop_event = threading.Event()

    worker = threading.Thread(
        target=sensor_loop, args=(analyzer, lock, stop_event), daemon=True
    )
    worker.start()

    server = ThreadingHTTPServer((HOST, args.port), make_handler(analyzer, lock))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down edge server...")
    finally:
        stop_event.set()
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
