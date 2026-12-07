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

# Global start time for the built-in simulation cycle
_SIM_START_TIME = time.monotonic()


# ---------------------------------------------------------------------------
# 1. Sensor Layer (Swap this single function for real hardware)
# ---------------------------------------------------------------------------
def read_sensor():
    """
    Simulate a blood pressure monitor returning (systolic, diastolic, heart_rate)
    at 1 reading/sec. Starts normal (~120/80, HR 72) and gradually declines to
    ~85/50 (HR 104) over ~140 seconds, holds briefly, then repeats for demos.

    To integrate a real sensor (Serial / BLE / MQTT), replace the body of this
    function and return (float_sbp, float_dbp, float_hr).
    """
    elapsed = (time.monotonic() - _SIM_START_TIME) % 180.0

    if elapsed < 20.0:
        # Phase 1: Baseline normal (~120/80)
        progress = 0.0
    elif elapsed < 140.0:
        # Phase 2: Smooth ease-in/out decline from 120/80 to 85/50 over 120 s
        t = (elapsed - 20.0) / 120.0
        progress = 0.5 * (1.0 - math.cos(math.pi * t))
    else:
        # Phase 3: Hold at hypotensive plateau (~85/50) until cycle restarts
        progress = 1.0

    sbp = 120.0 - 35.0 * progress + random.gauss(0.0, 0.8)
    dbp = 80.0 - 30.0 * progress + random.gauss(0.0, 0.6)
    hr = 72.0 + 32.0 * progress + random.gauss(0.0, 1.0)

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
        self.chart_history = deque(maxlen=120)           # Last 120 s for UI

        self.last_valid = None
        self.consecutive_rejects = 0
        self.sample_count = 0
        self.rejected_count = 0
        self.start_monotonic = time.monotonic()

        self.latest_state = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "raw_sbp": None,
            "raw_dbp": None,
            "raw_hr": None,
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
            "history": [],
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

        if not accepted:
            self.rejected_count += 1
            self.consecutive_rejects += 1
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

        # Mean Arterial Pressure: MAP = (SBP + 2 * DBP) / 3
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

        self.chart_history.append({
            "t": round(t_min * 60.0, 1),
            "map": round(map_val, 1),
            "sbp": round(filt_sbp, 1),
            "dbp": round(filt_dbp, 1),
        })

        state = {
            "timestamp": now_iso,
            "raw_sbp": raw_sbp,
            "raw_dbp": raw_dbp,
            "raw_hr": raw_hr,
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
            "history": list(self.chart_history),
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
    --bg: #0f172a; --card: #1e293b; --text: #f8fafc; --muted: #94a3b8;
    --normal: #16a34a; --watch: #eab308; --warning: #f97316;
    --hypo: #ef4444; --critical: #b91c1c;
  }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; padding: 20px; background: var(--bg); color: var(--text); }
  .wrap { max-width: 960px; margin: 0 auto; }
  .banner {
    background: #334155; border-left: 4px solid #38bdf8; padding: 10px 14px;
    border-radius: 6px; font-size: 0.85rem; color: #e2e8f0; margin-bottom: 16px;
  }
  .risk-bar {
    padding: 18px 22px; border-radius: 10px; display: flex;
    justify-content: space-between; align-items: center; margin-bottom: 16px;
    background: var(--normal); transition: background 0.3s ease;
  }
  .risk-label { font-size: 1.8rem; font-weight: 800; letter-spacing: 0.5px; }
  .grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 14px; margin-bottom: 16px;
  }
  .card { background: var(--card); padding: 16px; border-radius: 10px; }
  .label { font-size: 0.8rem; color: var(--muted); text-transform: uppercase; }
  .value { font-size: 1.9rem; font-weight: 700; margin-top: 6px; }
  .sub { font-size: 0.8rem; color: var(--muted); margin-top: 4px; }
  svg { width: 100%; height: 180px; background: #0b1120; border-radius: 8px; }
  .footer { font-size: 0.8rem; color: var(--muted); margin-top: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <div class="banner">
    <strong>DISCLAIMER:</strong> Early-warning screening aid only — NOT a medical diagnosis.
    All analytics run locally on the edge server (no cloud).
  </div>

  <div id="riskBar" class="risk-bar">
    <div>
      <div style="font-size:0.8rem; opacity:0.9;">EDGE RISK CLASSIFICATION</div>
      <div id="riskLevel" class="risk-label">INITIALIZING...</div>
    </div>
    <div style="text-align:right;">
      <div id="clock" style="font-size:0.9rem;">--</div>
      <div id="counts" style="font-size:0.8rem; opacity:0.9;">Samples: 0</div>
    </div>
  </div>

  <div class="grid">
    <div class="card">
      <div class="label">Current BP (Filtered)</div>
      <div id="bp" class="value">-- / --</div>
      <div id="hr" class="sub">HR: -- bpm</div>
    </div>
    <div class="card">
      <div class="label">Mean Arterial Pressure</div>
      <div id="map" class="value">--</div>
      <div id="slope" class="sub">Trend: -- mmHg/min</div>
    </div>
    <div class="card">
      <div class="label">Predicted MAP (+5 min)</div>
      <div id="predMap" class="value">--</div>
      <div class="sub">Hypotension cutoff: 65 mmHg</div>
    </div>
    <div class="card">
      <div class="label">Est. Time to Hypotension</div>
      <div id="tth" class="value">--</div>
      <div id="rawNote" class="sub">Raw: --</div>
    </div>
  </div>

  <div class="card">
    <div class="label" style="margin-bottom:8px;">MAP Trend (30-Sample Filtered, mmHg) &mdash; Red Line = 65 mmHg</div>
    <svg id="chart" viewBox="0 0 600 180" preserveAspectRatio="none"></svg>
  </div>

  <div class="footer">
    JSON API: <a href="/data" style="color:#38bdf8;">/data</a> &bull;
    CSV Log: <code>bp_edge_log.csv</code> &bull; Auto-refreshing every 1s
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

function renderChart(history) {
  const svg = document.getElementById("chart");
  if (!history || history.length < 2) { svg.innerHTML = ""; return; }
  const W = 600, H = 180, minY = 45, maxY = 115;
  const yOf = v => H - ((Math.max(minY, Math.min(maxY, v)) - minY) / (maxY - minY)) * H;

  const threshY = yOf(65);
  const pts = history.map((pt, i) => {
    const x = (i / Math.max(1, history.length - 1)) * W;
    return `${x.toFixed(1)},${yOf(pt.map).toFixed(1)}`;
  }).join(" ");

  svg.innerHTML = `
    <line x1="0" y1="${threshY}" x2="${W}" y2="${threshY}"
          stroke="#ef4444" stroke-width="1.5" stroke-dasharray="6,4" />
    <polyline fill="none" stroke="#38bdf8" stroke-width="2.5" points="${pts}" />
  `;
}

async function refresh() {
  try {
    const res = await fetch("/data");
    const d = await res.json();
    const bar = document.getElementById("riskBar");
    bar.style.background = RISK_COLORS[d.risk_level] || "#334155";
    document.getElementById("riskLevel").textContent = d.risk_level;
    document.getElementById("clock").textContent = new Date(d.timestamp).toLocaleTimeString();
    document.getElementById("counts").textContent =
      `Samples: ${d.sample_count} (Rejected: ${d.rejected_count})`;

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

    renderChart(d.history);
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
            if self.path == "/" or self.path.startswith("/?"):
                body = DASHBOARD_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/data":
                with lock:
                    payload = json.dumps(analyzer.latest_state).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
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
        print(
            f"[{state['risk_level']:11s}] BP={state['sbp']}/{state['dbp']} "
            f"HR={state['hr']} MAP={state['map']} "
            f"Slope={state['slope_per_min']:+.2f}/min "
            f"Pred5m={state['predicted_map_5min']} "
            f"TTH={state['minutes_to_hypotension']} min"
        )
        stop_event.wait(SAMPLE_INTERVAL_SEC)


def main():
    print("=" * 72)
    print("Edge Blood Pressure Monitor & Hypotension Predictor")
    print(f"DISCLAIMER: {DISCLAIMER}")
    print(f"Dashboard : http://localhost:{PORT}/")
    print(f"JSON API  : http://localhost:{PORT}/data")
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

    server = ThreadingHTTPServer((HOST, PORT), make_handler(analyzer, lock))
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
