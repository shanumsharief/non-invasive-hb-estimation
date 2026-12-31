#!/usr/bin/env python3
"""
hb_dashboard.py -- live PPG dashboard (stands in for the OLED) with an Hb estimate at the end

    python3 hb_dashboard.py                      # real sensor, opens http://127.0.0.1:8000
    python3 hb_dashboard.py --demo               # simulated sensor, no hardware needed
    python3 hb_dashboard.py --port /dev/cu.usbserial-0001 --duration 45

Needs the SENSOR-ONLY firmware (prints  millis,red,ir  at 50 Hz). Close the Arduino Serial Monitor
and ppg_logger.py first: only one program can use the serial port.

Flow: IDLE (live preview) -> START -> WAITING for finger -> SETTLING (3 s) -> RECORDING
      -> ANALYSING -> RESULT. Lifting the finger or a data glitch restarts the recording.

Hb value:
  * If calibration.json exists  -> Hb = a + b * R   (fitted from YOUR volunteers, see the panel)
  * else, if hb_model_fused.pkl exists -> fused RF (PPG + age + gender), labelled UNCALIBRATED
Neither is a validated measurement. This is an experimental prototype, not a medical device.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import threading
import time
import webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(os.path.dirname(BASE), "ml"))  # repo layout
sys.path.insert(0, os.path.dirname(BASE))  # flat layout
import ppg_features as pf  # noqa: E402

# ---------------------------------------------------------------- settings
BAUD = 115200
FINGER_IR_MIN = 30000        # IR below this = no finger
LOST_AFTER = 5               # consecutive low-IR samples = finger lost
MAX_GAP = 0.25               # s; a longer stall in the data = not continuous
SETTLE_S = 3.0               # s of contact before recording starts
LIVE_WINDOW_S = 10           # s of signal used for the live heart rate
LIVE_MIN_S = 6               # s needed before the live numbers appear
WAVE_POINTS = 300            # samples shown on the waveform (6 s)

RECORD_DIR = os.path.join(BASE, "recordings")
LOG_FILE = os.path.join(BASE, "results_log.csv")
CAL_FILE = os.path.join(BASE, "calibration.json")
MODEL_CANDIDATES = [("hb_model_waveform.pkl", "feature_names_waveform.pkl"),
                    ("hb_model_fused.pkl", "feature_names_fused.pkl"),
                    ("hb_model_v2.pkl", "feature_names_v2.pkl"),
                    ("hb_model.pkl", "feature_names.pkl")]
LOG_FIELDS = ["id", "timestamp", "name", "age", "gender", "duration_s", "fs_hz", "hr_bpm",
              "r_ratio", "pi_pct", "quality", "est_hb", "hb_mode", "ref_hb", "file"]


def jsonable(o):
    """Make numpy / NaN values safe for JSON."""
    if isinstance(o, dict):
        return {k: jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------- application state
class App:
    def __init__(self, duration):
        self.lock = threading.RLock()
        self.duration = float(duration)
        self.phase = "IDLE"
        self.message = "Place finger on the sensor"
        self.conn, self.conn_msg = "connecting", "Connecting..."
        self.finger, self.low_run, self.last_t = False, 0, None
        self.sample_count, self.last_sample_wall = 0, 0.0
        self.recent = deque(maxlen=int(LIVE_WINDOW_S * 55) + 50)
        self.wave = deque([0.0] * WAVE_POINTS, maxlen=WAVE_POINTS)
        self.sos = butter(2, [0.5, 4.0], btype="band", fs=50.0, output="sos")
        self.zi = None
        self.settle_t0, self.rec, self.rec_t0 = None, [], None
        self.live = {"hr": None, "r": None, "pi": None, "quality": "WAIT"}
        self.result = None
        self.subject = {"name": "", "age": 21, "gender": "F"}
        self.restarts = 0
        self.history = []
        self.model, self.model_cols, self.model_name = None, None, None
        self._load_model()
        self.calibration = self._load_calibration()
        self.history = self._read_log()

    # ---- model / calibration -------------------------------------------------
    def _load_model(self):
        search_dirs = [BASE, os.path.dirname(BASE),
                       os.path.join(os.path.dirname(BASE), "ml")]
        for mp, fp in MODEL_CANDIDATES:
          for d in search_dirs:
            mpath, fpath = os.path.join(d, mp), os.path.join(d, fp)
            if os.path.exists(mpath) and os.path.exists(fpath):
                try:
                    import joblib
                    self.model = joblib.load(mpath)
                    self.model_cols = list(joblib.load(fpath))
                    self.model_name = mp
                    return
                except Exception as e:  # missing xgboost, version mismatch...
                    print(f"  ! could not load {mp}: {e}")

    def _load_calibration(self):
        try:
            with open(CAL_FILE) as f:
                return json.load(f)
        except Exception:
            return None

    def fit_calibration(self):
        rows = [r for r in self._read_log()
                if r.get("ref_hb") not in ("", None) and r.get("r_ratio") not in ("", None)
                and r.get("quality") in ("GOOD", "FAIR")]
        pts = []
        for r in rows:
            try:
                pts.append((float(r["r_ratio"]), float(r["ref_hb"])))
            except ValueError:
                pass
        if len(pts) < 3:
            return {"ok": False, "error": f"Need at least 3 good measurements with a reference Hb (have {len(pts)})."}
        x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
        if np.ptp(x) < 1e-6:
            return {"ok": False, "error": "All R ratios are identical; cannot fit."}
        b, a = np.polyfit(x, y, 1)
        r = float(np.corrcoef(x, y)[0, 1])
        loo = None
        if len(pts) >= 4:
            errs = []
            for i in range(len(pts)):
                m = np.arange(len(pts)) != i
                bi, ai = np.polyfit(x[m], y[m], 1)
                errs.append(abs(ai + bi * x[i] - y[i]))
            loo = float(np.mean(errs))
        warn = []
        if len(pts) < 5:
            warn.append("fewer than 5 points")
        if abs(r) < 0.5:
            warn.append("weak correlation between R and Hb")
        cal = {"a": float(a), "b": float(b), "n": len(pts), "r": r, "loo_mae": loo,
               "r_min": float(x.min()), "r_max": float(x.max()),
               "fitted_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "warnings": warn}
        with open(CAL_FILE, "w") as f:
            json.dump(cal, f, indent=2)
        with self.lock:
            self.calibration = cal
        return {"ok": True, "calibration": cal}

    def clear_calibration(self):
        try:
            os.remove(CAL_FILE)
        except FileNotFoundError:
            pass
        with self.lock:
            self.calibration = None

    def _estimate_hb(self, A, red, ir, fs, subj):
        cal = self.calibration
        if cal and A.get("r_ratio") is not None:
            r = A["r_ratio"]
            span = max(cal["r_max"] - cal["r_min"], 1e-6)
            extrap = not (cal["r_min"] - 0.25 * span <= r <= cal["r_max"] + 0.25 * span)
            hb = float(np.clip(cal["a"] + cal["b"] * r, 4.0, 20.0))
            return {"hb": hb, "mode": "calibrated", "extrapolated": extrap,
                    "label": f"Calibrated on {cal['n']} measurements. Experimental."}
        if self.model is not None:
            import pandas as pd
            if self.model_name and "waveform" in self.model_name:
                from features16 import extract16
                feats = extract16(red, ir, fs or pf.FS_NOMINAL)
            else:
                feats = pf.legacy_features(red, ir, fs or pf.FS_NOMINAL)
            feats["age"] = subj["age"]
            feats["gender"] = 0 if subj["gender"] == "F" else 1
            row = [feats.get(c, 0.0) for c in self.model_cols]
            X = pd.DataFrame([np.nan_to_num(np.array(row, float))], columns=self.model_cols)
            hb = float(np.clip(self.model.predict(X)[0], 4.0, 20.0))
            return {"hb": hb, "mode": "model", "extrapolated": False,
                    "label": "UNCALIBRATED demo estimate from the public-data model."}
        return {"hb": None, "mode": "none", "extrapolated": False,
                "label": "No model or calibration available."}

    # ---- log -----------------------------------------------------------------
    def _read_log(self):
        try:
            with open(LOG_FILE, newline="") as f:
                return list(csv.DictReader(f))
        except FileNotFoundError:
            return []

    def _write_log(self, rows):
        with open(LOG_FILE, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    def set_reference(self, rid, ref):
        with self.lock:
            rows = self._read_log()
            hit = False
            for r in rows:
                if str(r.get("id")) == str(rid):
                    r["ref_hb"] = "" if ref is None else f"{ref:.1f}"
                    hit = True
            if not hit:
                return False
            self._write_log(rows)
            self.history = rows
            if self.result and str(self.result.get("id")) == str(rid):
                self.result["ref_hb"] = ref
            return True

    # ---- connection ----------------------------------------------------------
    def set_conn(self, state, msg):
        with self.lock:
            self.conn, self.conn_msg = state, msg

    def reset_stream(self):
        with self.lock:
            self.last_t, self.finger, self.low_run, self.zi = None, False, 0, None
            self.recent.clear()
            if self.phase in ("SETTLING", "RECORDING"):
                self.phase, self.rec = "WAITING", []
                self.message = "Reconnected. Place finger."

    # ---- measurement control -------------------------------------------------
    def start(self, name, age, gender):
        with self.lock:
            self.subject = {"name": (name or "").strip()[:40], "age": int(min(max(age, 1), 120)),
                            "gender": "M" if str(gender).upper().startswith("M") else "F"}
            self.result, self.rec = None, []
            self.phase = "WAITING"
            self.message = "Place finger on the sensor"

    def reset(self):
        with self.lock:
            self.phase, self.result, self.rec = "IDLE", None, []
            self.message = "Place finger on the sensor"

    def _restart(self, msg):
        self.phase, self.rec = "WAITING", []
        self.restarts += 1
        self.message = msg

    # ---- sample handling (called by the serial thread) -------------------------
    def on_sample(self, t, red, ir):
        with self.lock:
            self.sample_count += 1
            self.last_sample_wall = time.time()
            glitch = self.last_t is not None and (t < self.last_t or t - self.last_t > MAX_GAP)
            self.last_t = t
            if glitch:
                self.recent.clear()

            present = ir >= FINGER_IR_MIN
            self.low_run = 0 if present else self.low_run + 1
            if present and not self.finger:
                self.finger = True
                self.zi = sosfilt_zi(self.sos) * float(ir)
                self.recent.clear()
            elif (not present) and self.finger and self.low_run >= LOST_AFTER:
                self.finger, self.zi = False, None
                self.recent.clear()

            if self.finger and present:
                y, self.zi = sosfilt(self.sos, [float(ir)], zi=self.zi)
                self.wave.append(float(y[0]))
                self.recent.append((t, float(red), float(ir)))
            elif not self.finger:
                self.wave.append(0.0)

            ph = self.phase
            if ph == "WAITING":
                if self.finger and present:
                    self.phase, self.settle_t0 = "SETTLING", t
                    self.message = "Finger detected. Hold still."
            elif ph == "SETTLING":
                if not self.finger:
                    self.phase = "WAITING"
                    self.message = "Finger lost. Place it again."
                elif glitch:
                    self.settle_t0 = t
                elif t - self.settle_t0 >= SETTLE_S:
                    self.phase, self.rec, self.rec_t0 = "RECORDING", [], t
                    self.message = "Recording. Keep still."
            elif ph == "RECORDING":
                if not self.finger:
                    self._restart("Finger lifted. Restarting.")
                elif glitch:
                    self._restart("Signal glitch. Check wires.")
                elif present:
                    self.rec.append((t, float(red), float(ir)))
                    if t - self.rec_t0 >= self.duration:
                        rec, self.rec = self.rec, []
                        self.phase, self.message = "ANALYZING", "Analysing."
                        threading.Thread(target=self._finish, args=(rec,), daemon=True).start()

    def _finish(self, rec):
        try:
            arr = np.array(rec, float)
            t, red, ir = arr[:, 0], arr[:, 1], arr[:, 2]
            dur = float(t[-1] - t[0])
            fs = (len(t) - 1) / dur if dur > 0 else None
            A = pf.analyze(red, ir, fs)
            with self.lock:
                subj = dict(self.subject)
            est = self._estimate_hb(A, red, ir, fs, subj) if A["ok"] else \
                {"hb": None, "mode": "none", "extrapolated": False, "label": ""}
            stamp = datetime.now()
            safe = re.sub(r"[^A-Za-z0-9_-]+", "_", subj["name"]).strip("_") or "anon"
            os.makedirs(RECORD_DIR, exist_ok=True)
            fname = f"{safe}_{stamp.strftime('%Y%m%d_%H%M%S')}.csv"
            with open(os.path.join(RECORD_DIR, fname), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["time_s", "red", "ir"])
                for ti, r_, i_ in zip(t - t[0], red, ir):
                    w.writerow([f"{ti:.4f}", int(r_), int(i_)])
            with self.lock:
                rows = self._read_log()
                rid = (max([int(r["id"]) for r in rows if str(r.get("id", "")).isdigit()] or [0]) + 1)
                fmt = lambda v, d: "" if v is None else f"{v:.{d}f}"
                rows.append({"id": rid, "timestamp": stamp.strftime("%Y-%m-%d %H:%M:%S"),
                             "name": subj["name"], "age": subj["age"], "gender": subj["gender"],
                             "duration_s": f"{dur:.1f}", "fs_hz": fmt(fs, 1),
                             "hr_bpm": fmt(A["hr"], 1), "r_ratio": fmt(A["r_ratio"], 4),
                             "pi_pct": fmt(A["pi"], 2), "quality": A["quality"],
                             "est_hb": fmt(est["hb"], 1), "hb_mode": est["mode"],
                             "ref_hb": "", "file": fname})
                self._write_log(rows)
                self.history = rows
                self.result = {"id": rid, "ok": A["ok"], "hb": est["hb"], "mode": est["mode"],
                               "label": est["label"], "extrapolated": est["extrapolated"],
                               "hr": A["hr"], "r_ratio": A["r_ratio"], "pi": A["pi"],
                               "quality": A["quality"], "reasons": A["reasons"],
                               "n_valid": A["n_valid"], "fs": fs, "duration": dur,
                               "file": fname, "ref_hb": None}
                self.phase = "RESULT"
                self.message = "Done." if A["ok"] else "Quality too low. Retry."
        except Exception as e:  # never leave the UI stuck on ANALYZING
            with self.lock:
                self.result = {"id": None, "ok": False, "hb": None, "mode": "none", "label": "",
                               "reasons": [f"analysis error: {e}"], "quality": "POOR"}
                self.phase, self.message = "RESULT", "Analysis failed."

    # ---- live analysis -------------------------------------------------------
    def live_loop(self):
        while True:
            time.sleep(1.0)
            try:
                with self.lock:
                    finger, buf = self.finger, list(self.recent)
                live = {"hr": None, "r": None, "pi": None, "quality": "WAIT"}
                if finger and len(buf) >= LIVE_MIN_S * 45:
                    a = np.array(buf, float)
                    span = a[-1, 0] - a[0, 0]
                    fs = (len(a) - 1) / span if span > 0 else None
                    A = pf.analyze(a[:, 1], a[:, 2], fs)
                    live = {"hr": A["hr"], "r": A["r_ratio"], "pi": A["pi"], "quality": A["quality"]}
                with self.lock:
                    self.live = live
            except Exception:
                pass

    # ---- snapshot for the browser ----------------------------------------------
    def snapshot(self):
        with self.lock:
            prog = 0.0
            if self.phase == "RECORDING" and self.rec:
                prog = (self.rec[-1][0] - self.rec_t0) / self.duration
            elif self.phase == "SETTLING" and self.settle_t0 is not None and self.last_t:
                prog = (self.last_t - self.settle_t0) / SETTLE_S
            stalled = self.conn == "ok" and (time.time() - self.last_sample_wall) > 2.0
            snap = {"phase": self.phase, "message": self.message, "conn": self.conn,
                    "conn_msg": self.conn_msg, "stalled": stalled, "finger": self.finger,
                    "live": self.live, "wave": [round(v, 1) for v in self.wave],
                    "progress": max(0.0, min(1.0, prog)), "duration": self.duration,
                    "settle_s": SETTLE_S, "result": self.result, "restarts": self.restarts,
                    "history": self.history[-8:][::-1], "calibration": self.calibration,
                    "model": self.model_name, "subject": self.subject}
        return jsonable(snap)


# ---------------------------------------------------------------- data sources
def find_port():
    try:
        from serial.tools import list_ports
        ports = [p.device for p in list_ports.comports()]
    except Exception:
        return None
    for key in ("usbserial", "wchusbserial", "SLAB", "ttyUSB", "ttyACM", "COM"):
        for p in ports:
            if key in p:
                return p
    return ports[0] if ports else None


def serial_loop(app, port_arg):
    import serial
    while True:
        port = port_arg or find_port()
        if not port:
            app.set_conn("error", "No USB serial port found. Plug in the ESP32.")
            time.sleep(2)
            continue
        try:
            ser = serial.Serial(port, BAUD, timeout=1)
        except Exception as e:
            app.set_conn("error", f"Cannot open {port}: {e}. Close the Arduino Serial Monitor / other scripts.")
            time.sleep(2)
            continue
        app.set_conn("ok", f"Connected to {port}")
        try:
            time.sleep(2)               # the ESP32 resets when the port opens
            ser.reset_input_buffer()
            app.reset_stream()
            while True:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not line:
                    continue
                p = line.split(",")
                try:
                    if len(p) == 3:
                        t, red, ir = int(p[0]) / 1000.0, int(p[1]), int(p[2])
                    elif len(p) == 2:
                        t, red, ir = time.time(), int(p[0]), int(p[1])
                    else:
                        continue
                except ValueError:
                    continue
                app.on_sample(t, red, ir)
        except Exception as e:
            app.set_conn("error", f"Serial connection lost: {e}")
        finally:
            try:
                ser.close()
            except Exception:
                pass
        time.sleep(2)


def demo_loop(app):
    app.set_conn("ok", "DEMO MODE: simulated sensor (no hardware)")
    rng = np.random.default_rng(0)
    t0 = time.time()
    phase, nxt = 0.0, time.time()
    while True:
        t = time.time() - t0
        on = t > 4.0                                    # finger "placed" after 4 s
        bpm = 72 * (1 + 0.03 * math.sin(2 * math.pi * 0.1 * t))
        phase += bpm / 60.0 / 50.0
        w = math.sin(2 * math.pi * phase) + 0.35 * math.sin(4 * math.pi * phase + 1.0)
        if on:
            red = 185000 + 1800 * w + rng.normal(0, 120)
            ir = 215000 + 2800 * w + rng.normal(0, 120)
        else:
            red, ir = 1500 + rng.normal(0, 5), 1400 + rng.normal(0, 5)
        app.on_sample(t, int(red), int(ir))
        nxt += 0.02
        time.sleep(max(0.0, nxt - time.time()))


# ---------------------------------------------------------------- web server
def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, HTML, "text/html; charset=utf-8")
            elif self.path.startswith("/state"):
                self._send(200, json.dumps(app.snapshot()))
            else:
                self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
            except Exception:
                return self._send(400, json.dumps({"ok": False, "error": "bad request"}))
            try:
                if self.path == "/api/start":
                    app.start(body.get("name", ""), int(body.get("age") or 21), body.get("gender", "F"))
                    out = {"ok": True}
                elif self.path == "/api/reset":
                    app.reset()
                    out = {"ok": True}
                elif self.path == "/api/ref":
                    raw = body.get("ref_hb")
                    ref = None if raw in (None, "") else float(raw)
                    if ref is not None and not (3.0 <= ref <= 25.0):
                        out = {"ok": False, "error": "Reference Hb should be between 3 and 25 g/dL."}
                    else:
                        out = {"ok": app.set_reference(body.get("id"), ref)}
                elif self.path == "/api/calibrate":
                    out = app.fit_calibration()
                elif self.path == "/api/clear_calibration":
                    app.clear_calibration()
                    out = {"ok": True}
                else:
                    return self._send(404, json.dumps({"ok": False, "error": "not found"}))
            except Exception as e:
                out = {"ok": False, "error": str(e)}
            self._send(200, json.dumps(jsonable(out)))

    return Handler


# ---------------------------------------------------------------- the page
HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HemoPulse</title>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;700&display=swap" rel="stylesheet">
<style>
  :root { --bg:#030508; --oled:#05070A; --card:#0D1117; --line:rgba(30,41,59,.85);
          --fg:#E2E8F0; --dim:#94A3B8; --cyan:#00F5D4; --pink:#FF007A; --green:#34d399; --amber:#fbbf24; --red:#f87171; }
  * { box-sizing:border-box; }
  [hidden] { display:none !important; }
  html, body { margin:0; min-height:100%; }
  body { background:var(--bg); color:var(--fg); font-family:"Plus Jakarta Sans", -apple-system, "Segoe UI", Roboto, sans-serif;
         display:flex; flex-direction:column; align-items:center; padding:20px 18px 40px; }
  header { width:100%; max-width:900px; display:flex; align-items:center; justify-content:space-between; margin-bottom:18px; }
  .brand { display:flex; align-items:center; gap:12px; }
  .logo { width:42px; height:42px; border-radius:12px; background:#0f172a; border:1px solid #1e293b;
          display:flex; align-items:center; justify-content:center; color:var(--cyan); }
  .title { font-weight:700; font-size:18px; letter-spacing:.02em; color:#fff; display:flex; align-items:center; gap:10px; }
  .chip { font:500 11px "JetBrains Mono", monospace; padding:2px 9px; border-radius:999px; color:var(--cyan);
          background:rgba(0,245,212,.08); border:1px solid rgba(0,245,212,.3); }
  .conn { display:flex; align-items:center; gap:8px; font:500 12px "JetBrains Mono", monospace; padding:6px 12px;
          border-radius:999px; border:1px solid rgba(52,211,153,.3); background:rgba(52,211,153,.08); color:var(--green); }
  .conn.bad { border-color:rgba(248,113,113,.35); background:rgba(248,113,113,.08); color:var(--red); }
  .conn.warn { border-color:rgba(251,191,36,.35); background:rgba(251,191,36,.08); color:var(--amber); }
  .dot { width:8px; height:8px; border-radius:50%; background:currentColor; position:relative; }
  .dot::after { content:""; position:absolute; inset:0; border-radius:50%; background:currentColor; animation:ping 1.6s cubic-bezier(0,0,.2,1) infinite; }
  @keyframes ping { 75%, 100% { transform:scale(2.4); opacity:0; } }

  main { width:100%; max-width:900px; display:flex; flex-direction:column; align-items:center; gap:22px; }
  .screen { width:100%; background:var(--oled); border:1px solid var(--line); border-radius:28px; padding:22px;
            box-shadow: inset 0 0 40px rgba(0,0,0,.9), 0 0 50px rgba(0,245,212,.15); }
  canvas#oled { width:100%; height:auto; display:block; aspect-ratio:2/1; border-radius:14px; background:#000; }

  .actions { display:flex; gap:12px; }
  button { font-family:inherit; cursor:pointer; }
  .go { padding:13px 38px; border:0; border-radius:14px; font-weight:700; font-size:15px; color:#03110f;
        background:var(--cyan); transition:background .15s, transform .15s;
        display:flex; align-items:center; gap:10px; }
  .go:hover:not(:disabled) { background:#5cffe8; }
  .go:active:not(:disabled) { transform:scale(.98); }
  .go:disabled { opacity:.35; cursor:not-allowed; }
  .ghost { padding:13px 30px; border-radius:14px; font-weight:600; font-size:15px; color:var(--fg);
           background:#111827; border:1px solid #334155; }
  .ghost:hover { background:#1e293b; }
  .more { background:none; border:0; color:var(--dim); font:500 12.5px "JetBrains Mono", monospace; padding:6px 12px; }
  .more:hover { color:#fff; }

  #drawer { width:100%; background:var(--card); border:1px solid var(--line); border-radius:20px; padding:18px 20px;
            display:grid; gap:20px; font-size:13px; }
  #drawer[hidden] { display:none; }
  .sec h3 { margin:0 0 10px; font:600 11px "JetBrains Mono", monospace; letter-spacing:.1em; text-transform:uppercase; color:var(--dim); }
  .fields { display:grid; grid-template-columns:2fr 1fr 1fr; gap:10px; }
  label { display:block; font-size:11.5px; color:var(--dim); margin-bottom:4px; }
  input, select { width:100%; padding:9px 10px; border-radius:10px; border:1px solid #1e293b; background:#080c12; color:var(--fg); font:inherit; }
  table { width:100%; border-collapse:collapse; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid #151c28; font-size:12.5px; }
  th { color:var(--dim); font:600 11px "JetBrains Mono", monospace; }
  td.k { color:var(--dim); width:40%; }
  .row { display:flex; gap:8px; align-items:flex-end; margin-top:12px; }
  .row > div { flex:1; }
  .btn2 { padding:9px 14px; border-radius:10px; border:1px solid #334155; background:#111827; color:var(--fg); font-weight:600; font-size:12.5px; }
  .btn2:hover { background:#1e293b; }
  .muted { color:var(--dim); } .warn { color:var(--amber); }
  .fine { color:#64748b; font-size:11.5px; text-align:center; }
  @media (max-width:560px) { .fields { grid-template-columns:1fr 1fr; } .fields > :first-child { grid-column:1 / -1; } }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="2,12 7,12 9.5,5 13,19 15.5,10 17,12 22,12"/></svg></div>
    <div class="title">HemoPulse <span class="chip">ESP32 MAX30102</span></div>
  </div>
  <div class="conn" id="conn"><span class="dot"></span><span id="connText">Connecting</span></div>
</header>

<main>
  <div class="screen"><canvas id="oled" width="1280" height="640"></canvas></div>

  <div class="actions">
    <button class="go" id="btnStart"><svg width="16" height="16" viewBox="0 0 24 24" fill="#03110f"><polygon points="6,4 20,12 6,20"/></svg><span id="startLabel">Start</span></button>
    <button class="ghost" id="btnCancel" hidden>Cancel</button>
  </div>

  <button class="more" id="btnMore">Details &#9662;</button>

  <section id="drawer" hidden>
    <div class="sec">
      <h3>Subject</h3>
      <div class="fields">
        <div><label for="name">Name / ID</label><input id="name" maxlength="40" placeholder="optional"></div>
        <div><label for="age">Age</label><input id="age" type="number" value="21" min="1" max="120"></div>
        <div><label for="gender">Gender</label><select id="gender"><option value="F">Female</option><option value="M">Male</option></select></div>
      </div>
    </div>
    <div class="sec" id="resultSec" hidden><h3>Last result</h3><div id="resultBody"></div></div>
    <div class="sec">
      <h3>Calibration</h3>
      <div id="calStatus" class="muted"></div>
      <div class="row" style="margin-top:10px"><button class="btn2" id="btnCal">Fit from saved references</button><button class="btn2" id="btnClearCal">Clear</button><span id="calMsg" class="muted" style="align-self:center;margin-left:6px"></span></div>
    </div>
    <div class="sec">
      <h3>History</h3>
      <table id="hist"><thead><tr><th>Time</th><th>Name</th><th>HR</th><th>R</th><th>Est. Hb</th><th>Ref. Hb</th><th>Q</th></tr></thead><tbody></tbody></table>
    </div>
    <div class="fine">Experimental prototype. Not a medical device.</div>
  </section>
</main>

<script>
const $ = id => document.getElementById(id);
const cv = $('oled'), ctx = cv.getContext('2d');
const SC = 2, W = 640, H = 320;                       // drawing coordinates are 640x320, canvas is 2x for sharpness
const FG = '#e8f3ff', DIM = '#6f8196', AMBER = '#fbbf24', CYAN = '#00F5D4', PINK = '#FF007A';
const MONO = '"JetBrains Mono", "SF Mono", Menlo, Consolas, "Liberation Mono", monospace';
let S = null, curScale = 1, failCount = 0;

function txt(s, x, y, size, color, align, bold, glow) {
  ctx.save();
  ctx.font = (bold ? 'bold ' : '') + size + 'px ' + MONO;
  ctx.fillStyle = color || FG; ctx.textAlign = align || 'left'; ctx.textBaseline = 'top';
  if (glow) { ctx.shadowColor = glow; ctx.shadowBlur = 18; }
  ctx.fillText(String(s), x, y);
  ctx.restore();
}
function txtW(s, size, bold) {
  ctx.save(); ctx.font = (bold ? 'bold ' : '') + size + 'px ' + MONO;
  const w = ctx.measureText(String(s)).width; ctx.restore(); return w;
}
const fmt = (v, d) => (v === null || v === undefined || Number.isNaN(v)) ? '--' : Number(v).toFixed(d);

function drawWave(y0, y1) {
  const mid = (y0 + y1) / 2, half = (y1 - y0) / 2;
  ctx.strokeStyle = '#121a26'; ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(0, mid); ctx.lineTo(W, mid); ctx.stroke();
  if (!S.finger) { txt('PLACE FINGER ON SENSOR', W / 2, mid - 10, 20, DIM, 'center'); return; }
  const w = S.wave; if (!w.length) return;
  let m = 1; for (const v of w) m = Math.max(m, Math.abs(v));
  curScale += ((half * 0.9) / m - curScale) * 0.08;
  ctx.save(); ctx.strokeStyle = CYAN; ctx.lineWidth = 2.5; ctx.shadowColor = CYAN; ctx.shadowBlur = 10; ctx.beginPath();
  for (let i = 0; i < w.length; i++) {
    const x = i / (w.length - 1) * W, y = mid - w[i] * curScale;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  }
  ctx.stroke(); ctx.restore();
}

function drawBar(frac, label) {
  const x = 14, y = H - 34, w = W - 28, h = 16;
  ctx.strokeStyle = '#334155'; ctx.lineWidth = 2; ctx.strokeRect(x, y, w, h);
  const g = ctx.createLinearGradient(x, 0, x + w, 0); g.addColorStop(0, CYAN); g.addColorStop(1, PINK);
  ctx.fillStyle = g; ctx.fillRect(x + 3, y + 3, Math.max(0, (w - 6) * frac), h - 6);
  txt(label, W / 2, y - 24, 20, DIM, 'center');
}

function drawLive() {
  const L = S.live;
  const okq = L.quality === 'GOOD' || L.quality === 'FAIR';
  const hrTxt = okq && L.hr ? Math.round(L.hr) : '--';
  txt(hrTxt, 16, 8, 74, FG, 'left', true);
  txt('bpm', 16 + txtW(hrTxt, 74, true) + 12, 52, 24, DIM);
  const q = (S.phase === 'IDLE' && !S.finger) ? '' : L.quality;
  txt(q, W - 16, 14, 34, q === 'POOR' ? AMBER : FG, 'right', true);
  txt('R ' + (okq ? fmt(L.r, 3) : '--') + '   PI ' + fmt(L.pi, 1) + '%', 16, 92, 26, FG);
  drawWave(130, H - 60);
}

function drawOled() {
  ctx.setTransform(SC, 0, 0, SC, 0, 0);
  ctx.fillStyle = '#000'; ctx.fillRect(0, 0, W, H);
  if (!S) { txt('CONNECTING...', W / 2, 140, 30, DIM, 'center'); return; }
  if (S.conn !== 'ok') {
    txt('NO SENSOR', W / 2, 90, 54, FG, 'center', true);
    const m = S.conn_msg || ''; txt(m.slice(0, 44), W / 2, 170, 18, DIM, 'center');
    txt(m.slice(44, 88), W / 2, 194, 18, DIM, 'center'); return;
  }
  if (S.stalled) { txt('NO DATA', W / 2, 100, 56, FG, 'center', true);
    txt('press EN on the board / check wires', W / 2, 180, 20, DIM, 'center'); return; }
  const ph = S.phase, R = S.result;
  if (ph === 'RESULT' && R) {
    if (R.ok && R.hb !== null) {
      txt('Hb', 16, 14, 34, DIM, 'left', true);
      txt(fmt(R.hb, 1), W / 2 - 40, 40, 128, '#fff', 'center', true, CYAN);
      txt('g/dL', W - 16, 118, 30, DIM, 'right');
      txt('HR ' + fmt(R.hr, 0) + ' bpm   Q:' + R.quality, W / 2, 196, 26, FG, 'center');
      const tag = R.mode === 'calibrated' ? (R.extrapolated ? 'CALIBRATED - OUTSIDE RANGE' : 'CALIBRATED - EXPERIMENTAL')
                                          : 'UNCALIBRATED DEMO ESTIMATE';
      txt(tag, W / 2, 246, 22, AMBER, 'center', true);
      txt('not a medical measurement', W / 2, 278, 18, DIM, 'center');
    } else if (R.ok) {
      txt('R ' + fmt(R.r_ratio, 3), W / 2, 70, 80, FG, 'center', true);
      txt('HR ' + fmt(R.hr, 0) + ' bpm   Q:' + R.quality, W / 2, 190, 26, FG, 'center');
      txt('no Hb model/calibration available', W / 2, 240, 20, AMBER, 'center');
    } else {
      txt('RETRY', W / 2, 30, 88, FG, 'center', true);
      (R.reasons || []).slice(0, 3).forEach((r, i) => txt(r.slice(0, 46), W / 2, 150 + i * 30, 20, DIM, 'center'));
    }
    return;
  }
  if (ph === 'ANALYZING') { txt('ANALYSING...', W / 2, 130, 48, FG, 'center', true); return; }
  drawLive();
  if (ph === 'WAITING') {
    txt((S.message || 'Place finger on sensor').slice(0, 40), W / 2, H - 56, 22, FG, 'center');
  } else if (ph === 'SETTLING') {
    drawBar(S.progress, 'HOLD STILL...');
  } else if (ph === 'RECORDING') {
    const el = S.progress * S.duration;
    drawBar(S.progress, 'REC ' + el.toFixed(0) + ' / ' + S.duration.toFixed(0) + ' s');
  } else {
    txt('press START', W / 2, H - 52, 22, DIM, 'center');
  }
}

function renderResult() {
  const R = S.result, box = $('resultBody'), sec = $('resultSec');
  sec.hidden = !R; box.innerHTML = '';
  if (!R) return;
  const mk = (tag, text, cls) => { const e = document.createElement(tag); if (text !== undefined) e.textContent = text; if (cls) e.className = cls; return e; };
  if (!R.ok) (R.reasons || []).forEach(r => box.appendChild(mk('div', '\u2022 ' + r, 'warn')));
  else if (R.label) box.appendChild(mk('div', R.label + (R.extrapolated ? ' R is outside the calibrated range.' : ''), 'muted'));
  const t = mk('table'); box.appendChild(t);
  [['Heart rate', fmt(R.hr, 0) + ' bpm'], ['R ratio', fmt(R.r_ratio, 3)], ['Quality', R.quality || '--'],
   ['Usable beats', R.n_valid ?? '--'], ['Sampling', fmt(R.fs, 1) + ' Hz'], ['Recording', R.file || '--']]
    .forEach(([k, v]) => { const tr = mk('tr'); tr.appendChild(mk('td', k, 'k')); tr.appendChild(mk('td', String(v))); t.appendChild(tr); });
  if (R.id !== null && R.id !== undefined) {
    const wrap = mk('div', undefined, 'row');
    const d = mk('div'); d.appendChild(mk('label', 'Reference Hb (g/dL) from a blood test'));
    const inp = mk('input'); inp.type = 'number'; inp.step = '0.1'; inp.min = '3'; inp.max = '25';
    inp.value = (R.ref_hb === null || R.ref_hb === undefined) ? '' : R.ref_hb; d.appendChild(inp); wrap.appendChild(d);
    const b = mk('button', 'Save', 'btn2'); b.onclick = async () => {
      const r = await post('/api/ref', { id: R.id, ref_hb: inp.value });
      $('calMsg').textContent = r.ok ? 'Reference saved.' : (r.error || 'Could not save.'); };
    wrap.appendChild(b); box.appendChild(wrap);
  }
}

function renderHistory() {
  const tb = document.querySelector('#hist tbody'); tb.innerHTML = '';
  (S.history || []).forEach(r => {
    const tr = document.createElement('tr');
    [(r.timestamp || '').slice(5, 16), r.name || '-', r.hr_bpm || '--', r.r_ratio ? Number(r.r_ratio).toFixed(3) : '--',
     r.est_hb || '--', r.ref_hb || '', r.quality || ''].forEach(v => { const td = document.createElement('td'); td.textContent = v; tr.appendChild(td); });
    tb.appendChild(tr);
  });
}

function renderCal() {
  const c = S.calibration, el = $('calStatus');
  if (!c) { el.textContent = 'Not calibrated (using the public-data model).'; return; }
  el.textContent = 'Hb = ' + c.a.toFixed(2) + ' + ' + c.b.toFixed(2) + ' x R  |  n = ' + c.n + '  |  r = ' + c.r.toFixed(2) +
    (c.loo_mae !== null ? '  |  LOO error ' + c.loo_mae.toFixed(2) + ' g/dL' : '');
  if (c.warnings && c.warnings.length) { const w = document.createElement('div'); w.className = 'warn';
    w.textContent = 'Caution: ' + c.warnings.join('; ') + '.'; el.appendChild(w); }
}

function render() {
  drawOled();
  if (!S) return;
  const cn = $('conn');
  cn.className = 'conn' + (S.conn !== 'ok' ? ' bad' : (S.stalled ? ' warn' : ''));
  $('connText').textContent = S.conn !== 'ok' ? 'No sensor' : (S.stalled ? 'No data' : 'Connected');
  cn.title = S.conn_msg || '';
  const busy = ['WAITING', 'SETTLING', 'RECORDING', 'ANALYZING'].includes(S.phase);
  $('btnStart').hidden = busy; $('btnCancel').hidden = !busy;
  $('btnStart').disabled = S.conn !== 'ok';
  $('startLabel').textContent = S.phase === 'RESULT' ? 'New measurement' : 'Start';
  renderHistory(); renderCal();
  const sig = JSON.stringify(S.result) + S.phase;
  if (sig !== render.lastSig) { render.lastSig = sig; renderResult(); }
}

async function post(url, body) {
  try { const r = await fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body || {}) });
        return await r.json(); } catch (e) { return { ok: false, error: String(e) }; }
}

$('btnStart').onclick = () => post('/api/start', { name: $('name').value, age: $('age').value, gender: $('gender').value });
$('btnCancel').onclick = () => post('/api/reset');
$('btnMore').onclick = () => { const d = $('drawer'); d.hidden = !d.hidden; $('btnMore').innerHTML = d.hidden ? 'Details &#9662;' : 'Hide details &#9652;'; };
$('btnCal').onclick = async () => { const r = await post('/api/calibrate');
  $('calMsg').textContent = r.ok ? 'Fitted from ' + r.calibration.n + ' measurements.' : (r.error || 'Could not fit.'); };
$('btnClearCal').onclick = async () => { await post('/api/clear_calibration'); $('calMsg').textContent = 'Cleared.'; };

async function tick() {
  try {
    const r = await fetch('/state', { cache: 'no-store' });
    S = await r.json(); failCount = 0; render();
  } catch (e) {
    failCount++;
    if (failCount > 5) { S = null; drawOled(); txt('DASHBOARD SERVER STOPPED', W / 2, 140, 26, AMBER, 'center'); }
  }
}
setInterval(tick, 100); tick();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Live PPG dashboard with Hb estimate")
    ap.add_argument("--port", help="serial port (default: auto-detect)")
    ap.add_argument("--duration", type=float, default=30.0, help="seconds of clean recording, minimum 15 (default 30)")
    ap.add_argument("--http-port", type=int, default=8000)
    ap.add_argument("--demo", action="store_true", help="simulate the sensor (no hardware)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    if args.duration < 15:
        ap.error("--duration must be at least 15 seconds (too few heartbeats for a reliable R ratio)")

    app = App(args.duration)
    threading.Thread(target=app.live_loop, daemon=True).start()
    if args.demo:
        threading.Thread(target=demo_loop, args=(app,), daemon=True).start()
    else:
        threading.Thread(target=serial_loop, args=(app, args.port), daemon=True).start()

    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.http_port), make_handler(app))
    except OSError as e:
        print(f"Cannot start the dashboard on port {args.http_port}: {e}")
        print("Another copy may be running. Close it or use --http-port 8001.")
        sys.exit(1)
    url = f"http://127.0.0.1:{args.http_port}"
    print("=" * 60)
    print("  PPG Hb dashboard")
    print(f"  Open: {url}")
    print(f"  Mode: {'DEMO (simulated sensor)' if args.demo else 'real sensor'}   recording length: {args.duration:.0f} s")
    print(f"  Hb estimate: " + ("calibration.json" if app.calibration else
                                (f"{app.model_name} (UNCALIBRATED)" if app.model else "none available")))
    print("  Press Ctrl+C to stop.")
    print("=" * 60)
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
        server.shutdown()


if __name__ == "__main__":
    main()
