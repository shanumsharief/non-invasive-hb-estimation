"""
ppg_features.py -- shared PPG analysis (used by hb_dashboard.py, reusable elsewhere)

analyze(red, ir, fs)          -> heart rate, R ratio, perfusion index, quality verdict
legacy_features(red, ir, fs)  -> the 23 features phase2_ml_v2.py trained on (for the saved model)

The quality thresholds in QC are rules of thumb chosen for a fingertip MAX30102 at ~50 Hz.
They are NOT clinically validated; adjust them if they reject good recordings.
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

FS_NOMINAL = 50.0

QC = dict(
    ibi_min=0.40,            # s   (150 bpm)
    ibi_max=1.50,            # s   (40 bpm)
    min_valid_beats=8,       # fewer usable beats than this = POOR
    min_pi=0.20,             # %   perfusion index below this = POOR
    min_valid_frac=0.50,     # fraction of beats usable below this = POOR
    max_ibi_cv_poor=0.30,    # beat-to-beat variation above this = POOR (motion)
    ibi_cv_fair=0.15,        # above this = FAIR
    valid_frac_fair=0.75,    # below this = FAIR
    saturation=255000,       # 18-bit ADC clips at 262143
)


def bandpass(x, fs, lo=0.5, hi=4.0, order=4):
    x = np.asarray(x, float)
    nyq = fs / 2.0
    hi = min(hi, 0.9 * nyq)
    b, a = butter(order, [lo / nyq, hi / nyq], btype="band")
    if len(x) <= 3 * max(len(a), len(b)):
        return x - x.mean()
    return filtfilt(b, a, x)


def _div(a, b):
    return a / b if b != 0 else np.nan


def legacy_features(red, ir, fs=FS_NOMINAL):
    """Same definitions as extract_features() in phase2_ml_v2.py (AC = max-min of filtered)."""
    red = np.asarray(red, float)
    ir = np.asarray(ir, float)
    red_f, ir_f = bandpass(red, fs), bandpass(ir, fs)
    dc_red, dc_ir = red.mean(), ir.mean()
    ac_red, ac_ir = np.ptp(red_f), np.ptp(ir_f)
    skew = lambda x: float(pd.Series(x).skew()) if len(x) > 2 else 0.0
    kurt = lambda x: float(pd.Series(x).kurt()) if len(x) > 3 else 0.0
    return {
        "dc_red": dc_red, "dc_ir": dc_ir,
        "ac_red": ac_red, "ac_ir": ac_ir,
        "r_ratio": _div(_div(ac_red, dc_red), _div(ac_ir, dc_ir)),
        "red_mean": red.mean(), "red_std": red.std(),
        "red_min": red.min(), "red_max": red.max(), "red_range": np.ptp(red),
        "red_skew": skew(red), "red_kurt": kurt(red),
        "ir_mean": ir.mean(), "ir_std": ir.std(),
        "ir_min": ir.min(), "ir_max": ir.max(), "ir_range": np.ptp(ir),
        "ir_skew": skew(ir), "ir_kurt": kurt(ir),
        "red_ir_ratio": _div(dc_red, dc_ir),
        "ac_ratio": _div(ac_red, ac_ir),
        "perfusion_red": _div(ac_red, dc_red) * 100,
        "perfusion_ir": _div(ac_ir, dc_ir) * 100,
    }


def analyze(red, ir, fs=None):
    """
    Per-beat analysis. AC is the peak-to-peak of each heartbeat (median over beats), which is far
    less sensitive to one motion artifact than max-min over the whole recording.

    Returns a dict: ok, quality (GOOD/FAIR/POOR), reasons, hr, r_ratio, pi, n_beats, n_valid,
    ibi_cv, fs, saturated.
    """
    q = QC
    red = np.asarray(red, float)
    ir = np.asarray(ir, float)
    fs = float(fs) if fs else FS_NOMINAL
    out = {"ok": False, "quality": "POOR", "reasons": [], "hr": None, "r_ratio": None,
           "pi": None, "n_beats": 0, "n_valid": 0, "ibi_cv": None, "fs": fs, "saturated": False}
    reasons = out["reasons"]

    if len(ir) < int(3 * fs):
        reasons.append("recording too short")
        return out
    if max(ir.max(), red.max()) >= q["saturation"]:
        out["saturated"] = True
        reasons.append("sensor saturated: press lighter or lower the LED brightness")

    red_f, ir_f = bandpass(red, fs), bandpass(ir, fs)
    p5, p95 = np.percentile(ir_f, [5, 95])
    span = p95 - p5
    if not span > 0:
        reasons.append("no pulse detected")
        return out

    peaks, _ = find_peaks(ir_f, distance=max(1, int(q["ibi_min"] * fs)), prominence=0.35 * span)
    out["n_beats"] = max(0, len(peaks) - 1)
    if len(peaks) < 3:
        reasons.append("no clear pulse detected")
        return out

    ibis, pp_i, pp_r, dc_i, dc_r = [], [], [], [], []
    for k in range(len(peaks) - 1):
        a, b = peaks[k], peaks[k + 1] + 1
        ibis.append((peaks[k + 1] - peaks[k]) / fs)
        pp_i.append(np.ptp(ir_f[a:b]))
        pp_r.append(np.ptp(red_f[a:b]))
        dc_i.append(ir[a:b].mean())
        dc_r.append(red[a:b].mean())
    ibis, pp_i, pp_r, dc_i, dc_r = map(np.array, (ibis, pp_i, pp_r, dc_i, dc_r))

    good = (ibis >= q["ibi_min"]) & (ibis <= q["ibi_max"])
    if good.any():
        med_pp = np.median(pp_i[good])
        good &= (pp_i >= 0.5 * med_pp) & (pp_i <= 2.0 * med_pp)
    n_valid = int(good.sum())
    out["n_valid"] = n_valid
    frac = n_valid / len(ibis)
    if n_valid < 2:
        reasons.append(f"only {n_valid} usable beats")
        return out

    ibi_cv = float(ibis[good].std() / ibis[good].mean())
    pi = float(np.median(pp_i[good] / dc_i[good]) * 100.0)
    out["ibi_cv"] = ibi_cv
    out["pi"] = pi
    out["hr"] = float(60.0 / np.median(ibis[good]))
    out["r_ratio"] = float(np.median((pp_r[good] / dc_r[good]) / (pp_i[good] / dc_i[good])))

    poor = out["saturated"]
    if n_valid < q["min_valid_beats"]:
        poor = True
        reasons.append(f"only {n_valid} usable beats")
    if pi < q["min_pi"]:
        poor = True
        reasons.append("pulse too weak (perfusion index below 0.2%)")
    if frac < q["min_valid_frac"]:
        poor = True
        reasons.append("many irregular or noisy beats")
    if ibi_cv > q["max_ibi_cv_poor"]:
        poor = True
        reasons.append("heartbeat timing too irregular (finger moved?)")
    fair = (ibi_cv > q["ibi_cv_fair"]) or (frac < q["valid_frac_fair"]) or not (45 <= fs <= 55)
    out["quality"] = "POOR" if poor else ("FAIR" if fair else "GOOD")
    out["ok"] = not poor
    return out
