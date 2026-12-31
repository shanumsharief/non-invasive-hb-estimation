"""16-feature PPG extraction matching the project report.

Groups (4 each): optical ratios, perfusion/amplitude, morphology, FFT spectral.
Requires a real waveform: at 50 Hz, use >= 10 s (500 samples) minimum,
30 s preferred. The public Abuzairi dataset has 12 samples/subject and
CANNOT support these features -- see train_fused.py for how that is handled.
"""
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

FEATURE_NAMES = [
    # optical absorption ratios
    "r_ratio_mean", "r_ratio_std", "red_ac_dc", "ir_ac_dc",
    # perfusion & amplitude
    "perfusion_red", "perfusion_ir", "ac_red_ptp", "ac_ir_ptp",
    # time-domain morphology
    "ibi_mean_s", "hr_bpm", "ir_skew", "ir_kurtosis",
    # frequency-domain FFT
    "fft_peak_hz", "fft_peak_log_power", "fft_harmonic_ratio", "fft_spectral_entropy",
]

def bandpass(x, fs, lo=0.5, hi=4.0, order=4):
    nyq = fs / 2.0
    b, a = butter(order, [lo / nyq, min(hi, 0.9 * nyq) / nyq], btype="band")
    return filtfilt(b, a, np.asarray(x, float))

def fft_features(x_f, fs, hr_bpm=None):
    """Hann-windowed rFFT descriptors within the cardiac band 0.5-4 Hz."""
    n = len(x_f)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft(x_f * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    band = (freqs >= 0.5) & (freqs <= 4.0)
    f_b, s_b = freqs[band], spec[band]
    if len(s_b) == 0 or s_b.sum() <= 0:
        return dict(fft_peak_hz=np.nan, fft_peak_log_power=np.nan,
                    fft_harmonic_ratio=np.nan, fft_spectral_entropy=np.nan)
    k = int(np.argmax(s_b))
    f_peak = float(f_b[k])
    # Subharmonic guard: FFT sometimes locks onto every-other-beat energy
    # (~HR/2). If peak-detection HR says the true rate is near 2*f_peak and
    # there is real power at 2*f_peak, prefer the harmonic.
    if hr_bpm and np.isfinite(hr_bpm):
        fft_bpm = f_peak * 60
        if fft_bpm < 0.65 * hr_bpm:
            harm_band = np.abs(f_b - 2 * f_peak) <= (freqs[1] - freqs[0]) * 2
            if harm_band.any() and s_b[harm_band].max() > 0.30 * s_b[k]:
                k = int(np.where(harm_band)[0][np.argmax(s_b[harm_band])])
                f_peak = float(f_b[k])
    # power near 2nd harmonic (2*f_peak) relative to fundamental
    harm = s_b[np.abs(f_b - 2 * f_peak) <= (freqs[1] - freqs[0])]
    harmonic_ratio = float(harm.max() / s_b[k]) if len(harm) and s_b[k] > 0 else 0.0
    p = s_b / s_b.sum()
    entropy = float(-np.sum(p * np.log(p + 1e-12)) / np.log(len(p)))  # normalised 0-1
    return dict(fft_peak_hz=f_peak, fft_peak_log_power=float(np.log10(s_b[k] + 1e-12)),
                fft_harmonic_ratio=harmonic_ratio, fft_spectral_entropy=entropy)

def extract16(red, ir, fs=50.0):
    red = np.asarray(red, float); ir = np.asarray(ir, float)
    if len(ir) < int(9.5 * fs):
        raise ValueError(
            f"Need >=10 s waveform for FFT/morphology features; got {len(ir)} samples "
            f"({len(ir)/fs:.1f} s). Summary-only data cannot support this pipeline.")
    red_f, ir_f = bandpass(red, fs), bandpass(ir, fs)
    dc_r, dc_i = red.mean(), ir.mean()

    # per-beat AC/DC -> R ratio distribution
    peaks, _ = find_peaks(ir_f, distance=max(1, int(0.4 * fs)),
                          prominence=0.35 * (np.percentile(ir_f, 95) - np.percentile(ir_f, 5)))
    r_ratios, ibis = [], []
    for a, b in zip(peaks[:-1], peaks[1:]):
        seg_r, seg_i = red_f[a:b+1], ir_f[a:b+1]
        if len(seg_i) < 3: continue
        ac_r, ac_i = np.ptp(seg_r), np.ptp(seg_i)
        if ac_i > 0 and dc_i > 0 and dc_r > 0:
            r_ratios.append((ac_r / dc_r) / (ac_i / dc_i))
        ibis.append((b - a) / fs)
    ibis = np.array([v for v in ibis if 0.4 <= v <= 1.5])
    r_ratios = np.array(r_ratios) if r_ratios else np.array([np.nan])

    ac_r_ptp, ac_i_ptp = float(np.ptp(red_f)), float(np.ptp(ir_f))
    feats = {
        "r_ratio_mean": float(np.nanmedian(r_ratios)),
        "r_ratio_std": float(np.nanstd(r_ratios)),
        "red_ac_dc": ac_r_ptp / dc_r if dc_r else np.nan,
        "ir_ac_dc": ac_i_ptp / dc_i if dc_i else np.nan,
        "perfusion_red": 100 * ac_r_ptp / dc_r if dc_r else np.nan,
        "perfusion_ir": 100 * ac_i_ptp / dc_i if dc_i else np.nan,
        "ac_red_ptp": ac_r_ptp,
        "ac_ir_ptp": ac_i_ptp,
        "ibi_mean_s": float(np.median(ibis)) if len(ibis) else np.nan,
        "hr_bpm": float(60 / np.median(ibis)) if len(ibis) else np.nan,
        "ir_skew": float(pd.Series(ir).skew()),
        "ir_kurtosis": float(pd.Series(ir).kurt()),
    }
    feats.update(fft_features(ir_f, fs, hr_bpm=feats["hr_bpm"]))
    return {k: feats[k] for k in FEATURE_NAMES}
