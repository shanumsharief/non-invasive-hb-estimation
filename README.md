# Non-invasive haemoglobin estimation from PPG signals

Estimating haemoglobin (Hb) without drawing blood, using a dual-wavelength
photoplethysmography (PPG) prototype built on an ESP32 and a MAX30102 sensor.

> **Status:** experimental research prototype. Estimates are uncalibrated and
> not clinically validated; this is not a medical device.

![ESP32 + MAX30102 prototype](results/prototype.jpg)
*The prototype: ESP32 streaming red/IR PPG from a MAX30102 fingertip sensor.*

## What I built

I led a small team through both phases of this project, end to end:

1. **Hardware + signal acquisition** — ESP32 + MAX30102 fingertip sensor
   streaming red/IR PPG at 50 Hz, with on-device DSP
   (`firmware/ppg_display/ppg_dsp.h`): DC tracking, high-pass filtering,
   peak detection, heart-rate and ratio-of-ratios (R) estimation, and
   signal-quality checks, all dependency-free on the microcontroller.

2. **Signal processing** — a 16-feature waveform pipeline
   (`ml/features16.py`): optical ratios, perfusion/amplitude, pulse
   morphology, and Hann-windowed FFT descriptors (peak frequency, harmonic
   ratio, spectral entropy), with a subharmonic guard for FFT peak locking.
   Checked on 49 recordings from our own prototype: on sessions the
   quality gate marked GOOD, FFT peak frequency agreed with peak-detection
   heart rate within 5 BPM in **95% of sessions** (median difference
   1.3 BPM) — a consistency check between two estimators on real device
   signal, with the subharmonic guard using peak-detection HR to reject
   every-other-beat locks.

3. **Machine learning + live dashboard** — ensemble regression
   (Random Forest / Gradient Boosting / XGBoost) trained on raw per-subject
   waveforms from a public MAX30102 dataset, plus a live dashboard
   ("HemoPulse") that guides a recording session — finger detection →
   settling → recording → quality check → estimate — and refuses to report
   a value when signal quality is poor.

## Pipeline

```
MAX30102 (red + IR, 50 Hz)
  → ESP32 firmware (streaming + on-device DSP)
  → bandpass filter (0.5–4 Hz, Butterworth)
  → per-beat analysis: heart rate, perfusion index, R ratio, quality verdict
  → 16 waveform features (optical, perfusion, morphology, FFT)
  → XGBoost / Random Forest regression (+ age, gender)
  → Hb estimate (g/dL), gated by signal quality
```

The same feature extractor runs on training waveforms and on live device
signal, keeping train/serve feature definitions identical by construction.
Remaining domain shift is physical, not definitional: public training
waveforms are 25 Hz / 10 s, the prototype streams 50 Hz / 30 s, and finger
pressure and perfusion vary — which is why estimates are labelled
uncalibrated until per-device calibration against reference Hb.

## Data

- **Public dataset:** Abuzairi et al., *Hemoglobin Photoplethysmography
  Dataset* (Mendeley Data, DOI 10.17632/xdrwrh9zbk.2) — 68 subjects,
  MAX30102 red/IR waveforms (10 s, 25 Hz) with reference Hb, age, gender.
  We train on the **raw per-subject waveforms**, not the averaged summary
  file. See `data/README.md`.
- **Our device recordings:** 49 sessions from the prototype, used to
  validate the signal-processing pipeline; 3 volunteers with lab Hb values
  held out of training as an external sanity check for the earlier
  summary-feature model (MAE 0.45 g/dL, n=3 — indicative only, and not a
  validation of the waveform model above). Raw personal recordings are
  not published.

## Evaluation — done honestly

Repeated shuffled 5-fold cross-validation (10 repeats), mean ± SD, with
mean-only and demographics-only baselines and a PPG-only ablation, so the
contribution of the optical signal is measured rather than assumed.

**Waveform-feature model (68 subjects):**

| Model | Features | MAE (g/dL) | RMSE | R² |
| --- | --- | --- | --- | --- |
| XGBoost | PPG waveform + demographics | **1.19 ± 0.05** | 1.51 | +0.28 |
| Random Forest | PPG waveform + demographics | 1.20 ± 0.04 | 1.51 | +0.28 |
| Random Forest | Demographics only | 1.24 ± 0.06 | 1.59 | +0.20 |
| Random Forest | PPG waveform only | 1.46 ± 0.03 | 1.86 | −0.09 |
| Mean baseline | — | 1.42 | — | — |

Bland–Altman (best fused model): bias −0.07 g/dL, 95% limits of agreement
[−3.24, +3.10] g/dL.

**What the numbers say.** Waveform features improve on demographics alone,
and PPG-only performance improved substantially over summary-statistic
features (MAE 1.68 → 1.46) once real waveforms replaced averaged data —
but two-wavelength PPG at this dataset scale (68 subjects, 10 s recordings)
does not yet support a standalone Hb claim. We report the ablation rather
than a flattering single split, because knowing exactly where the signal
stops is what makes the next iteration designable: more subjects, longer
recordings, per-device calibration, and additional wavelengths.

## Paper

A paper on this work was accepted at **ICSCNA 2026** (major revision);
reviewers asked for stronger validation and dataset detail, which the
waveform-level training and evaluation above directly address.

## Limitations

- Small public dataset (68 subjects); metrics will move with more data.
- Live model is **uncalibrated** for our device; per-device calibration
  against reference Hb values is future work.
- No clinical validation. Estimates are a proof of concept, not a
  measurement.
- Signal quality (finger pressure, motion, perfusion) strongly affects
  results; the dashboard therefore gates estimates on quality checks.

## Repository layout

```
firmware/    ESP32 sketches + on-device DSP header
ml/          feature extraction, training, honest evaluation
dashboard/   live recording dashboard (stands in for an OLED)
data/        dataset documentation (no raw personal recordings)
results/     evaluation figures
```

## Running it

```
pip install -r requirements.txt
python3 ml/extract_public_raw.py    # 16 features from raw public waveforms
python3 ml/train_waveform.py        # CV evaluation + final model
python3 dashboard/hb_dashboard.py --demo   # simulated sensor, no hardware
python3 dashboard/hb_dashboard.py          # real sensor over serial
```
   (`ml/features16.py`): optical ratios, perfusion/amplitude, pulse
   morphology, and Hann-windowed FFT descriptors (peak frequency, harmonic
   ratio, spectral entropy), with a subharmonic guard for FFT peak locking.
   Checked on 49 recordings from our own prototype: on sessions the
   quality gate marked GOOD, FFT peak frequency agreed with peak-detection
   heart rate within 5 BPM in **95% of sessions** (median difference
   1.3 BPM) — a consistency check between two estimators on real device
   signal, with the subharmonic guard using peak-detection HR to reject
   every-other-beat locks.

3. **Machine learning + live dashboard** — ensemble regression
   (Random Forest / Gradient Boosting / XGBoost) trained on raw per-subject
   waveforms from a public MAX30102 dataset, plus a live dashboard
   ("HemoPulse") that guides a recording session — finger detection →
   settling → recording → quality check → estimate — and refuses to report
   a value when signal quality is poor.

## Pipeline

```
MAX30102 (red + IR, 50 Hz)
  → ESP32 firmware (streaming + on-device DSP)
  → bandpass filter (0.5–4 Hz, Butterworth)
  → per-beat analysis: heart rate, perfusion index, R ratio, quality verdict
  → 16 waveform features (optical, perfusion, morphology, FFT)
  → XGBoost / Random Forest regression (+ age, gender)
  → Hb estimate (g/dL), gated by signal quality
```

The same feature extractor runs on training waveforms and on live device
signal, keeping train/serve feature definitions identical by construction.
Remaining domain shift is physical, not definitional: public training
waveforms are 25 Hz / 10 s, the prototype streams 50 Hz / 30 s, and finger
pressure and perfusion vary — which is why estimates are labelled
uncalibrated until per-device calibration against reference Hb.

## Data

- **Public dataset:** Abuzairi et al., *Hemoglobin Photoplethysmography
  Dataset* (Mendeley Data, DOI 10.17632/xdrwrh9zbk.2) — 68 subjects,
  MAX30102 red/IR waveforms (10 s, 25 Hz) with reference Hb, age, gender.
  We train on the **raw per-subject waveforms**, not the averaged summary
  file. See `data/README.md`.
- **Our device recordings:** 49 sessions from the prototype, used to
  validate the signal-processing pipeline; 3 volunteers with lab Hb values
  held out of training as an external sanity check for the earlier
  summary-feature model (MAE 0.45 g/dL, n=3 — indicative only, and not a
  validation of the waveform model above). Raw personal recordings are
  not published.

## Evaluation 

Repeated shuffled 5-fold cross-validation (10 repeats), mean ± SD, with
mean-only and demographics-only baselines and a PPG-only ablation, so the
contribution of the optical signal is measured rather than assumed.

**Waveform-feature model (68 subjects):**

| Model | Features | MAE (g/dL) | RMSE | R² |
| --- | --- | --- | --- | --- |
| XGBoost | PPG waveform + demographics | **1.19 ± 0.05** | 1.51 | +0.28 |
| Random Forest | PPG waveform + demographics | 1.20 ± 0.04 | 1.51 | +0.28 |
| Random Forest | Demographics only | 1.24 ± 0.06 | 1.59 | +0.20 |
| Random Forest | PPG waveform only | 1.46 ± 0.03 | 1.86 | −0.09 |
| Mean baseline | — | 1.42 | — | — |

Bland–Altman (best fused model): bias −0.07 g/dL, 95% limits of agreement
[−3.24, +3.10] g/dL.

**What the numbers say.** Waveform features improve on demographics alone,
and PPG-only performance improved substantially over summary-statistic
features (MAE 1.68 → 1.46) once real waveforms replaced averaged data —
but two-wavelength PPG at this dataset scale (68 subjects, 10 s recordings)
does not yet support a standalone Hb claim. We report the ablation rather
than a flattering single split, because knowing exactly where the signal
stops is what makes the next iteration designable: more subjects, longer
recordings, per-device calibration, and additional wavelengths.

## Paper

A paper on this work was accepted at **ICSCNA 2026** (major revision);
reviewers asked for stronger validation and dataset detail, which the
waveform-level training and evaluation above directly address.

## Limitations

- Small public dataset (68 subjects); metrics will move with more data.
- Live model is **uncalibrated** for our device; per-device calibration
  against reference Hb values is future work.
- No clinical validation. Estimates are a proof of concept, not a
  measurement.
- Signal quality (finger pressure, motion, perfusion) strongly affects
  results; the dashboard therefore gates estimates on quality checks.

## Repository layout

```
firmware/    ESP32 sketches + on-device DSP header
ml/          feature extraction, training, honest evaluation
dashboard/   live recording dashboard (stands in for an OLED)
data/        dataset documentation (no raw personal recordings)
results/     evaluation figures
```

## Running it

```
pip install -r requirements.txt
python3 ml/extract_public_raw.py    # 16 features from raw public waveforms
python3 ml/train_waveform.py        # CV evaluation + final model
python3 dashboard/hb_dashboard.py --demo   # simulated sensor, no hardware
python3 dashboard/hb_dashboard.py          # real sensor over serial
```
