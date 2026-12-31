# Non-invasive haemoglobin estimation from PPG signals

Estimating haemoglobin (Hb) without drawing blood, using a dual-wavelength
photoplethysmography (PPG) prototype built on an ESP32 and a MAX30102 sensor.

> **Status:** experimental research prototype. This is not a medical device and
> its estimates are not clinically validated.

## What I built

I led a small team through both phases of this project:

1. **Hardware + signal acquisition** — ESP32 + MAX30102 fingertip sensor
   streaming red/IR PPG at 50 Hz, with on-device DSP (`firmware/ppg_display/ppg_dsp.h`):
   DC tracking, high-pass filtering, peak detection, heart-rate and
   ratio-of-ratios (R) estimation, and signal-quality checks.
2. **Machine learning + dashboard** — feature extraction and ensemble
   regression models, plus a live dashboard that guides a recording session
   (finger detection → settling → recording → quality check → estimate) and
   refuses to report a value when signal quality is poor.

## Pipeline

```
MAX30102 (red + IR, 50 Hz)
  → ESP32 firmware (streaming + on-device DSP)
  → bandpass filter (0.5–4 Hz, Butterworth)
  → per-beat analysis: heart rate, perfusion index, R ratio, quality verdict
  → 23 PPG features (AC/DC, R ratio, perfusion, distribution statistics)
  → XGBoost / Random Forest / Gradient Boosting regression
  → Hb estimate (g/dL), gated by signal quality
```

## Data

- **Public dataset:** PPG recordings with reference Hb values (see
  `data/README.md` for source). Subjects are reconstructed by grouping rows;
  one feature vector per subject.
- **Volunteer recordings:** a small number of recordings from our own device,
  kept **out of training** and used only as an external sanity check.
  Raw volunteer recordings are not published in this repository.

## Evaluation — done honestly

The evaluation script (`ml/train_evaluate.py`) was written to avoid fooling
ourselves:

- Repeated shuffled 5-fold cross-validation (10 repeats), reported as
  mean ± SD
- Baselines: mean-only predictor and demographics-only (age + gender)
- Ablation: PPG-only vs PPG + demographics, to check what the model
  actually uses
- R-ratio/Hb correlation check before modelling
- Bland–Altman analysis with 95% limits of agreement
- Volunteers held out as an external test set

**Results (68 public subjects, repeated 5-fold CV ×10):**

| Model | Features | MAE (g/dL) | RMSE | R² | \|err\| ≤ 1 |
|---|---|---|---|---|---|
| Random Forest | PPG + demographics | 1.19 ± 0.06 | 1.59 | +0.20 | 55% |
| XGBoost | PPG + demographics | 1.20 ± 0.06 | 1.58 | +0.21 | 54% |
| Random Forest | Demographics only | 1.26 ± 0.04 | 1.61 | +0.18 | 49% |
| Mean baseline | — | 1.46 ± 0.02 | 1.82 | −0.04 | 41% |
| XGBoost | PPG only | 1.68 ± 0.07 | 2.02 | −0.30 | 33% |

Bland–Altman: XGBoost PPG-only bias −0.16, 95% limits of agreement
[−4.35, +4.03] g/dL; fused Random Forest bias −0.09, LoA [−3.45, +3.27] g/dL.
The fused Random Forest is the model served by the dashboard.
External check on 3 volunteers with lab Hb values (held out of training):
MAE 0.45 g/dL — a sanity check only (n=3, mean baseline 0.43).

**FFT feature validation on device data:** the 16-feature pipeline
(optical ratios, perfusion, morphology, Hann-windowed FFT descriptors)
was validated on 49 recordings from our own prototype. On sessions the
dashboard quality gate marked GOOD, FFT peak frequency agreed with
peak-detection heart rate within 5 BPM in 95% of sessions
(median difference 1.3 BPM). FFT features cannot be trained on the
public dataset (12 samples/subject, no waveform), so they are validated
as signal processing, not yet as Hb predictors.

**The honest finding:** PPG-only models perform *worse* than predicting the
mean, and no PPG feature correlates meaningfully with Hb in this dataset
(R ratio: Pearson r = −0.03, p = 0.83). The likely cause is in the data
itself: each public subject has only **12 samples** — far too few to contain
a usable pulse waveform, so AC/R-ratio/perfusion features cannot be computed
meaningfully from it. Most of the apparent predictive signal comes from
demographics, not the PPG signal. We report this rather than a flattering
single-split number, because identifying that the public dataset cannot
support the claim *is* a result — and it motivates collecting properly
sampled, reference-labelled recordings with our own device.

## Limitations

- Small public dataset; subject count limits how far the metrics generalise.
- The live model is trained on public data and is **uncalibrated** for our
  device; per-device calibration against reference Hb values is future work.
- No clinical validation. Estimates are a proof of concept, not a measurement.
- Signal quality (finger pressure, motion, perfusion) strongly affects results;
  the dashboard therefore gates estimates on quality checks.

## Paper

A paper on this work was accepted at **ICSCNA 2026** (major revision), with
reviewers asking for stronger clinical validation and dataset detail — the
evaluation approach above is part of addressing that.

## Repository layout

```
firmware/    ESP32 sketches + on-device DSP header
ml/          feature extraction, training and honest evaluation
dashboard/   live recording dashboard (stands in for an OLED)
data/        dataset documentation (no raw personal recordings)
results/     evaluation figures
docs/        architecture notes
```

## Running it

```bash
pip install -r requirements.txt
python3 dashboard/hb_dashboard.py --demo   # simulated sensor, no hardware
python3 dashboard/hb_dashboard.py          # real sensor over serial
```
