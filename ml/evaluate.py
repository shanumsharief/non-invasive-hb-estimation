"""
phase2_ml_v2.py -- honest evaluation of the Hb-from-PPG pipeline

What changed vs phase2_ml.py
  * Diagnostics on the public dataset (rows per subject, constant features)
  * Shuffled, repeated 5-fold CV on the PUBLIC data (mean +/- sd)
  * Baselines (mean-only, age+gender only) and a PPG-only ablation
  * r_ratio / Hb correlation check
  * Volunteers kept OUT of training, used as an external test set
  * Bland-Altman plot + limits of agreement
  * "Your own recording" is computed from the real CSV, not hand-typed numbers

Feature definitions are identical to phase2_ml.py, so numbers are comparable.
"""
import os
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.signal import butter, filtfilt
from scipy.stats import pearsonr, spearmanr
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
PUBLIC_CSV = "Final_Dataset_Hb_PPG.csv"
FS_DEFAULT = 50                      # used when a CSV has no usable timestamp
N_SPLITS, N_REPEATS, SEED = 5, 10, 42
TRIM = 50                            # samples dropped from each end of a volunteer recording

# Volunteers are loaded from a LOCAL, uncommitted volunteers.json:
# [{"file": "volunteer_1.csv", "hb": 12.5, "age": 21, "gender": 0}, ...]
# gender: 0 = Female, 1 = Male. Never hard-code personal data here.
import json
VOLUNTEERS = []
if os.path.exists("volunteers.json"):
    VOLUNTEERS = [(v["file"], v["hb"], v["age"], v["gender"])
                  for v in json.load(open("volunteers.json"))]

OWN_RECORDING = "own_recording.csv"  # optional, no reference Hb
OWN_AGE, OWN_GENDER = 21, 0

# Which cross-validated config feeds the Bland-Altman plot / saved model
FINAL_CONFIG = ("XGBoost", "PPG only")


# ----------------------------------------------------------------------------
# SIGNAL PROCESSING + FEATURES
# ----------------------------------------------------------------------------
def bandpass(x, fs, lo=0.5, hi=4.0, order=4):
    x = np.asarray(x, float)
    nyq = fs / 2
    hi = min(hi, 0.9 * nyq)
    if lo >= hi:
        raise ValueError(f"fs={fs} Hz is too low for a {lo}-{hi} Hz bandpass")
    b, a = butter(order, [lo / nyq, hi / nyq], btype="band")
    if len(x) <= 3 * max(len(a), len(b)):      # too short for filtfilt
        return x - x.mean()
    return filtfilt(b, a, x)


def _div(a, b):
    return a / b if b != 0 else np.nan


def _skew(x):
    return float(pd.Series(x).skew()) if len(x) > 2 else 0.0


def _kurt(x):
    return float(pd.Series(x).kurt()) if len(x) > 3 else 0.0


def extract_features(red, ir, fs=FS_DEFAULT):
    red = np.asarray(red, float)
    ir = np.asarray(ir, float)
    red_f, ir_f = bandpass(red, fs), bandpass(ir, fs)
    dc_red, dc_ir = red.mean(), ir.mean()
    ac_red, ac_ir = np.ptp(red_f), np.ptp(ir_f)
    return {
        "dc_red": dc_red, "dc_ir": dc_ir,
        "ac_red": ac_red, "ac_ir": ac_ir,
        "r_ratio": _div(_div(ac_red, dc_red), _div(ac_ir, dc_ir)),
        "red_mean": red.mean(), "red_std": red.std(),
        "red_min": red.min(), "red_max": red.max(), "red_range": np.ptp(red),
        "red_skew": _skew(red), "red_kurt": _kurt(red),
        "ir_mean": ir.mean(), "ir_std": ir.std(),
        "ir_min": ir.min(), "ir_max": ir.max(), "ir_range": np.ptp(ir),
        "ir_skew": _skew(ir), "ir_kurt": _kurt(ir),
        "red_ir_ratio": _div(dc_red, dc_ir),
        "ac_ratio": _div(ac_red, ac_ir),
        "perfusion_red": _div(ac_red, dc_red) * 100,
        "perfusion_ir": _div(ac_ir, dc_ir) * 100,
    }


def encode_gender(g):
    s = str(g).strip().lower()
    if s in ("f", "female", "0", "0.0"):
        return 0
    if s in ("m", "male", "1", "1.0"):
        return 1
    raise ValueError(f"Unrecognised gender value {g!r} -- map it to 0=Female / 1=Male")


def estimate_fs(vol):
    """Average sampling rate from a timestamp column, or None if it isn't believable.

    Uses (n-1) / total time span, so whole-second timestamps still work. A sample
    counter or anything giving a rate outside 10-500 Hz is rejected.
    """
    col = next((c for c in vol.columns if "time" in c), None)
    if col is None or len(vol) < 3:
        return None
    t = pd.to_numeric(vol[col], errors="coerce")
    if t.isna().any():
        dt = pd.to_datetime(vol[col], errors="coerce")
        if dt.isna().any():
            return None
        t = (dt - dt.iloc[0]).dt.total_seconds()
    span = float(t.iloc[-1] - t.iloc[0])
    if span <= 0:
        return None
    fs = (len(t) - 1) / span
    if fs > 500:            # probably milliseconds
        fs = (len(t) - 1) / (span / 1000.0)
    return fs if 10 <= fs <= 500 else None


def load_recording(path):
    vol = pd.read_csv(path)
    vol.columns = [c.strip().lower() for c in vol.columns]
    fs = estimate_fs(vol)
    vol = vol.iloc[TRIM:-TRIM].reset_index(drop=True)
    red = vol["red"].astype(float).values
    ir = vol["ir"].astype(float).values
    return red, ir, fs


def clean(d):
    out = d.replace([np.inf, -np.inf], np.nan)
    n_bad = int(out.isna().sum().sum())
    if n_bad:
        print(f"  ! {n_bad} NaN/inf feature values replaced by column medians")
    out = out.fillna(out.median(numeric_only=True))
    return out.fillna(0.0)          # columns that were entirely NaN


# ----------------------------------------------------------------------------
# CROSS-VALIDATION
# ----------------------------------------------------------------------------
MODELS = {
    "XGBoost": lambda: xgb.XGBRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        random_state=SEED, verbosity=0, n_jobs=1),
    "Random Forest": lambda: RandomForestRegressor(
        n_estimators=200, max_depth=6, random_state=SEED, n_jobs=1),
    "Gradient Boosting": lambda: GradientBoostingRegressor(
        n_estimators=200, max_depth=4, learning_rate=0.05, random_state=SEED),
}


def cv_eval(factory, X, y, n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=SEED):
    """Shuffled repeated K-fold. Every subject is predicted once per repeat."""
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)
    oof = np.zeros((n_repeats, len(y)))
    for r in range(n_repeats):
        for tr, te in KFold(n_splits, shuffle=True, random_state=seed + r).split(X):
            m = factory()
            m.fit(X.iloc[tr], y.iloc[tr])
            oof[r, te] = m.predict(X.iloc[te])
    yv = y.values
    mae = np.array([mean_absolute_error(yv, p) for p in oof])
    return {
        "mae": mae.mean(),
        "mae_sd": mae.std(),
        "rmse": np.mean([np.sqrt(mean_squared_error(yv, p)) for p in oof]),
        "r2": np.mean([r2_score(yv, p) for p in oof]),
        "within1": np.mean([(np.abs(yv - p) <= 1).mean() for p in oof]),
        "oof": oof[0],
    }


def bland_altman(ax, actual, pred):
    actual, pred = np.asarray(actual), np.asarray(pred)
    mean_ = (actual + pred) / 2
    diff = pred - actual
    bias, sd = diff.mean(), diff.std(ddof=1)
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    ax.scatter(mean_, diff, alpha=0.7, color="teal", edgecolors="navy", s=45)
    ax.axhline(bias, color="red", lw=2, label=f"bias {bias:+.2f}")
    ax.axhline(lo, color="gray", ls="--", label=f"LoA {lo:+.2f} / {hi:+.2f}")
    ax.axhline(hi, color="gray", ls="--")
    ax.set_xlabel("Mean of actual and predicted Hb (g/dL)")
    ax.set_ylabel("Predicted - actual (g/dL)")
    ax.set_title("Bland-Altman (cross-validated predictions)")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return bias, lo, hi


# ----------------------------------------------------------------------------
# STEP 1 -- PUBLIC DATASET + DIAGNOSTICS
# ----------------------------------------------------------------------------
print("=" * 62)
print("  PHASE 2 v2 -- Hb estimation, honest evaluation")
print("=" * 62)

df = pd.read_csv(PUBLIC_CSV)
df.columns = ["red", "ir", "gender", "age", "hb"]
keys = ["hb", "gender", "age"]
sizes = df.groupby(keys).size()
print(f"\n[1/6] Public dataset: {len(df)} rows -> {len(sizes)} subjects "
      f"(grouped by hb+gender+age)")
print(f"  Rows per subject: min={sizes.min()}  median={int(sizes.median())}  max={sizes.max()}")
if sizes.max() < 30:
    print("  !! Subjects have fewer than 30 samples, so there is no usable waveform.")
    print("     AC, std, skew, kurtosis and R ratio cannot be computed meaningfully.")
elif (sizes < 30).any():
    print(f"  !  {(sizes < 30).sum()} subject(s) have <30 samples (unfiltered fallback).")

rows = []
for (hb, gender, age), g in df.groupby(keys):
    f = extract_features(g["red"].values, g["ir"].values, FS_DEFAULT)
    f.update(age=age, gender=encode_gender(gender), hb=hb)
    rows.append(f)
public_df = clean(pd.DataFrame(rows))

const = [c for c in public_df.columns if public_df[c].nunique() <= 1]
if const:
    print(f"  !! Constant (useless) features in the public data: {const}")

DEMO = ["age", "gender"]
PPG = [c for c in public_df.columns if c not in DEMO + ["hb"]]
ALL = PPG + DEMO
y = public_df["hb"]
print(f"  Hb range {y.min():.1f}-{y.max():.1f}, mean {y.mean():.2f}, sd {y.std():.2f}")

# ----------------------------------------------------------------------------
# STEP 2 -- DOES R RATIO RELATE TO Hb AT ALL?
# ----------------------------------------------------------------------------
print("\n[2/6] Feature vs Hb correlation (public data)")
for col in ["r_ratio", "ac_ratio", "perfusion_red", "perfusion_ir", "dc_red", "dc_ir"]:
    if public_df[col].nunique() <= 1:
        print(f"  {col:<14} constant -- skipped")
        continue
    pr, pp = pearsonr(public_df[col], y)
    sr, _ = spearmanr(public_df[col], y)
    print(f"  {col:<14} Pearson r={pr:+.3f} (p={pp:.3f})   Spearman={sr:+.3f}")

# ----------------------------------------------------------------------------
# STEP 3 -- CROSS-VALIDATED COMPARISON + ABLATION
# ----------------------------------------------------------------------------
print(f"\n[3/6] {N_SPLITS}-fold CV x {N_REPEATS} repeats on {len(public_df)} public subjects")
results = {("Mean baseline", "-"): cv_eval(lambda: DummyRegressor(strategy="mean"), public_df[ALL], y)}
for fs_name, cols in [("Demographics only", DEMO), ("PPG only", PPG), ("PPG + demographics", ALL)]:
    for m_name, factory in MODELS.items():
        results[(m_name, fs_name)] = cv_eval(factory, public_df[cols], y)

print(f"\n  {'Model':<20}{'Features':<22}{'MAE (g/dL)':<16}{'RMSE':<8}{'R2':<8}{'|err|<=1'}")
for (m, f), r in sorted(results.items(), key=lambda kv: kv[1]["mae"]):
    print(f"  {m:<20}{f:<22}{r['mae']:.2f} +/- {r['mae_sd']:.2f}   "
          f"{r['rmse']:.2f}    {r['r2']:+.2f}   {r['within1']:.0%}")
print("  (+/- is spread across CV repeats; it understates uncertainty from having only"
      f" {len(y)} subjects)")

base = results[("Mean baseline", "-")]
ppg = results[FINAL_CONFIG]
gain = base["mae"] - ppg["mae"]
print(f"\n  {FINAL_CONFIG[0]} / {FINAL_CONFIG[1]} vs mean baseline: MAE improvement = {gain:+.2f} g/dL")
if gain < max(base["mae_sd"], ppg["mae_sd"]):
    print("  -> Not clearly better than predicting the average. No evidence yet that the")
    print("     PPG features carry Hb information in this dataset.")

# ----------------------------------------------------------------------------
# STEP 4 -- VOLUNTEERS AS EXTERNAL TEST SET
# ----------------------------------------------------------------------------
print("\n[4/6] Volunteers (external test, never used for training)")
vol_rows = []
for fn, hb_val, age, gender in VOLUNTEERS:
    if not os.path.exists(fn):
        print(f"  ! {fn} not found -- skipped")
        continue
    try:
        red, ir, fs = load_recording(fn)
    except Exception as e:
        print(f"  x {fn}: {e}")
        continue
    if fs is None:
        print(f"  {fn}: {len(red)} samples, no believable timestamp -> assuming {FS_DEFAULT} Hz "
              f"({len(red) / FS_DEFAULT:.0f} s)")
        fs = FS_DEFAULT
    else:
        flag = "   <-- not 50 Hz!" if abs(fs - FS_DEFAULT) > 5 else ""
        print(f"  {fn}: {len(red)} samples, measured fs={fs:.1f} Hz "
              f"({len(red) / fs:.0f} s){flag}")
    f = extract_features(red, ir, fs)
    f.update(age=age, gender=gender, hb=hb_val)
    vol_rows.append(f)
vol_df = clean(pd.DataFrame(vol_rows)) if vol_rows else pd.DataFrame()

if not vol_df.empty:
    print(f"\n  {'Config':<22}{'Predictions':<32}{'MAE'}")
    print(f"  {'actual Hb':<22}{str([round(float(v), 1) for v in vol_df['hb']]):<32}")
    for label, cols in [("XGBoost PPG only", PPG), ("XGBoost PPG+demo", ALL)]:
        m = MODELS["XGBoost"]()
        m.fit(public_df[cols], y)
        p = m.predict(vol_df[cols])
        print(f"  {label:<22}{str([round(float(v), 1) for v in p]):<32}"
              f"{mean_absolute_error(vol_df['hb'], p):.2f}")
    mb = mean_absolute_error(vol_df["hb"], np.full(len(vol_df), y.mean()))
    print(f"  {'mean-Hb baseline':<22}{str([round(float(y.mean()), 1)] * len(vol_df)):<32}{mb:.2f}")
    print("  Note: n is tiny, all are female, and Hb 12-13 sits near the dataset mean, so a")
    print("  mean-only predictor already looks good here. Treat this as a sanity check only.")

# ----------------------------------------------------------------------------
# STEP 5 -- BLAND-ALTMAN + FIGURE
# ----------------------------------------------------------------------------
print("\n[5/6] Bland-Altman + figure")
final = results[FINAL_CONFIG]
fig, ax = plt.subplots(2, 2, figsize=(13, 10))
fig.suptitle(f"Phase 2 v2 -- {len(public_df)} public subjects, repeated {N_SPLITS}-fold CV",
             fontsize=13, fontweight="bold")

# (a) r_ratio vs Hb
a = ax[0, 0]
a.scatter(public_df["r_ratio"], y, alpha=0.7, color="teal", edgecolors="navy", s=45, label="public")
if not vol_df.empty:
    a.scatter(vol_df["r_ratio"], vol_df["hb"], marker="X", color="red", s=90, label="volunteers")
a.set_xlabel("R ratio")
a.set_ylabel("Hb (g/dL)")
a.set_title("R ratio vs Hb")
a.legend()
a.grid(True, alpha=0.3)

# (b) actual vs predicted (out-of-fold)
b = ax[0, 1]
b.scatter(y, final["oof"], alpha=0.7, color="teal", edgecolors="navy", s=45)
lims = [y.min(), y.max()]
b.plot(lims, lims, "r--", lw=2, label="perfect")
b.set_xlabel("Actual Hb (g/dL)")
b.set_ylabel("Predicted Hb (g/dL)")
b.set_title(f"{FINAL_CONFIG[0]} / {FINAL_CONFIG[1]}  MAE {final['mae']:.2f} "
            f"(mean baseline {base['mae']:.2f})")
b.legend()
b.grid(True, alpha=0.3)

# (c) Bland-Altman
bias, lo, hi = bland_altman(ax[1, 0], y.values, final["oof"])
print(f"  Bias {bias:+.2f} g/dL, 95% limits of agreement [{lo:+.2f}, {hi:+.2f}]")

# (d) ablation bars
d = ax[1, 1]
order = sorted(results, key=lambda k: results[k]["mae"], reverse=True)
d.barh([f"{m} | {f}" for m, f in order],
       [results[k]["mae"] for k in order],
       xerr=[results[k]["mae_sd"] for k in order], color="steelblue")
d.axvline(base["mae"], color="red", ls="--", label="mean baseline")
d.set_xlabel("CV MAE (g/dL)")
d.set_title("Ablation: what is the model actually using?")
d.legend()
d.tick_params(axis="y", labelsize=7)
d.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("phase2_results_v2.png", dpi=150, bbox_inches="tight")
print("  Saved phase2_results_v2.png")
plt.show()

# ----------------------------------------------------------------------------
# STEP 6 -- SAVE MODEL + PREDICT YOUR OWN RECORDING
# ----------------------------------------------------------------------------
print("\n[6/6] Final model")
cols_map = {"PPG only": PPG, "PPG + demographics": ALL, "Demographics only": DEMO}
final_cols = cols_map[FINAL_CONFIG[1]]
final_model = MODELS[FINAL_CONFIG[0]]()
final_model.fit(public_df[final_cols], y)
joblib.dump(final_model, "hb_model_v2.pkl")
joblib.dump(final_cols, "feature_names_v2.pkl")
print("  Saved hb_model_v2.pkl and feature_names_v2.pkl (trained on public data only)")

if os.path.exists(OWN_RECORDING):
    red, ir, fs = load_recording(OWN_RECORDING)
    fs = fs or FS_DEFAULT
    f = extract_features(red, ir, fs)
    f.update(age=OWN_AGE, gender=OWN_GENDER)
    X_own = clean(pd.DataFrame([f]))[final_cols]
    pred = final_model.predict(X_own)[0]
    print(f"\n  Own recording: R ratio={f['r_ratio']:.4f}, fs={fs:.1f} Hz")
    print(f"  Predicted Hb = {pred:.2f} g/dL  (UNVALIDATED -- no reference blood value)")
else:
    print(f"  {OWN_RECORDING} not found -- skipped own-recording prediction")

print("\n" + "=" * 62)
print("  Done. Report CV MAE +/- sd, the baselines, and the Bland-Altman limits.")
print("=" * 62)
