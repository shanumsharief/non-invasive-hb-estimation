"""Train the fused model the dashboard should actually serve.

Random Forest on PPG summary features + age + gender (public dataset),
repeated 5-fold CV, Bland-Altman on out-of-fold predictions, then refit
on all subjects and save hb_model_fused.pkl + feature_names_fused.pkl.

Note: public data has 12 samples/subject, so FFT features are NOT used
here -- they require waveforms (see features16.py). No personal data in
this file; volunteer check reads optional local volunteers.json:
[{"file": "volunteer_1.csv", "hb": 12.5, "age": 21, "gender": 0}, ...]
"""
import json, os
import joblib, numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from ppg_features import legacy_features as extract_features
PUBLIC_CSV = "Final_Dataset_Hb_PPG.csv"

def encode_gender(g):
    s = str(g).strip().lower()
    if s in ("f", "female", "0", "0.0"): return 0
    if s in ("m", "male", "1", "1.0"): return 1
    raise ValueError(f"Unrecognised gender {g!r}")

def clean(d):
    out = d.replace([np.inf, -np.inf], np.nan)
    return out.fillna(out.median(numeric_only=True)).fillna(0.0)

def load_recording(path, trim=50):
    vol = pd.read_csv(path)
    vol.columns = [c.strip().lower() for c in vol.columns]
    vol = vol.iloc[trim:-trim]
    return vol["red"].astype(float).values, vol["ir"].astype(float).values, 50.0

SEED, N_SPLITS, N_REPEATS = 42, 5, 10

def build_public():
    df = pd.read_csv(PUBLIC_CSV)
    df.columns = ["red", "ir", "gender", "age", "hb"]
    rows = []
    for (hb, gender, age), g in df.groupby(["hb", "gender", "age"]):
        f = extract_features(g["red"].values, g["ir"].values, 50)
        f.update(age=age, gender=encode_gender(gender), hb=hb)
        rows.append(f)
    return clean(pd.DataFrame(rows))

def rf():
    return RandomForestRegressor(n_estimators=200, max_depth=6,
                                 random_state=SEED, n_jobs=1)

public = build_public()
cols = [c for c in public.columns if c != "hb"]   # PPG summary + age + gender
X, y = public[cols], public["hb"]
print(f"{len(public)} subjects, {len(cols)} features (PPG summary + age + gender)")

oof = np.zeros((N_REPEATS, len(y)))
for r in range(N_REPEATS):
    for tr, te in KFold(N_SPLITS, shuffle=True, random_state=SEED + r).split(X):
        m = rf(); m.fit(X.iloc[tr], y.iloc[tr]); oof[r, te] = m.predict(X.iloc[te])
mae = np.array([mean_absolute_error(y, p) for p in oof])
print(f"CV MAE {mae.mean():.2f} +/- {mae.std():.2f} g/dL | "
      f"RMSE {np.mean([np.sqrt(mean_squared_error(y,p)) for p in oof]):.2f} | "
      f"R2 {np.mean([r2_score(y,p) for p in oof]):+.2f} | "
      f"|err|<=1 {np.mean([(np.abs(y-p)<=1).mean() for p in oof]):.0%}")
diff = oof[0] - y.values
print(f"Bland-Altman bias {diff.mean():+.2f}, 95% LoA "
      f"[{diff.mean()-1.96*diff.std(ddof=1):+.2f}, {diff.mean()+1.96*diff.std(ddof=1):+.2f}]")

if os.path.exists("volunteers.json"):
    vols = json.load(open("volunteers.json"))
    rows = []
    for v in vols:
        red, ir, fs = load_recording(v["file"])
        f = extract_features(red, ir, fs or 50)
        f.update(age=v["age"], gender=v["gender"], hb=v["hb"])
        rows.append(f)
    vol = clean(pd.DataFrame(rows))
    m = rf(); m.fit(X, y)
    p = m.predict(vol[cols])
    print(f"Volunteers external (n={len(vol)}): pred {np.round(p,1)} vs actual "
          f"{vol['hb'].tolist()}  MAE {mean_absolute_error(vol['hb'], p):.2f}")

final = rf(); final.fit(X, y)
joblib.dump(final, "hb_model_fused.pkl")
joblib.dump(cols, "feature_names_fused.pkl")
print("Saved hb_model_fused.pkl + feature_names_fused.pkl")
