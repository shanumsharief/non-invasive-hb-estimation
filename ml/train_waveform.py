"""Train/evaluate 16 waveform features from raw public recordings.
Repeated 5-fold CV x10, baselines + ablation, Bland-Altman for best fused.
"""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

df = pd.read_csv("features16_public_raw.csv")
ppg = [c for c in df.columns if c not in ("subject", "hb", "age", "gender")]
sets = {"PPG16 only": ppg, "PPG16+demo": ppg + ["age", "gender"],
        "demo only": ["age", "gender"]}
models = {
 "RF": lambda: RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42),
 "GB": lambda: GradientBoostingRegressor(random_state=42),
 "XGB": lambda: XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                             subsample=0.9, colsample_bytree=0.9, random_state=42),
}
def cv(cols, fn):
    maes, rms, r2s, oof = [], [], [], None
    for r in range(10):
        pred = np.zeros(len(df))
        for tr, te in KFold(5, shuffle=True, random_state=42 + r).split(df):
            m = fn(); m.fit(df[cols].iloc[tr], df.hb.iloc[tr])
            pred[te] = m.predict(df[cols].iloc[te])
        maes.append(mean_absolute_error(df.hb, pred))
        rms.append(np.sqrt(mean_squared_error(df.hb, pred)))
        r2s.append(r2_score(df.hb, pred))
        if r == 0: oof = pred
    return np.mean(maes), np.std(maes), np.mean(rms), np.mean(r2s), oof

print(f"{len(df)} subjects, mean baseline MAE "
      f"{mean_absolute_error(df.hb, [df.hb.mean()]*len(df)):.3f}")
best = None
for sname, cols in sets.items():
    for mname, fn in models.items():
        mae, sd, rm, r2, oof = cv(cols, fn)
        print(f"{sname:12s} {mname:3s} MAE {mae:.3f}+/-{sd:.3f} RMSE {rm:.3f} R2 {r2:+.3f}")
        if sname == "PPG16+demo" and (best is None or mae < best[0]):
            best = (mae, mname, cols, oof)
diff = best[3] - df.hb.values
print(f"\nBest fused: {best[1]} MAE {best[0]:.3f}; Bland-Altman bias "
      f"{diff.mean():+.2f}, LoA [{diff.mean()-1.96*diff.std(ddof=1):+.2f}, "
      f"{diff.mean()+1.96*diff.std(ddof=1):+.2f}]")

# --- final model for dashboard ---
import joblib
cols = ppg + ["age", "gender"]
final = models[best[1]](); final.fit(df[cols], df.hb)
joblib.dump(final, "hb_model_waveform.pkl")
joblib.dump(cols, "feature_names_waveform.pkl")
print("Saved hb_model_waveform.pkl + feature_names_waveform.pkl")
