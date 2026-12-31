"""Extract 16 waveform features from raw public per-subject recordings.
Expects raw_public/1.csv ... 68.csv (250 samples, 25 Hz, red/IR + Hb).
Writes features16_public_raw.csv and prints feature-Hb correlations.
"""
import glob, os
import pandas as pd
from features16 import extract16

rows = []
for path in sorted(glob.glob("raw_public/*.csv"),
                   key=lambda p: int(os.path.basename(p)[:-4])):
    d = pd.read_csv(path)
    f = extract16(d.iloc[:, 0].values, d.iloc[:, 1].values, fs=25.0)
    f.update(subject=int(os.path.basename(path)[:-4]),
             age=d.iloc[0, 3],
             gender=1 if str(d.iloc[0, 2]).lower().startswith("m") else 0,
             hb=d.iloc[0, 4])
    rows.append(f)

df = pd.DataFrame(rows)
df.to_csv("features16_public_raw.csv", index=False)
print(f"{len(df)} subjects -> features16_public_raw.csv")
print("\nCorrelation with Hb:")
for c in df.columns:
    if c not in ("subject", "hb"):
        print(f"  {c:24s} r = {df[c].corr(df['hb']):+.3f}")
