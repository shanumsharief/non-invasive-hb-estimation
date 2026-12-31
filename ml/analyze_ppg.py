import numpy as np
import pandas as pd
from scipy.signal import find_peaks, butter, filtfilt

def compute_r_ratio(file_path):
    # Load the CSV file
    df = pd.read_csv(file_path)
    
    # Assuming columns are named 'red' and 'ir' or similar; adjust if your headers differ
    # Let's inspect column names dynamically or default to common names
    cols = [c.strip().lower() for c in df.columns]
    red_col = next((c for c in df.columns if 'red' in c.lower()), df.columns[0])
    ir_col = next((c for c in df.columns if 'ir' in c.lower() or 'infar' in c.lower()), df.columns[1])
    
    red = df[red_col].values.astype(float)
    ir = df[ir_col].values.astype(float)
    
    # Bandpass filter to isolate the AC component (heartbeat frequency ~0.5Hz to 4Hz)
    fs = 50.0  # Sampling frequency ~50 Hz
    nyq = 0.5 * fs
    low = 0.5 / nyq
    high = 4.0 / nyq
    b, a = butter(2, [low, high], btype='band')
    
    red_ac = filtfilt(b, a, red)
    ir_ac = filtfilt(b, a, ir)
    
    # DC component (mean or lowpass filtered signal)
    red_dc = np.mean(red)
    ir_dc = np.mean(ir)
    
    # Root Mean Square (RMS) for AC components
    red_rms = np.sqrt(np.mean(red_ac**2))
    ir_rms = np.sqrt(np.mean(ir_ac**2))
    
    # R Ratio calculation: (AC_red / DC_red) / (AC_ir / DC_ir)
    r_ratio = (red_rms / red_dc) / (ir_rms / ir_dc)
    
    # Heart Rate calculation using peak detection on IR AC signal
    peaks, _ = find_peaks(ir_ac, distance=fs*0.6) # Minimum 0.6s between beats (< 100 bpm)
    duration_minutes = len(ir) / fs / 60.0
    heart_rate = len(peaks) / duration_minutes
    
    return r_ratio, heart_rate

# Analyze all 5 files
files = ['self1.csv', 'self2.csv', 'self3.csv', 'self4.csv', 'self5.csv']
results = []

print(f"{'Filename':<12} | {'R Ratio':<10} | {'Heart Rate (BPM)':<18}")
print("-" * 46)

for f in files:
    try:
        r, hr = compute_r_ratio(f)
        results.append({'file': f, 'r_ratio': r, 'hr': hr})
        print(f"{f:<12} | {r:<10.4f} | {hr:<18.1f}")
    except FileNotFoundError:
        print(f"{f:<12} | File not found. Make sure it's in the folder.")

if results:
    r_values = [res['r_ratio'] for res in results]
    print("-" * 46)
    print(f"Mean R Ratio:   {np.mean(r_values):.4f}")
    print(f"Std Deviation:  {np.std(r_values):.4f}")
