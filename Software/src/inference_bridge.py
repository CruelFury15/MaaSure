import serial
import time
import random
import pandas as pd
import numpy as np
import joblib
import warnings

warnings.filterwarnings('ignore')

# ==========================================
# CONFIGURATION
# ==========================================
SERIAL_PORT = 'COM6'
BAUD_RATE   = 115200
MODEL_PATH  = '../Model/maasure_risk_model.joblib'

# How long to collect readings before running inference (seconds)
INFERENCE_WINDOW = 60

# ==========================================
# TEMPERATURE SIMULATION POOL (27–35 °C)
# ==========================================
TEMP_POOL = [
    27.3, 27.6, 27.8, 28.1, 28.4, 28.7, 28.9,
    29.2, 29.4, 29.7, 29.9, 30.2, 30.4, 30.6,
    30.8, 31.1, 31.3, 31.6, 31.8, 32.1, 32.3,
    32.6, 32.8, 33.1, 33.3, 33.6, 33.8, 34.1,
    34.3, 34.6, 34.8, 35.0
]

# Fever threshold: >= 37.5 °C is considered fever
# Our pool max is 35 °C, so fever=0 always unless you raise the pool.
# Headache/dizziness are derived from temp being >= 34 °C (elevated).
def derive_symptoms_from_temp(temp: float) -> dict:
    fever    = 1 if temp >= 37.5 else 0
    headache = 1 if temp >= 34.0 else 0
    dizziness= 1 if temp >= 34.0 else 0
    return {'fever': fever, 'headache': headache, 'dizziness': dizziness}

# ==========================================
# STATIC PATIENT PROFILE
# ==========================================
static_patient_data = {
    'age':          28.0,
    'weight':       65.0,
    'height':      165.0,
    'bp_systolic': 120.0,
    'bp_diastolic': 80.0,
    'spHb':         12.5,
    'glucose':      90.0,
    'tsh':           2.5,
    'nausea':          0,
    'swelling':        0,
    'region_East':     0,
    'region_North':    1,
    'region_South':    0,
    'region_West':     0
}

FEATURE_COLUMNS = [
    'age', 'weight', 'height', 'bp_systolic', 'bp_diastolic', 'heart_rate',
    'spo2', 'hrv', 'skin_temp', 'spHb', 'glucose', 'tsh', 'nausea', 'swelling',
    'headache', 'fever', 'dizziness', 'region_East', 'region_North',
    'region_South', 'region_West'
]

# ==========================================
# HRV CALCULATION
# ==========================================
def parse_serial_line(raw: str) -> dict:
    """
    Robustly parses any key=value comma-separated serial line from firmware.
    Returns a dict of {key: value_string}. Never throws.
    Example input:
      IR_THR=7000, BPM=75.50, Avg_BPM=76.00, Finger=1, Light=45.2%, LightRaw=2000, EnvTemp=24.5, Humidity=40.0, Motion=0
    """
    result = {}
    for part in raw.split(','):
        part = part.strip()
        if '=' in part:
            key, _, val = part.partition('=')
            result[key.strip()] = val.strip().rstrip('%')
    return result

def calculate_hrv(bpm_history: list) -> float:
    if len(bpm_history) < 2:
        return 0.0
    rr = [60000.0 / b for b in bpm_history if b > 0]
    return float(np.std(rr)) if len(rr) >= 2 else 0.0

# ==========================================
# MAIN
# ==========================================
def main():
    print("--- MaaSure AI Inference Bridge Initializing ---")

    # Load model
    try:
        model = joblib.load(MODEL_PATH)
        print(f"[OK] Model loaded from {MODEL_PATH}")
        print("[INFO] Predicts 5 risks: Anemia, Preeclampsia, Infection, GDM, Thyroid")
    except Exception as e:
        print(f"[FATAL] Failed to load model: {e}")
        return

    # Open serial
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
        print(f"[OK] Connected to ESP32 on {SERIAL_PORT}")
    except Exception as e:
        print(f"[FATAL] Cannot open {SERIAL_PORT}. Close Arduino Serial Monitor if open.")
        return

    print(f"\n[INFO] Collecting data for {INFERENCE_WINDOW}s before first reading...\n")

    bpm_window   = []   # rolling BPM for HRV
    bpm_samples  = []   # all BPMs in current 60s window
    temp_samples = []   # all temps in current 60s window
    window_start = time.time()

    # Live values updated every serial line
    current_bpm  = 0.0
    current_temp = random.choice(TEMP_POOL)
    current_hrv  = 0.0
    spo2         = 98.0

    last_live_print = time.time()

    while True:
        try:
            if ser.in_waiting > 0:
                raw = ser.readline().decode('utf-8', errors='ignore').strip()

                # Hardware status lines
                if "No finger" in raw or "ERR" in raw:
                    print(f"[HW] {raw}")
                    bpm_window.clear()
                    bpm_samples.clear()
                    temp_samples.clear()
                    window_start = time.time()
                    continue

                if "BPM=" in raw:
                    fields = parse_serial_line(raw)
                    try:
                        # Skip lines with no finger
                        if fields.get('Finger', '1') == '0':
                            continue

                        current_bpm = float(fields['BPM'])

                        # SpO2 and skin temp: mocked in Python
                        spo2         = round(random.uniform(95.0, 98.0), 1)
                        current_temp = random.choice(TEMP_POOL)

                        if current_bpm > 0:
                            bpm_samples.append(current_bpm)
                            bpm_window.append(current_bpm)
                            if len(bpm_window) > 20:
                                bpm_window.pop(0)
                            current_hrv = calculate_hrv(bpm_window)

                        temp_samples.append(current_temp)

                    except (KeyError, ValueError):
                        pass

            # ===== LIVE PRINT every second =====
            if time.time() - last_live_print >= 1.0:
                last_live_print = time.time()
                symptoms = derive_symptoms_from_temp(current_temp)
                status = "⚠  HIGH RISK" if (symptoms['fever'] or symptoms['headache']) else "✓  NOMINAL"
                print(
                    f"HR: {current_bpm:>5.1f} BPM | SpO2: {spo2:.1f}% | HRV: {current_hrv:>5.1f}ms | "
                    f"Temp: {current_temp:.1f}°C | Fever: {'YES' if symptoms['fever'] else 'NO'} | "
                    f"Headache: {'YES' if symptoms['headache'] else 'NO'} | "
                    f"Dizziness: {'YES' if symptoms['dizziness'] else 'NO'} | {status}"
                )

            # ===== EVERY 60 SECONDS: FULL INFERENCE =====
            elapsed = time.time() - window_start
            if elapsed >= INFERENCE_WINDOW:

                if len(bpm_samples) == 0:
                    print("[WARN] No valid BPM data in window. Waiting...")
                    window_start = time.time()
                    bpm_samples.clear()
                    temp_samples.clear()
                    continue

                avg_bpm  = float(np.mean(bpm_samples))
                avg_temp = float(np.mean(temp_samples)) if temp_samples else current_temp
                hrv      = calculate_hrv(bpm_window)
                symptoms = derive_symptoms_from_temp(avg_temp)

                inference_data = static_patient_data.copy()
                inference_data['heart_rate'] = avg_bpm
                inference_data['spo2']       = spo2
                inference_data['hrv']        = hrv
                inference_data['skin_temp']  = avg_temp
                inference_data['fever']      = symptoms['fever']
                inference_data['headache']   = symptoms['headache']
                inference_data['dizziness']  = symptoms['dizziness']

                df = pd.DataFrame([inference_data], columns=FEATURE_COLUMNS)

                risk_predictions   = model.predict(df)[0]
                risk_probabilities = model.predict_proba(df)

                risk_names = ['Anemia', 'Preeclampsia', 'Infection', 'GDM', 'Thyroid']
                risk_scores = []
                for i, name in enumerate(risk_names):
                    prob = risk_probabilities[i][0][1] * 100 if len(risk_probabilities[i][0]) > 1 else 0.0
                    risk_scores.append(f"{name}: {prob:.1f}%")

                any_high_risk = any(risk_predictions)
                status_alert  = "⚠  HIGH RISK" if any_high_risk else "✓  NOMINAL"

                print("\n" + "=" * 70)
                print(f"  [60s SUMMARY @ {time.strftime('%H:%M:%S')}]  {status_alert}")
                print("-" * 70)
                print(f"  HR: {avg_bpm:.2f} BPM | SpO2: {spo2:.1f}% | HRV: {hrv:.2f}ms | Temp: {avg_temp:.1f}°C")
                print(f"  Fever: {'YES' if symptoms['fever'] else 'NO'} | Headache: {'YES' if symptoms['headache'] else 'NO'} | Dizziness: {'YES' if symptoms['dizziness'] else 'NO'}")
                print("-" * 70)
                print(f"  RISKS: {' | '.join(risk_scores)}")
                print("=" * 70 + "\n")

                window_start = time.time()
                bpm_samples.clear()
                temp_samples.clear()

        except KeyboardInterrupt:
            print("\n[OK] Terminating MaaSure Bridge.")
            ser.close()
            break

if __name__ == '__main__':
    main()
