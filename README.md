# MaaSure ES — Maternal Health Monitoring System

An embedded AI system for real-time maternal health risk assessment using an ESP32, biometric sensors, and an XGBoost multi-output classifier.

---

## System Architecture

```
┌─────────────────────────────────────────────────────┐
│                    ESP32 (Dual-Core)                │
│                                                     │
│  Core 0                      Core 1                │
│  ─────────────────           ──────────────────    │
│  DHT11 (temp/humidity)       MAX30102 (HR/SpO2)    │
│  LM393 (light)               OLED Display          │
│  HC-SR501 (motion)           Serial → Python AI    │
│                                                     │
│  FreeRTOS queue (IPC) ──────────────────────────►  │
└─────────────────────────────────────────────────────┘
                          │
                     USB Serial
                          │
              ┌───────────▼───────────┐
              │   inference_bridge.py  │
              │   XGBoost Model        │
              │   5 Risk Predictions   │
              └───────────────────────┘
```

---

## Hardware

### Sensors

| Sensor | Interface | Measures | GPIO |
|--------|-----------|----------|------|
| MAX30102 | I2C (SDA=21, SCL=22) | Heart Rate, SpO2, HRV | — |
| MLX90614 | I2C (SDA=21, SCL=22) | Skin temperature (°C) | — |
| DHT11 | Single-wire | Ambient temp & humidity | GPIO 4 |
| LM393 | ADC1 | Ambient light level | GPIO 34 |
| HC-SR501 | Digital | Motion detection | GPIO 14 |
| SSD1306 OLED | I2C (SDA=21, SCL=22) | Live display | — |

> MLX90614 is planned for the next hardware revision. Skin temperature is currently provided as a static clinical value in the inference bridge until the sensor is integrated.

### Wiring Notes
- MAX30102, MLX90614, and OLED share the I2C bus — all work at 0x57, 0x5A, and 0x3C respectively with no conflicts
- LM393 must be powered at 3.3V (GPIO34 is not 5V tolerant)
- HC-SR501 requires 5V supply but its OUT signal is 3.3V safe
- DHT11 requires a 10kΩ pull-up resistor on DATA if not built into the module
- GPIO14 used for PIR to avoid ESP32 strapping pin conflict on GPIO5

---

## Firmware (`Test/`)

Built with PlatformIO + Arduino framework for ESP32.

### Core 0 — Environmental Sensors
Runs as a FreeRTOS task pinned to Core 0. Reads DHT11, LM393, and HC-SR501 every 2 seconds and pushes data to a FreeRTOS queue. Never touches Serial or I2C.

### Core 1 — Biometric Sensors + Output
Runs in `loop()`. Polls MAX30102 for IR/BPM, drives the OLED at 2Hz, and outputs a structured serial line at 1Hz:

```
IR=85432, BPM=72.45, Avg_BPM=73.12, Finger=1, Light=67.3, LightRaw=1341, EnvTemp=27.4, Humidity=58.2, Motion=0
```

### Flash Instructions
```bash
cd Test
pio run --target upload
```

---

## AI Inference (`Software/`)

### Model
- Algorithm: XGBoost MultiOutputClassifier
- Features: 21 clinical + biometric inputs
- Outputs: 5 simultaneous binary risk predictions

### Risk Outputs
| # | Risk | Clinical Meaning |
|---|------|-----------------|
| 1 | Anemia | Low haemoglobin risk |
| 2 | Preeclampsia | Hypertensive disorder risk |
| 3 | Infection | Systemic infection risk |
| 4 | GDM | Gestational diabetes risk |
| 5 | Thyroid | Thyroid dysfunction risk |

### Feature Inputs
```
age, weight, height, bp_systolic, bp_diastolic,
heart_rate, spo2, hrv, skin_temp, spHb, glucose, tsh,
nausea, swelling, headache, fever, dizziness,
region_East, region_North, region_South, region_West
```

Live sensor inputs (from ESP32): `heart_rate`, `spo2`, `hrv`
Pending hardware (MLX90614): `skin_temp`
Static clinical profile: all remaining features

### Run the Inference Bridge
```bash
cd Software
pip install -r requirements.txt

cd src
python inference_bridge.py
```

Configure your serial port at the top of `inference_bridge.py`:
```python
SERIAL_PORT = 'COM6'        # Windows
# SERIAL_PORT = '/dev/ttyUSB0'  # Linux
# SERIAL_PORT = '/dev/cu.usbserial-*'  # Mac
```

The bridge prints a live line every second and a full 60-second inference summary with all risk scores.

---

## Directory Structure

```
MaaSure ES/
├── Test/                          # ESP32 PlatformIO firmware
│   ├── src/
│   │   └── test.cpp               # Dual-core sensor fusion firmware
│   ├── platformio.ini             # Board config + library dependencies
│   └── .pio/                      # PlatformIO build cache (gitignored)
│
├── Software/                      # Python AI inference system
│   ├── src/
│   │   ├── inference_bridge.py    # Main inference bridge (full 21-feature model)
│   │   └── inference_bridge_simple.py  # Lightweight 3-feature bridge
│   ├── Model/
│   │   ├── maasure_risk_model.joblib        # [gitignored] run maasure_software.ipynb to generate
│   │   ├── maasure_hardware_model.joblib    # [gitignored] run maasure_hardware_optimized.ipynb to generate
│   │   ├── maasure_software.ipynb           # Full model training notebook
│   │   ├── maasure_hardware_optimized.ipynb # Hardware model training notebook
│   │   ├── model_features.pkl               # [gitignored] generated by training notebooks
│   │   └── hardware_features.pkl            # [gitignored] generated by training notebooks
│   ├── Data/
│   │   └── combined_maasure.csv   # Training dataset
│   └── requirements.txt
│
├── .venv/                         # Python virtual environment (gitignored)
└── README.md
```

---

## Setup

### 0. CP2102 USB-UART Driver (Windows)
Required to communicate with the ESP32 over USB serial.
Download from Silicon Labs: https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers

### 1. Python Environment
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r Software/requirements.txt
```

### 2. Generate Model Files
Model binaries (`.joblib`, `.pkl`) are not included in the repo. Generate them by running the training notebooks:

```bash
# Full 21-feature risk model
jupyter notebook Software/Model/maasure_software.ipynb

# Hardware-optimized 3-feature model
jupyter notebook Software/Model/maasure_hardware_optimized.ipynb
```

Both notebooks save their outputs to `Software/Model/`.

### 3. Flash Firmware
```bash
cd Test
pio run --target upload
```

### 4. Run AI Bridge
Keep finger off sensor during boot (IR baseline calibration runs at startup).
```bash
cd Software/src
python inference_bridge.py
```

---

## Roadmap

- [ ] Integrate MLX90614 for real skin temperature readings
- [ ] Add blood pressure cuff (I2C or UART)
- [ ] Implement patient profile input (age, weight, height via serial or BLE)
- [ ] Mobile app for data visualization
- [ ] Cloud model update pipeline
- [ ] Replace static SpO2 mock with real MAX30102 SpO2 algorithm
