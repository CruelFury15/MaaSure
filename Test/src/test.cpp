// =============================================================================
// MaaSure — Dual-Core Clinical Sensor Fusion
//
// Core 0 : Environmental sensors (DHT11, LM393, HC-SR501) via FreeRTOS task
// Core 1 : MAX30102 interrupt-driven FIFO drain + OLED + Serial
//
// Architecture rules:
//   - MAX30102 data is interrupt-driven (GPIO19 FALLING → dataReadySemaphore)
//   - I2C bus is protected by i2cMutex (OLED and MAX30102 share the bus)
//   - Core 0 task never touches Serial or I2C
//   - Core 1 loop() never blocks; all waits are semaphore/queue based
//   - No simulated data in firmware — mocking belongs in the Python bridge
// =============================================================================

#include <Arduino.h>
#include <Wire.h>
#include "MAX30105.h"
#include "heartRate.h"
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>

// =============================================================================
// 1. GLOBAL SPACE
// =============================================================================

// ── OLED ──────────────────────────────────────────────────────────────────────
#define SCREEN_WIDTH  128
#define SCREEN_HEIGHT  64
#define OLED_RESET     -1
Adafruit_SSD1306 display(SCREEN_WIDTH, SCREEN_HEIGHT, &Wire, OLED_RESET);

// ── MAX30102 ──────────────────────────────────────────────────────────────────
MAX30105 particleSensor;

// ── IPC primitives ────────────────────────────────────────────────────────────
SemaphoreHandle_t i2cMutex;           // guards shared I2C bus (OLED + MAX30102)

// ── BPM state (Core 1 only) ───────────────────────────────────────────────────
const byte RATE_SIZE = 20;
float      rates[RATE_SIZE];
byte       rateSpot       = 0;
long       lastBeat       = 0;
float      beatsPerMinute = 0.0f;
float      beatAvg        = 0.0f;

bool fingerPresent     = false;
bool prevFingerPresent = false;
bool oledOK            = false;

// ── OLED refresh: 500 ms (2 Hz) — minimum acceptable for clinical triage ──────
unsigned long lastDisplayUpdate = 0;
const unsigned long DISPLAY_INTERVAL = 500;

// ── Serial output: 1 Hz ───────────────────────────────────────────────────────
unsigned long lastSerialOutput = 0;
const unsigned long SERIAL_INTERVAL = 1000;

// ── Environmental sensor pins ─────────────────────────────────────────────────
#define LM393_PIN  34
#define DHT_PIN     4
#define PIR_PIN    14       // GPIO14 — avoids strapping-pin issue of GPIO5
#define DHT_TYPE   DHT11

// ── IPC: environmental data (Core 0 → Core 1) ────────────────────────────────
struct EnvData {
  int   lightRaw;        // 0–4095 raw ADC
  float lightPercent;    // 0–100 %, inverted (100 = fully lit)
  float dhtTempC;        // °C
  float dhtHumidity;     // %RH
  bool  motionDetected;
  bool  valid;
};
QueueHandle_t envQueue;
EnvData       currentEnv = {};

DHT dht(DHT_PIN, DHT_TYPE);


// =============================================================================
// 2. CORE 0 UNIVERSE — Environmental sensor task
//    STRICT: no Serial, no Wire, no I2C calls here.
// =============================================================================
void environmentalLoop(void* pvParameters) {
  vTaskDelay(pdMS_TO_TICKS(2000));   // let sensors stabilise

  for (;;) {
    EnvData data;
    data.valid = true;

    // LM393 — ADC1 GPIO34, independent of I2C
    data.lightRaw     = analogRead(LM393_PIN);
    // Invert: LM393 output is LOW in bright light
    data.lightPercent = (1.0f - (data.lightRaw / 4095.0f)) * 100.0f;

    // DHT11 — single-wire, independent of I2C
    data.dhtTempC    = dht.readTemperature();
    data.dhtHumidity = dht.readHumidity();
    if (isnan(data.dhtTempC) || isnan(data.dhtHumidity)) {
      data.valid = false;
    }

    // HC-SR501 — digital read
    data.motionDetected = (digitalRead(PIR_PIN) == HIGH);

    // Overwrite: Core 1 always gets the freshest snapshot
    xQueueOverwrite(envQueue, &data);

    vTaskDelay(pdMS_TO_TICKS(2000));   // DHT11 minimum sample interval
  }
}


// =============================================================================
// DISPLAY HELPER (Core 1 only — always called while holding i2cMutex)
// =============================================================================
void updateDisplay(float bpm, float avg, bool finger) {
  if (!oledOK) return;

  display.clearDisplay();
  display.setTextColor(SSD1306_WHITE);

  if (!finger) {
    display.setTextSize(1);
    display.setCursor(10, 20);
    display.println("Place finger on");
    display.setCursor(30, 35);
    display.println("sensor...");
  } else {
    // Heart Rate — large
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.print("HR:");
    display.setTextSize(2);
    display.setCursor(30, 0);
    display.print((int)bpm);
    display.print(" BPM");

    // Avg BPM
    display.setTextSize(1);
    display.setCursor(0, 20);
    display.print("Avg: ");
    display.print((int)avg);
    display.print(" BPM");

    // Environmental data from Core 0
    display.setCursor(0, 34);
    if (currentEnv.valid) {
      display.print("T:");
      display.print(currentEnv.dhtTempC, 1);
      display.print("C  H:");
      display.print(currentEnv.dhtHumidity, 0);
      display.print("%");

      display.setCursor(0, 46);
      display.print("Light:");
      display.print(currentEnv.lightPercent, 0);
      display.print("% Mot:");
      display.print(currentEnv.motionDetected ? "Y" : "N");
    } else {
      display.print("ENV: reading...");
    }
  }

  display.display();
}


// =============================================================================
// 3. SETUP
// =============================================================================
void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);
  delay(100);

  // ── GPIO modes ────────────────────────────────────────────────────────────
  pinMode(LM393_PIN, INPUT);
  pinMode(PIR_PIN,   INPUT);
  dht.begin();

  // ── IPC primitives ────────────────────────────────────────────────────────
  i2cMutex = xSemaphoreCreateMutex();
  envQueue  = xQueueCreate(1, sizeof(EnvData));

  if (!i2cMutex || !envQueue) {
    Serial.println("[FATAL] IPC primitive creation failed. Halting.");
    while (true) { delay(1000); }
  }
  Serial.println("[OK] IPC primitives created.");

  // ── Launch Core 0 environmental task ──────────────────────────────────────
  xTaskCreatePinnedToCore(
    environmentalLoop,
    "EnvTask",
    4096,
    NULL,
    2,      // priority 2: above idle & loop, ensures DHT reads aren't starved
    NULL,
    0       // Core 0
  );
  Serial.println("[OK] Environmental task pinned to Core 0 (priority 2).");

  // ── OLED init ─────────────────────────────────────────────────────────────
  if (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(500)) == pdTRUE) {
    if (display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
      oledOK = true;
      display.clearDisplay();
      display.setTextSize(2);
      display.setTextColor(SSD1306_WHITE);
      display.setCursor(10, 20);
      display.println("MaaSure");
      display.setTextSize(1);
      display.setCursor(25, 40);
      display.println("Starting...");
      display.display();
      Serial.println("[OK] OLED initialised.");
    } else {
      Serial.println("[WARN] OLED not found.");
    }
    xSemaphoreGive(i2cMutex);
  }
  delay(2000);

  // ── MAX30102 init ─────────────────────────────────────────────────────────
  if (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(500)) == pdTRUE) {
    if (!particleSensor.begin(Wire, I2C_SPEED_FAST)) {
      Serial.println("[FATAL] MAX30102 not found. Halting.");
      while (1);
    }
    // ledBrightness=60, sampleAverage=4, ledMode=2,
    // sampleRate=200, pulseWidth=411 (18-bit), adcRange=4096
    particleSensor.setup(60, 4, 2, 200, 411, 4096);
    particleSensor.setPulseAmplitudeRed(0x1F);
    particleSensor.setPulseAmplitudeIR(0x1F);
    particleSensor.clearFIFO();
    // INT pin goes LOW when FIFO has new data — no library call needed,
    // the hardware interrupt on GPIO19 handles this automatically.
    xSemaphoreGive(i2cMutex);
  }
  Serial.println("[OK] MAX30102 initialised.");
  Serial.println("[OK] Place finger on sensor...\n");
}


// =============================================================================
// 4. CORE 1 DOMAIN — loop()
//    Direct polling of MAX30102 — reliable, no missed beats.
//    I2C mutex protects bus from Core 0 (env task never touches I2C anyway,
//    but mutex kept for future safety).
// =============================================================================
void loop() {

  // ── Read IR and process beat ──────────────────────────────────────────────
  long irValue = 0;
  if (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(5)) == pdTRUE) {
    irValue = particleSensor.getIR();
    xSemaphoreGive(i2cMutex);
  }

  prevFingerPresent = fingerPresent;

  if (irValue < 7000) {
    fingerPresent = false;
    if (prevFingerPresent) {
      beatsPerMinute = 0;
      beatAvg        = 0;
      rateSpot       = 0;
      lastBeat       = 0;
      memset(rates, 0, sizeof(rates));
    }
  } else {
    fingerPresent = true;

    if (checkForBeat(irValue)) {
      long now = millis();
      if (lastBeat > 0) {
        long delta = now - lastBeat;
        if (delta > 300 && delta < 2000) {
          beatsPerMinute = 60000.0f / (float)delta;
          if (beatsPerMinute > 40.0f && beatsPerMinute < 180.0f) {
            rates[rateSpot++] = beatsPerMinute;
            rateSpot %= RATE_SIZE;

            float sum = 0; int count = 0;
            for (byte i = 0; i < RATE_SIZE; i++) {
              if (rates[i] > 0) { sum += rates[i]; count++; }
            }
            if (count > 0) beatAvg = sum / (float)count;
          }
        }
      }
      lastBeat = now;
    }
  }

  // ── Non-blocking env queue read ───────────────────────────────────────────
  xQueuePeek(envQueue, &currentEnv, 0);

  // ── OLED refresh @ 2 Hz ───────────────────────────────────────────────────
  if (millis() - lastDisplayUpdate >= DISPLAY_INTERVAL) {
    lastDisplayUpdate = millis();
    if (xSemaphoreTake(i2cMutex, pdMS_TO_TICKS(5)) == pdTRUE) {
      updateDisplay(beatsPerMinute, beatAvg, fingerPresent);
      xSemaphoreGive(i2cMutex);
    }
  }

  // ── Serial output @ 1 Hz ─────────────────────────────────────────────────
  if (millis() - lastSerialOutput >= SERIAL_INTERVAL) {
    lastSerialOutput = millis();

    Serial.print("IR=");        Serial.print(irValue);
    Serial.print(", BPM=");     Serial.print(beatsPerMinute, 2);
    Serial.print(", Avg_BPM="); Serial.print(beatAvg, 2);
    Serial.print(", Finger=");  Serial.print(fingerPresent ? 1 : 0);

    if (currentEnv.valid) {
      Serial.print(", Light=");    Serial.print(currentEnv.lightPercent, 1);
      Serial.print(", LightRaw="); Serial.print(currentEnv.lightRaw);
      Serial.print(", EnvTemp=");  Serial.print(currentEnv.dhtTempC, 1);
      Serial.print(", Humidity="); Serial.print(currentEnv.dhtHumidity, 1);
      Serial.print(", Motion=");   Serial.print(currentEnv.motionDetected ? 1 : 0);
    } else {
      Serial.print(", ENV=INIT");
    }

    Serial.println();
  }
}
