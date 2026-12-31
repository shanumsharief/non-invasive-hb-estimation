// ppg_display.ino -- MAX30102 + SSD1306 OLED on ESP32 DOIT DevKit V1
//
// Wiring (sensor and OLED share the same I2C bus, different addresses):
//   MAX30102 : VIN->3.3V  GND->GND  SDA->GPIO21  SCL->GPIO22
//   OLED     : VCC->3.3V  GND->GND  SDA->GPIO21  SCL->GPIO22
// Libraries: "SparkFun MAX3010x", "Adafruit SSD1306", "Adafruit GFX"

#include <Wire.h>
#include "MAX30105.h"
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include "ppg_dsp.h"

#define OLED_ADDR      0x3C    // try 0x3D if the screen is not found
#define STREAM_SERIAL  true

MAX30105 sensor;
Adafruit_SSD1306 oled(128, 64, &Wire, -1, 400000UL, 400000UL);
PpgProcessor ppg;

bool oledOK = false;
float wave[128];
int wavePos = 0;
uint32_t lastDraw = 0;

void drawScreen() {
  PpgResult r = ppg.result();
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);

  if (!r.finger) {
    oled.setTextSize(1);
    oled.setCursor(16, 24);  oled.print("Place finger on");
    oled.setCursor(16, 36);  oled.print("the sensor");
    oled.display();
    return;
  }

  // heart rate
  oled.setTextSize(2);
  oled.setCursor(0, 0);
  if (r.bpmValid) oled.print((int)(r.bpm + 0.5f)); else oled.print("--");
  oled.setTextSize(1);
  oled.print(" bpm");

  // quality
  oled.setCursor(86, 4);
  if (r.settling)  oled.print("WAIT");
  else if (r.good) oled.print("GOOD");
  else             oled.print("POOR");

  // R ratio and perfusion index
  oled.setCursor(0, 20);
  oled.print("R ");
  if (r.rValid) oled.print(r.rRatio, 3); else oled.print("--");
  oled.print("  PI ");
  oled.print(r.pi, 1);
  oled.print("%");

  // waveform strip (y = 34..62)
  if (!r.settling && r.waveAmp > 1) {
    float scale = 13.0f / r.waveAmp;
    int prevY = -1;
    for (int x = 0; x < 128; x++) {
      float v = wave[(wavePos + x) % 128];
      int y = 48 - (int)(v * scale);  // Fixed syntax error here
      if (y < 34) y = 34;
      if (y > 62) y = 62;
      if (x > 0) oled.drawLine(x - 1, prevY, x, y, SSD1306_WHITE);
      prevY = y;
    }
  }
  oled.display();
}

void setup() {
  Serial.begin(115200);
  Wire.begin(21, 22);

  if (!sensor.begin(Wire, I2C_SPEED_FAST)) {
    Serial.println("ERROR: MAX30102 not found - check wiring");
    while (true) { delay(1000); }
  }
  sensor.setup(60, 4, 2, 200, 411, 4096);

  oledOK = oled.begin(SSD1306_SWITCHCAPVCC, OLED_ADDR);
  if (!oledOK) Serial.println("WARNING: OLED not found (try address 0x3D). Streaming only.");
  for (int k = 0; k < 128; k++) wave[k] = 0;
}

void loop() {
  sensor.check();
  while (sensor.available()) {
    uint32_t red = sensor.getFIFORed();
    uint32_t ir  = sensor.getFIFOIR();
    sensor.nextSample();
    uint32_t t = millis();

    if (STREAM_SERIAL) {
      Serial.print(t); Serial.print(',');
      Serial.print(red); Serial.print(',');
      Serial.println(ir);
    }
    ppg.update(red, ir, t);
    wave[wavePos] = ppg.latestWave();
    wavePos = (wavePos + 1) % 128;
  }

  if (oledOK && millis() - lastDraw >= 250) {
    lastDraw = millis();
    drawScreen();
  }
}