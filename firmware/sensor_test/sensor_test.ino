#include <Wire.h>
#include "MAX30105.h"

MAX30105 sensor;

void setup() {
  Serial.begin(115200);
  delay(1000);
  Wire.begin(21, 22);

  Serial.println("Scanning...");
  int found = 0;
  for (byte a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      Serial.print("Found device at 0x");
      Serial.println(a, HEX);
      found++;
    }
  }
  if (found == 0) Serial.println("No I2C devices found - check wiring/power");

  if (!sensor.begin(Wire, I2C_SPEED_STANDARD)) {
    Serial.println("MAX30102 NOT found");
    while (true) delay(1000);
  }
  Serial.println("MAX30102 found - LEDs on");
  sensor.setup(60, 4, 2, 200, 411, 4096);   // turns on Red + IR
}

void loop() {
  Serial.print("red=");
  Serial.print(sensor.getRed());
  Serial.print("  ir=");
  Serial.println(sensor.getIR());
  delay(200);
}