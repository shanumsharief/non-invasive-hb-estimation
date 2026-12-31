#include <Wire.h>

void setup() {
  Serial.begin(115200);
  delay(1000);
  Wire.begin(21, 22);
}

void loop() {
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
  if (found == 0) Serial.println("No devices found");
  Serial.println("Done\n");
  delay(3000);
}