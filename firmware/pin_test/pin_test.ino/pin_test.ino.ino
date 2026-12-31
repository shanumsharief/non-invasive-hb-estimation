#include <Wire.h>

bool scanOn(int sda, int scl) {
  Wire.end();
  Wire.begin(sda, scl);
  bool any = false;
  for (byte a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) {
      Serial.printf("  Found device at 0x%02X (SDA=GPIO%d, SCL=GPIO%d)\n", a, sda, scl);
      any = true;
    }
  }
  return any;
}

void setup() {
  Serial.begin(115200);
  delay(1000);
}

void loop() {
  Serial.println("\n--- Pin levels (the sensor board should pull both HIGH) ---");
  Wire.end();
  pinMode(21, INPUT_PULLDOWN);
  pinMode(22, INPUT_PULLDOWN);
  delay(50);
  Serial.printf("GPIO21 reads %s\n", digitalRead(21) ? "HIGH" : "LOW");
  Serial.printf("GPIO22 reads %s\n", digitalRead(22) ? "HIGH" : "LOW");

  Serial.println("--- Scan with SDA=21, SCL=22 ---");
  bool a = scanOn(21, 22);
  Serial.println("--- Scan swapped: SDA=22, SCL=21 ---");
  bool b = scanOn(22, 21);
  if (!a && !b) Serial.println("Nothing found in either order");
  delay(3000);
}