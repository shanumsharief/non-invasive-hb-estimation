#include <Wire.h>
#include "MAX30105.h"

MAX30105 particleSensor;

long sampleCount = 0;  // timestamp counter

void setup()
{
  Serial.begin(115200);

  // ESP32 I2C pins
  Wire.begin(21, 22);

  // Initialize sensor
  if (!particleSensor.begin(Wire, I2C_SPEED_FAST))
  {
    Serial.println("MAX30102 not found");
    while (1);
  }

  // Sensor configuration — explicit settings to ensure Red + IR LEDs turn on
  // ledBrightness=60, sampleAverage=4, ledMode=2 (Red+IR), sampleRate=400, pulseWidth=411, adcRange=4096
  particleSensor.setup(60, 4, 2, 400, 411, 4096);

  // Print CSV header so Python knows the column names
  Serial.println("timestamp,red,ir");
}

void loop()
{
  long irValue  = particleSensor.getIR();
  long redValue = particleSensor.getRed();

  // Only print if finger is actually on the sensor (IR > 50000 means contact)
  if (irValue > 50000)
  {
    Serial.print(sampleCount);
    Serial.print(",");
    Serial.print(redValue);
    Serial.print(",");
    Serial.println(irValue);
    sampleCount++;
  }
  else
  {
    // Finger not detected — reset counter so each session starts fresh
    sampleCount = 0;
    Serial.println("0,0,0");  // placeholder so Python doesn't hang
  }

  delay(20);  // ~50 samples per second
}
