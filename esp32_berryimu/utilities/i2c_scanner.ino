/*
 * I2C Scanner for ESP32-S3
 * 
 * Use this sketch to verify your BerryIMU v3 is properly connected
 * and to find the I2C addresses of the sensors.
 * 
 * Expected addresses for BerryIMU v3:
 *   - LSM6DSL: 0x6A (or 0x6B)
 *   - LIS3MDL: 0x1C (or 0x1E)
 */

#include <Wire.h>

#define SDA_PIN 21
#define SCL_PIN 22

void setup() {
  Serial.begin(115200);
  while (!Serial) {
    delay(10);
  }
  
  Serial.println("\nI2C Scanner for ESP32-S3");
  Serial.println("========================");
  Serial.print("SDA Pin: GPIO ");
  Serial.println(SDA_PIN);
  Serial.print("SCL Pin: GPIO ");
  Serial.println(SCL_PIN);
  Serial.println();
  
  Wire.begin(SDA_PIN, SCL_PIN);
  Wire.setClock(100000); // 100kHz for scanning
}

void loop() {
  Serial.println("Scanning I2C bus...\n");
  
  int devicesFound = 0;
  
  for (uint8_t address = 1; address < 127; address++) {
    Wire.beginTransmission(address);
    uint8_t error = Wire.endTransmission();
    
    if (error == 0) {
      Serial.print("Device found at address 0x");
      if (address < 16) {
        Serial.print("0");
      }
      Serial.print(address, HEX);
      
      // Identify known BerryIMU v3 devices
      if (address == 0x6A || address == 0x6B) {
        Serial.print(" - LSM6DSL (Accel/Gyro)");
      } else if (address == 0x1C || address == 0x1E) {
        Serial.print(" - LIS3MDL (Magnetometer)");
      }
      
      Serial.println();
      devicesFound++;
    } else if (error == 4) {
      Serial.print("Unknown error at address 0x");
      if (address < 16) {
        Serial.print("0");
      }
      Serial.println(address, HEX);
    }
  }
  
  Serial.println();
  if (devicesFound == 0) {
    Serial.println("No I2C devices found!");
    Serial.println("\nTroubleshooting:");
    Serial.println("1. Check wiring (SDA -> GPIO 21, SCL -> GPIO 22)");
    Serial.println("2. Verify VCC is connected to 3.3V");
    Serial.println("3. Verify GND is connected");
    Serial.println("4. Check for loose connections");
  } else {
    Serial.print("Found ");
    Serial.print(devicesFound);
    Serial.println(" device(s)");
    
    if (devicesFound >= 2) {
      Serial.println("\nBerryIMU v3 appears to be connected correctly!");
    }
  }
  
  Serial.println("\n-----------------------------------");
  Serial.println("Scanning again in 5 seconds...\n");
  delay(5000);
}
