/*
 * LIS3MDL Driver for BerryIMU v3
 * 
 * 3-axis Magnetometer
 */

#ifndef LIS3MDL_H
#define LIS3MDL_H

#include <Wire.h>

// LIS3MDL I2C Address (SA1 pin to GND = 0x1C, SA1 to VCC = 0x1E)
#define LIS3MDL_ADDRESS 0x1C

// LIS3MDL Register Addresses
#define LIS3MDL_WHO_AM_I    0x0F
#define LIS3MDL_CTRL_REG1   0x20
#define LIS3MDL_CTRL_REG2   0x21
#define LIS3MDL_CTRL_REG3   0x22
#define LIS3MDL_CTRL_REG4   0x23
#define LIS3MDL_CTRL_REG5   0x24
#define LIS3MDL_STATUS_REG  0x27
#define LIS3MDL_OUT_X_L     0x28
#define LIS3MDL_OUT_X_H     0x29
#define LIS3MDL_OUT_Y_L     0x2A
#define LIS3MDL_OUT_Y_H     0x2B
#define LIS3MDL_OUT_Z_L     0x2C
#define LIS3MDL_OUT_Z_H     0x2D
#define LIS3MDL_TEMP_OUT_L  0x2E
#define LIS3MDL_TEMP_OUT_H  0x2F

// WHO_AM_I expected value
#define LIS3MDL_WHO_AM_I_VALUE 0x3D

// Sensitivity: ±4 gauss = 6842 LSB/gauss
#define LIS3MDL_MAG_SENSITIVITY 0.0001461f  // gauss/LSB for ±4 gauss

// External sensor data variables (defined in main .ino file)
extern float magX, magY, magZ;

// Write a byte to a register
void writeLIS3MDL(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(LIS3MDL_ADDRESS);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

// Read a byte from a register
uint8_t readLIS3MDLByte(uint8_t reg) {
  Wire.beginTransmission(LIS3MDL_ADDRESS);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(LIS3MDL_ADDRESS, (uint8_t)1);
  return Wire.read();
}

// Read multiple bytes starting from a register
void readLIS3MDLBytes(uint8_t reg, uint8_t* buffer, uint8_t count) {
  Wire.beginTransmission(LIS3MDL_ADDRESS);
  Wire.write(reg | 0x80);  // Set MSB for auto-increment
  Wire.endTransmission(false);
  Wire.requestFrom(LIS3MDL_ADDRESS, count);
  for (uint8_t i = 0; i < count; i++) {
    buffer[i] = Wire.read();
  }
}

// Initialize the LIS3MDL
bool initLIS3MDL() {
  // Check WHO_AM_I register
  uint8_t whoami = readLIS3MDLByte(LIS3MDL_WHO_AM_I);
  Serial.print("LIS3MDL WHO_AM_I: 0x");
  Serial.println(whoami, HEX);
  
  if (whoami != LIS3MDL_WHO_AM_I_VALUE) {
    return false;
  }
  
  // CTRL_REG1: Temperature sensor enabled, High-performance mode (XY), ODR = 80Hz
  // TEMP_EN = 1, OM[1:0] = 11 (ultra-high performance), DO[2:0] = 111 (80Hz)
  // 1 11 111 0 0 = 0xFC
  writeLIS3MDL(LIS3MDL_CTRL_REG1, 0x7C);  // 0111 1100 - Ultra high perf XY, 80Hz, no self-test
  
  // CTRL_REG2: Full scale = ±4 gauss
  // FS[1:0] = 00 (±4 gauss)
  writeLIS3MDL(LIS3MDL_CTRL_REG2, 0x00);
  
  // CTRL_REG3: Continuous conversion mode
  // MD[1:0] = 00 (continuous)
  writeLIS3MDL(LIS3MDL_CTRL_REG3, 0x00);
  
  // CTRL_REG4: Z-axis ultra-high performance mode
  // OMZ[1:0] = 11 (ultra-high performance)
  writeLIS3MDL(LIS3MDL_CTRL_REG4, 0x0C);
  
  // CTRL_REG5: Block data update
  // BDU = 1
  writeLIS3MDL(LIS3MDL_CTRL_REG5, 0x40);
  
  return true;
}

// Read magnetometer data
void readLIS3MDL() {
  uint8_t buffer[6];
  
  // Read all 6 bytes of magnetometer data
  readLIS3MDLBytes(LIS3MDL_OUT_X_L, buffer, 6);
  
  // Parse magnetometer data
  int16_t rawMagX = (int16_t)(buffer[1] << 8 | buffer[0]);
  int16_t rawMagY = (int16_t)(buffer[3] << 8 | buffer[2]);
  int16_t rawMagZ = (int16_t)(buffer[5] << 8 | buffer[4]);
  
  // Convert to gauss
  magX = rawMagX * LIS3MDL_MAG_SENSITIVITY;
  magY = rawMagY * LIS3MDL_MAG_SENSITIVITY;
  magZ = rawMagZ * LIS3MDL_MAG_SENSITIVITY;
}

// Read magnetometer temperature (optional)
float readLIS3MDLTemperature() {
  uint8_t buffer[2];
  readLIS3MDLBytes(LIS3MDL_TEMP_OUT_L, buffer, 2);
  int16_t rawTemp = (int16_t)(buffer[1] << 8 | buffer[0]);
  // Temperature sensitivity: 8 LSB/°C
  return rawTemp / 8.0f + 25.0f;
}

#endif // LIS3MDL_H
