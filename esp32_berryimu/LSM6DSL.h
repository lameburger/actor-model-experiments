/*
 * LSM6DSL Driver for BerryIMU v3
 * 
 * 6-axis IMU: Accelerometer + Gyroscope
 */

#ifndef LSM6DSL_H
#define LSM6DSL_H

#include <Wire.h>

// LSM6DSL I2C Address (SA0 pin to GND = 0x6A, SA0 to VCC = 0x6B)
#define LSM6DSL_ADDRESS 0x6A

// LSM6DSL Register Addresses
#define LSM6DSL_WHO_AM_I        0x0F
#define LSM6DSL_CTRL1_XL        0x10  // Accelerometer control
#define LSM6DSL_CTRL2_G         0x11  // Gyroscope control
#define LSM6DSL_CTRL3_C         0x12  // Control register 3
#define LSM6DSL_CTRL4_C         0x13  // Control register 4
#define LSM6DSL_CTRL5_C         0x14  // Control register 5
#define LSM6DSL_CTRL6_C         0x15  // Control register 6
#define LSM6DSL_CTRL7_G         0x16  // Gyroscope control 7
#define LSM6DSL_CTRL8_XL        0x17  // Accelerometer control 8

#define LSM6DSL_OUT_TEMP_L      0x20
#define LSM6DSL_OUT_TEMP_H      0x21
#define LSM6DSL_OUTX_L_G        0x22  // Gyroscope X low byte
#define LSM6DSL_OUTX_H_G        0x23
#define LSM6DSL_OUTY_L_G        0x24
#define LSM6DSL_OUTY_H_G        0x25
#define LSM6DSL_OUTZ_L_G        0x26
#define LSM6DSL_OUTZ_H_G        0x27
#define LSM6DSL_OUTX_L_XL       0x28  // Accelerometer X low byte
#define LSM6DSL_OUTX_H_XL       0x29
#define LSM6DSL_OUTY_L_XL       0x2A
#define LSM6DSL_OUTY_H_XL       0x2B
#define LSM6DSL_OUTZ_L_XL       0x2C
#define LSM6DSL_OUTZ_H_XL       0x2D

// WHO_AM_I expected value
#define LSM6DSL_WHO_AM_I_VALUE  0x6A

// Sensitivity values
// Accelerometer: ±2g = 0.061 mg/LSB
// Gyroscope: ±245 dps = 8.75 mdps/LSB
#define LSM6DSL_ACC_SENSITIVITY   0.000061f  // g/LSB for ±2g
#define LSM6DSL_GYRO_SENSITIVITY  0.00875f   // dps/LSB for ±245 dps

// External sensor data variables (defined in main .ino file)
extern float accX, accY, accZ;
extern float gyroX, gyroY, gyroZ;

// Write a byte to a register
void writeLSM6DSL(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(LSM6DSL_ADDRESS);
  Wire.write(reg);
  Wire.write(value);
  Wire.endTransmission();
}

// Read a byte from a register
uint8_t readLSM6DSLByte(uint8_t reg) {
  Wire.beginTransmission(LSM6DSL_ADDRESS);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(LSM6DSL_ADDRESS, (uint8_t)1);
  return Wire.read();
}

// Read multiple bytes starting from a register
void readLSM6DSLBytes(uint8_t reg, uint8_t* buffer, uint8_t count) {
  Wire.beginTransmission(LSM6DSL_ADDRESS);
  Wire.write(reg);
  Wire.endTransmission(false);
  Wire.requestFrom(LSM6DSL_ADDRESS, count);
  for (uint8_t i = 0; i < count; i++) {
    buffer[i] = Wire.read();
  }
}

// Initialize the LSM6DSL
bool initLSM6DSL() {
  // Check WHO_AM_I register
  uint8_t whoami = readLSM6DSLByte(LSM6DSL_WHO_AM_I);
  Serial.print("LSM6DSL WHO_AM_I: 0x");
  Serial.println(whoami, HEX);
  
  if (whoami != LSM6DSL_WHO_AM_I_VALUE) {
    return false;
  }
  
  // Configure accelerometer
  // CTRL1_XL: ODR = 104Hz, FS = ±2g, BW = 50Hz
  // 0100 00 00 = 0x40
  // ODR_XL[3:0] = 0100 (104 Hz)
  // FS_XL[1:0] = 00 (±2g)
  // LPF1_BW_SEL = 0
  // BW0_XL = 0
  writeLSM6DSL(LSM6DSL_CTRL1_XL, 0x40);
  
  // Configure gyroscope
  // CTRL2_G: ODR = 104Hz, FS = 245 dps
  // 0100 00 0 0 = 0x40
  // ODR_G[3:0] = 0100 (104 Hz)
  // FS_G[1:0] = 00 (245 dps)
  // FS_125 = 0
  writeLSM6DSL(LSM6DSL_CTRL2_G, 0x40);
  
  // CTRL3_C: Enable block data update, auto-increment
  // BDU = 1, IF_INC = 1
  writeLSM6DSL(LSM6DSL_CTRL3_C, 0x44);
  
  return true;
}

// Read accelerometer and gyroscope data
void readLSM6DSL() {
  uint8_t buffer[12];
  
  // Read all 12 bytes starting from OUTX_L_G (gyro + accel data)
  readLSM6DSLBytes(LSM6DSL_OUTX_L_G, buffer, 12);
  
  // Parse gyroscope data (first 6 bytes)
  int16_t rawGyroX = (int16_t)(buffer[1] << 8 | buffer[0]);
  int16_t rawGyroY = (int16_t)(buffer[3] << 8 | buffer[2]);
  int16_t rawGyroZ = (int16_t)(buffer[5] << 8 | buffer[4]);
  
  // Parse accelerometer data (next 6 bytes)
  int16_t rawAccX = (int16_t)(buffer[7] << 8 | buffer[6]);
  int16_t rawAccY = (int16_t)(buffer[9] << 8 | buffer[8]);
  int16_t rawAccZ = (int16_t)(buffer[11] << 8 | buffer[10]);
  
  // Convert to physical units
  // Accelerometer: g
  accX = rawAccX * LSM6DSL_ACC_SENSITIVITY;
  accY = rawAccY * LSM6DSL_ACC_SENSITIVITY;
  accZ = rawAccZ * LSM6DSL_ACC_SENSITIVITY;
  
  // Gyroscope: degrees per second
  gyroX = rawGyroX * LSM6DSL_GYRO_SENSITIVITY;
  gyroY = rawGyroY * LSM6DSL_GYRO_SENSITIVITY;
  gyroZ = rawGyroZ * LSM6DSL_GYRO_SENSITIVITY;
}

// Read temperature (optional)
float readLSM6DSLTemperature() {
  uint8_t buffer[2];
  readLSM6DSLBytes(LSM6DSL_OUT_TEMP_L, buffer, 2);
  int16_t rawTemp = (int16_t)(buffer[1] << 8 | buffer[0]);
  // Temperature sensitivity: 256 LSB/°C, offset at 25°C
  return 25.0f + (rawTemp / 256.0f);
}

#endif // LSM6DSL_H
