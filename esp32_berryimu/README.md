# ESP32-S3 BerryIMU v3 Reader with Kalman Filter

This project reads data from a BerryIMU v3 connected to an ESP32-S3 and applies Kalman filtering for smooth orientation estimation.

## Hardware Setup

### BerryIMU v3 Sensors
- **LSM6DSL**: 6-axis IMU (Accelerometer + Gyroscope)
- **LIS3MDL**: 3-axis Magnetometer

### Wiring

| BerryIMU v3 | ESP32-S3 |
|-------------|----------|
| VCC         | 3.3V     |
| GND         | GND      |
| SDA         | GPIO 21  |
| SCL         | GPIO 22  |

## Software Setup

### Arduino IDE

1. Install Arduino IDE (2.x recommended)
2. Add ESP32 board support:
   - Go to **File > Preferences**
   - Add to "Additional boards manager URLs":
     ```
     https://raw.githubusercontent.com/espressif/arduino-esp32/gh-pages/package_esp32_index.json
     ```
3. Install ESP32 boards:
   - Go to **Tools > Board > Boards Manager**
   - Search for "esp32" and install "esp32 by Espressif Systems"
4. Select your board:
   - **Tools > Board > ESP32S3 Dev Module**
5. Select the correct port:
   - **Tools > Port > (your ESP32-S3 port)**

### PlatformIO (Alternative)

Create a `platformio.ini` file:

```ini
[env:esp32-s3]
platform = espressif32
board = esp32-s3-devkitc-1
framework = arduino
monitor_speed = 115200
```

## Files

- `esp32_berryimu.ino` - Main sketch
- `KalmanFilter.h` - Kalman filter implementation
- `LSM6DSL.h` - Accelerometer/Gyroscope driver
- `LIS3MDL.h` - Magnetometer driver

## Kalman Filter

The Kalman filter fuses accelerometer and gyroscope data to provide smooth, drift-free orientation estimates. The filter:

1. **Predicts** the next angle using gyroscope rate integration
2. **Updates** the estimate using accelerometer angle measurements
3. **Estimates gyro bias** to compensate for sensor drift

### Tuning Parameters

In `KalmanFilter.h`, you can adjust:

- `Q_angle` (default: 0.001) - Process noise for accelerometer. Increase if accelerometer is trusted more.
- `Q_bias` (default: 0.003) - Process noise for gyro bias estimation.
- `R_measure` (default: 0.03) - Measurement noise. Increase if accelerometer is noisy.

## Serial Output

The program outputs CSV data at ~100Hz:

```
Roll,Pitch,Yaw,AccX,AccY,AccZ,GyroX,GyroY,GyroZ,MagX,MagY,MagZ
```

- **Roll, Pitch, Yaw**: Kalman-filtered orientation angles (degrees)
- **AccX, AccY, AccZ**: Accelerometer readings (g)
- **GyroX, GyroY, GyroZ**: Gyroscope readings (degrees/sec)
- **MagX, MagY, MagZ**: Magnetometer readings (gauss)

## Troubleshooting

### Sensor Not Detected

1. Check wiring connections
2. Verify I2C addresses:
   - LSM6DSL: 0x6A (or 0x6B if SA0 pin is high)
   - LIS3MDL: 0x1C (or 0x1E if SA1 pin is high)
3. Run an I2C scanner to verify communication

### Noisy Readings

1. Ensure stable power supply
2. Keep sensor away from magnetic interference
3. Adjust Kalman filter parameters
4. Add decoupling capacitors if needed

### Drift Issues

1. Re-run gyro calibration (keep sensor still during startup)
2. Perform magnetometer calibration (hard/soft iron compensation)
3. Adjust `Q_bias` parameter

## I2C Scanner

Add this to your setup() to scan for I2C devices:

```cpp
void scanI2C() {
  Serial.println("Scanning I2C bus...");
  for (uint8_t addr = 1; addr < 127; addr++) {
    Wire.beginTransmission(addr);
    if (Wire.endTransmission() == 0) {
      Serial.print("Found device at 0x");
      Serial.println(addr, HEX);
    }
  }
}
```

## License

MIT License
