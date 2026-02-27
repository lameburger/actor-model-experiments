/*
 * ESP32 BerryIMU v3 - Excavator 3-IMU Arm Tracker
 * 
 * Three IMUs for proper relative angle measurement:
 *   - Body IMU:  Reference for chassis tilt
 *   - Boom IMU:  Boom angle relative to body
 *   - Stick IMU: Stick angle relative to boom
 * 
 * Wiring:
 *   BOOM:  SDA=GPIO21, SCL=GPIO22 (bottom mount, X toward bucket)
 *   STICK: SDA=GPIO19, SCL=GPIO18 (same orientation as boom)
 *   BODY:  SDA=GPIO12, SCL=GPIO13 (upside down vs boom)
 */

#include <Wire.h>
#include <SoftWire.h>
#include <AsyncDelay.h>

// ============== PIN CONFIGURATION ==============

#define BOOM_SDA  21
#define BOOM_SCL  22
#define STICK_SDA 19
#define STICK_SCL 18
#define BODY_SDA  12
#define BODY_SCL  13

// Hardware I2C buses
TwoWire WireBoom = TwoWire(0);
TwoWire WireStick = TwoWire(1);

// Software I2C for body
char swBuffer[32];
SoftWire WireBody(BODY_SDA, BODY_SCL);

// ============== SENSOR CONFIG ==============

#define LSM6DSL_ADDR    0x6A
#define LSM6DSL_WHO_AM_I 0x0F
#define LSM6DSL_CTRL1_XL 0x10
#define LSM6DSL_CTRL2_G  0x11
#define LSM6DSL_CTRL3_C  0x12
#define LSM6DSL_OUTX_L_G 0x22

#define ACC_SENS  0.000061f
#define GYRO_SENS 0.00875f

// ============== KALMAN FILTER ==============

class KalmanFilter {
public:
  float Q_angle = 0.0005f, Q_bias = 0.001f, R_measure = 0.05f;
  float angle = 0, bias = 0, rate = 0;
  float P[2][2] = {{1,0},{0,1}};
  
  float update(float newAngle, float newRate, float dt) {
    if (dt < 0.0001f) dt = 0.0001f;
    rate = newRate - bias;
    angle += dt * rate;
    P[0][0] += dt * (dt * P[1][1] - P[0][1] - P[1][0] + Q_angle);
    P[0][1] -= dt * P[1][1];
    P[1][0] -= dt * P[1][1];
    P[1][1] += Q_bias * dt;
    float y = newAngle - angle;
    while (y > 180) y -= 360;
    while (y < -180) y += 360;
    float S = P[0][0] + R_measure;
    float K[2] = {P[0][0]/S, P[1][0]/S};
    angle += K[0] * y;
    bias += K[1] * y;
    float P00 = P[0][0], P01 = P[0][1];
    P[0][0] -= K[0] * P00;
    P[0][1] -= K[0] * P01;
    P[1][0] -= K[1] * P00;
    P[1][1] -= K[1] * P01;
    return angle;
  }
  void setAngle(float a) { angle = a; }
};

// ============== GLOBALS ==============

float boomAccX, boomAccY, boomAccZ, boomGyroY;
float stickAccX, stickAccY, stickAccZ, stickGyroY;
float bodyAccX, bodyAccY, bodyAccZ, bodyGyroY;

float boomAbsAngle, stickAbsAngle, bodyAbsAngle;
float boomRelAngle, stickRelAngle, bodyTilt;

KalmanFilter kalmanBoom, kalmanStick, kalmanBody;

float boomGyroOff = 0, stickGyroOff = 0, bodyGyroOff = 0;
float boomAngleOff = 0, stickAngleOff = 0;

unsigned long prevTime = 0, lastOut = 0;
float dt = 0;
const unsigned long outInterval = 20; // 50Hz

bool boomOK = false, stickOK = false, bodyOK = false;

// ============== I2C HELPERS ==============

// Hardware I2C
void hwWriteReg(TwoWire &w, uint8_t addr, uint8_t reg, uint8_t val) {
  w.beginTransmission(addr);
  w.write(reg);
  w.write(val);
  w.endTransmission();
}

uint8_t hwReadReg(TwoWire &w, uint8_t addr, uint8_t reg) {
  w.beginTransmission(addr);
  w.write(reg);
  w.endTransmission(false);
  w.requestFrom(addr, (uint8_t)1);
  return w.read();
}

void hwReadBytes(TwoWire &w, uint8_t addr, uint8_t reg, uint8_t *buf, uint8_t len) {
  w.beginTransmission(addr);
  w.write(reg);
  w.endTransmission(false);
  w.requestFrom(addr, len);
  for (uint8_t i = 0; i < len; i++) buf[i] = w.read();
}

// Software I2C
void swWriteReg(SoftWire &w, uint8_t addr, uint8_t reg, uint8_t val) {
  w.beginTransmission(addr);
  w.write(reg);
  w.write(val);
  w.endTransmission();
}

uint8_t swReadReg(SoftWire &w, uint8_t addr, uint8_t reg) {
  w.beginTransmission(addr);
  w.write(reg);
  w.endTransmission(false);
  w.requestFrom(addr, (uint8_t)1);
  return w.read();
}

void swReadBytes(SoftWire &w, uint8_t addr, uint8_t reg, uint8_t *buf, uint8_t len) {
  w.beginTransmission(addr);
  w.write(reg);
  w.endTransmission(false);
  w.requestFrom(addr, len);
  for (uint8_t i = 0; i < len; i++) buf[i] = w.read();
}

// ============== INIT IMUs ==============

bool initHwIMU(TwoWire &w, const char* name) {
  uint8_t who = hwReadReg(w, LSM6DSL_ADDR, LSM6DSL_WHO_AM_I);
  Serial.print("{\"init\":\""); Serial.print(name);
  Serial.print("\",\"id\":\"0x"); Serial.print(who, HEX);
  Serial.print("\",\"ok\":");
  if (who != 0x6A) { Serial.println("false}"); return false; }
  hwWriteReg(w, LSM6DSL_ADDR, LSM6DSL_CTRL1_XL, 0x40);
  hwWriteReg(w, LSM6DSL_ADDR, LSM6DSL_CTRL2_G, 0x40);
  hwWriteReg(w, LSM6DSL_ADDR, LSM6DSL_CTRL3_C, 0x44);
  Serial.println("true}");
  return true;
}

bool initSwIMU(SoftWire &w, const char* name) {
  uint8_t who = swReadReg(w, LSM6DSL_ADDR, LSM6DSL_WHO_AM_I);
  Serial.print("{\"init\":\""); Serial.print(name);
  Serial.print("\",\"id\":\"0x"); Serial.print(who, HEX);
  Serial.print("\",\"ok\":");
  if (who != 0x6A) { Serial.println("false}"); return false; }
  swWriteReg(w, LSM6DSL_ADDR, LSM6DSL_CTRL1_XL, 0x40);
  swWriteReg(w, LSM6DSL_ADDR, LSM6DSL_CTRL2_G, 0x40);
  swWriteReg(w, LSM6DSL_ADDR, LSM6DSL_CTRL3_C, 0x44);
  Serial.println("true}");
  return true;
}

// ============== READ IMUs ==============

void readHwIMU(TwoWire &w, float &aX, float &aY, float &aZ, float &gY, bool bottom, bool upside) {
  uint8_t buf[12];
  hwReadBytes(w, LSM6DSL_ADDR, LSM6DSL_OUTX_L_G, buf, 12);
  int16_t rGY = (int16_t)(buf[3]<<8|buf[2]);
  int16_t rAX = (int16_t)(buf[7]<<8|buf[6]);
  int16_t rAY = (int16_t)(buf[9]<<8|buf[8]);
  int16_t rAZ = (int16_t)(buf[11]<<8|buf[10]);
  aX = rAX * ACC_SENS;
  aY = rAY * ACC_SENS;
  aZ = rAZ * ACC_SENS;
  gY = rGY * GYRO_SENS;
  if (bottom) { aZ = -aZ; aY = -aY; gY = -gY; }
  if (upside) { aZ = -aZ; aY = -aY; gY = -gY; }
}

void readSwIMU(SoftWire &w, float &aX, float &aY, float &aZ, float &gY, bool bottom, bool upside) {
  uint8_t buf[12];
  swReadBytes(w, LSM6DSL_ADDR, LSM6DSL_OUTX_L_G, buf, 12);
  int16_t rGY = (int16_t)(buf[3]<<8|buf[2]);
  int16_t rAX = (int16_t)(buf[7]<<8|buf[6]);
  int16_t rAY = (int16_t)(buf[9]<<8|buf[8]);
  int16_t rAZ = (int16_t)(buf[11]<<8|buf[10]);
  aX = rAX * ACC_SENS;
  aY = rAY * ACC_SENS;
  aZ = rAZ * ACC_SENS;
  gY = rGY * GYRO_SENS;
  if (bottom) { aZ = -aZ; aY = -aY; gY = -gY; }
  if (upside) { aZ = -aZ; aY = -aY; gY = -gY; }
}

float calcPitch(float aX, float aY, float aZ) {
  return atan2(-aX, sqrt(aY*aY + aZ*aZ)) * RAD_TO_DEG;
}

// ============== CALIBRATION ==============

void calibrateGyros() {
  Serial.println("{\"status\":\"calibrating\"}");
  float sB=0, sS=0, sY=0;
  int n = 200;
  for (int i = 0; i < n; i++) {
    if (boomOK) { readHwIMU(WireBoom, boomAccX, boomAccY, boomAccZ, boomGyroY, true, false); sB += boomGyroY; }
    if (stickOK) { readHwIMU(WireStick, stickAccX, stickAccY, stickAccZ, stickGyroY, true, false); sS += stickGyroY; }
    if (bodyOK) { readSwIMU(WireBody, bodyAccX, bodyAccY, bodyAccZ, bodyGyroY, true, true); sY += bodyGyroY; }
    delay(5);
  }
  boomGyroOff = sB/n;
  stickGyroOff = sS/n;
  bodyGyroOff = sY/n;
  Serial.println("{\"status\":\"calibrated\"}");
}

void zeroAngles() {
  Serial.println("{\"status\":\"zeroing\"}");
  float sB=0, sS=0;
  int n = 50;
  for (int i = 0; i < n; i++) {
    if (boomOK) { readHwIMU(WireBoom, boomAccX, boomAccY, boomAccZ, boomGyroY, true, false); sB += calcPitch(boomAccX, boomAccY, boomAccZ); }
    if (stickOK) { readHwIMU(WireStick, stickAccX, stickAccY, stickAccZ, stickGyroY, true, false); sS += calcPitch(stickAccX, stickAccY, stickAccZ); }
    delay(20);
  }
  boomAngleOff = sB/n;
  stickAngleOff = sS/n;
  Serial.print("{\"zeroed\":{\"boom\":"); Serial.print(boomAngleOff,1);
  Serial.print(",\"stick\":"); Serial.print(stickAngleOff,1); Serial.println("}}");
}

// ============== SETUP ==============

void setup() {
  Serial.begin(115200);
  while (!Serial && millis() < 2000);
  
  Serial.println("{\"device\":\"Excavator 3-IMU\"}");
  
  // Init hardware I2C
  WireBoom.begin(BOOM_SDA, BOOM_SCL);
  WireBoom.setClock(400000);
  WireStick.begin(STICK_SDA, STICK_SCL);
  WireStick.setClock(400000);
  
  delay(100);
  
  // Init IMUs (boom and stick only for now)
  boomOK = initHwIMU(WireBoom, "boom");
  stickOK = initHwIMU(WireStick, "stick");
  
  // Body IMU disabled - software I2C causing issues
  // TODO: Test SoftWire separately
  bodyOK = false;
  Serial.println("{\"init\":\"body\",\"ok\":false,\"note\":\"disabled\"}");
  
  if (!boomOK && !stickOK && !bodyOK) {
    Serial.println("{\"error\":\"No IMUs found!\"}");
    while(1) delay(1000);
  }
  
  calibrateGyros();
  
  kalmanBoom.setAngle(0);
  kalmanStick.setAngle(0);
  kalmanBody.setAngle(0);
  
  prevTime = micros();
  lastOut = millis();
  
  Serial.println("{\"ready\":true,\"cmds\":\"Z=zero\"}");
}

// ============== LOOP ==============

void loop() {
  unsigned long now = micros();
  dt = (now - prevTime) / 1000000.0f;
  prevTime = now;
  
  // Read boom
  if (boomOK) {
    readHwIMU(WireBoom, boomAccX, boomAccY, boomAccZ, boomGyroY, true, false);
    boomGyroY -= boomGyroOff;
    boomAbsAngle = kalmanBoom.update(calcPitch(boomAccX, boomAccY, boomAccZ), boomGyroY, dt);
  }
  
  // Read stick
  if (stickOK) {
    readHwIMU(WireStick, stickAccX, stickAccY, stickAccZ, stickGyroY, true, false);
    stickGyroY -= stickGyroOff;
    stickAbsAngle = kalmanStick.update(calcPitch(stickAccX, stickAccY, stickAccZ), stickGyroY, dt);
  }
  
  // Read body
  if (bodyOK) {
    readSwIMU(WireBody, bodyAccX, bodyAccY, bodyAccZ, bodyGyroY, true, true);
    bodyGyroY -= bodyGyroOff;
    bodyAbsAngle = kalmanBody.update(calcPitch(bodyAccX, bodyAccY, bodyAccZ), bodyGyroY, dt);
  }
  
  // Calculate relative angles
  bodyTilt = bodyOK ? bodyAbsAngle : 0;
  boomRelAngle = -(boomAbsAngle - bodyTilt - boomAngleOff);
  stickRelAngle = -(stickAbsAngle - boomAbsAngle - stickAngleOff);
  
  // Commands
  if (Serial.available()) {
    char c = toupper(Serial.read());
    if (c == 'Z') zeroAngles();
  }
  
  // Output
  if (millis() - lastOut >= outInterval) {
    lastOut = millis();
    Serial.print("{\"t\":"); Serial.print(millis());
    Serial.print(",\"boom\":"); Serial.print(boomRelAngle, 1);
    Serial.print(",\"stick\":"); Serial.print(stickRelAngle, 1);
    if (bodyOK) { Serial.print(",\"body\":"); Serial.print(bodyTilt, 1); }
    Serial.println("}");
  }
}
