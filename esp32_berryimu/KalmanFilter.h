/*
 * Kalman Filter for IMU Sensor Fusion
 * 
 * Optimized for excavator arm tracking with configurable parameters
 * for different movement characteristics.
 * 
 * The filter combines:
 * - Accelerometer angle measurements (absolute but noisy)
 * - Gyroscope rate measurements (smooth but drifts)
 * 
 * For excavator applications:
 * - Use lower Q values for smoother, slower-responding output
 * - Increase Q for faster, more responsive tracking
 */

#ifndef KALMAN_FILTER_H
#define KALMAN_FILTER_H

class KalmanFilter {
public:
  KalmanFilter() {
    // Default values tuned for excavator arm movements
    // Excavator arms move slowly and deliberately, so we use
    // lower process noise for smoother output
    
    Q_angle = 0.0005f;   // Process noise for angle (low = smoother)
    Q_bias = 0.001f;     // Process noise for gyro bias estimation
    R_measure = 0.05f;   // Measurement noise (accelerometer variance)
    
    angle = 0.0f;
    bias = 0.0f;
    rate = 0.0f;
    
    // Initialize covariance matrix
    P[0][0] = 1.0f;  // Start with some uncertainty
    P[0][1] = 0.0f;
    P[1][0] = 0.0f;
    P[1][1] = 1.0f;
  }
  
  /*
   * Update the Kalman filter with new measurements
   * 
   * @param newAngle - Angle from accelerometer (degrees)
   * @param newRate  - Angular rate from gyroscope (degrees/sec)
   * @param dt       - Time step (seconds)
   * @return         - Filtered angle estimate (degrees)
   */
  float update(float newAngle, float newRate, float dt) {
    // Clamp dt to reasonable values to prevent numerical issues
    if (dt < 0.0001f) dt = 0.0001f;
    if (dt > 0.5f) dt = 0.5f;
    
    // ========== PREDICTION STEP ==========
    
    // Predict angle using gyroscope
    // angle_predicted = angle + dt * (gyro_rate - gyro_bias)
    rate = newRate - bias;
    angle += dt * rate;
    
    // Predict error covariance
    // P = F * P * F' + Q
    // where F = [1, -dt; 0, 1]
    P[0][0] += dt * (dt * P[1][1] - P[0][1] - P[1][0] + Q_angle);
    P[0][1] -= dt * P[1][1];
    P[1][0] -= dt * P[1][1];
    P[1][1] += Q_bias * dt;
    
    // ========== UPDATE STEP ==========
    
    // Calculate innovation (measurement residual)
    // y = measurement - predicted
    float y = newAngle - angle;
    
    // Handle angle wraparound for swing angle
    // Keep innovation in [-180, 180] range
    while (y > 180.0f) y -= 360.0f;
    while (y < -180.0f) y += 360.0f;
    
    // Calculate innovation covariance
    // S = H * P * H' + R (where H = [1, 0])
    float S = P[0][0] + R_measure;
    
    // Calculate Kalman gain
    // K = P * H' * inv(S)
    float K[2];
    K[0] = P[0][0] / S;
    K[1] = P[1][0] / S;
    
    // Update state estimate
    // x = x + K * y
    angle += K[0] * y;
    bias += K[1] * y;
    
    // Update error covariance
    // P = (I - K * H) * P
    float P00_temp = P[0][0];
    float P01_temp = P[0][1];
    
    P[0][0] -= K[0] * P00_temp;
    P[0][1] -= K[0] * P01_temp;
    P[1][0] -= K[1] * P00_temp;
    P[1][1] -= K[1] * P01_temp;
    
    return angle;
  }
  
  // ========== CONFIGURATION ==========
  
  // Set the current angle (for initialization or reset)
  void setAngle(float newAngle) {
    angle = newAngle;
  }
  
  // Set process noise for angle
  // Lower = smoother, slower response (good for excavators)
  // Higher = noisier, faster response
  void setQangle(float q) {
    Q_angle = q;
  }
  
  // Set process noise for gyro bias
  void setQbias(float q) {
    Q_bias = q;
  }
  
  // Set measurement noise (accelerometer variance)
  // Lower = trust accelerometer more
  // Higher = trust gyroscope more
  void setRmeasure(float r) {
    R_measure = r;
  }
  
  // ========== GETTERS ==========
  
  float getAngle() const { return angle; }
  float getBias() const { return bias; }
  float getRate() const { return rate; }
  
  // Get current filter parameters
  float getQangle() const { return Q_angle; }
  float getQbias() const { return Q_bias; }
  float getRmeasure() const { return R_measure; }

private:
  // Kalman filter parameters
  float Q_angle;    // Process noise variance for angle
  float Q_bias;     // Process noise variance for gyro bias
  float R_measure;  // Measurement noise variance
  
  // State variables
  float angle;      // Current angle estimate (degrees)
  float bias;       // Current gyro bias estimate (degrees/sec)
  float rate;       // Current unbiased rate (degrees/sec)
  
  // Error covariance matrix
  float P[2][2];
};

#endif // KALMAN_FILTER_H
