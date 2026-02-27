#!/usr/bin/env python3
"""
Excavator Arm Position Visualizer

Reads IMU data from ESP32 and visualizes the excavator arm position
in real-time using matplotlib 3D plotting.

Usage:
    python excavator_visualizer.py [--port /dev/cu.usbserial-0001] [--log data.csv]
"""

import serial
import json
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation
import argparse
import sys
import time
from collections import deque
from datetime import datetime

# Excavator arm dimensions (meters) - should match ESP32 config
BOOM_LENGTH = 2.5
STICK_LENGTH = 1.8  
BUCKET_LENGTH = 0.6

# For storing history
HISTORY_LENGTH = 200

class ExcavatorVisualizer:
    def __init__(self, port='/dev/cu.usbserial-0001', baudrate=115200, log_file=None):
        self.port = port
        self.baudrate = baudrate
        self.serial = None
        self.log_file = None
        
        # Current state
        self.boom_angle = 0.0
        self.swing_angle = 0.0
        self.roll_angle = 0.0
        self.pos_x = 0.0
        self.pos_y = 0.0
        self.pos_z = 0.0
        
        # History for plotting
        self.time_history = deque(maxlen=HISTORY_LENGTH)
        self.boom_history = deque(maxlen=HISTORY_LENGTH)
        self.swing_history = deque(maxlen=HISTORY_LENGTH)
        self.pos_x_history = deque(maxlen=HISTORY_LENGTH)
        self.pos_y_history = deque(maxlen=HISTORY_LENGTH)
        self.pos_z_history = deque(maxlen=HISTORY_LENGTH)
        
        # Setup logging
        if log_file:
            self.log_file = open(log_file, 'w')
            self.log_file.write("timestamp,boom,swing,roll,pos_x,pos_y,pos_z\n")
        
    def connect(self):
        """Connect to ESP32"""
        try:
            self.serial = serial.Serial(self.port, self.baudrate, timeout=0.1)
            time.sleep(2)  # Wait for ESP32 to reset
            self.serial.reset_input_buffer()
            print(f"Connected to {self.port}")
            return True
        except Exception as e:
            print(f"Error connecting to {self.port}: {e}")
            return False
    
    def send_command(self, cmd):
        """Send a command to ESP32"""
        if self.serial:
            self.serial.write(cmd.encode())
            
    def zero_position(self):
        """Zero the current position"""
        self.send_command('Z')
        print("Zeroing position...")
        
    def read_data(self):
        """Read and parse data from ESP32"""
        if not self.serial or not self.serial.in_waiting:
            return False
            
        try:
            line = self.serial.readline().decode('utf-8', errors='ignore').strip()
            if not line or not line.startswith('{'):
                return False
                
            data = json.loads(line)
            
            if 'boom' in data:
                self.boom_angle = data['boom']
                self.swing_angle = data['swing']
                self.roll_angle = data.get('roll', 0)
                
                if 'pos' in data:
                    self.pos_x = data['pos']['x']
                    self.pos_y = data['pos']['y']
                    self.pos_z = data['pos']['z']
                
                # Add to history
                t = data.get('t', time.time() * 1000) / 1000.0
                self.time_history.append(t)
                self.boom_history.append(self.boom_angle)
                self.swing_history.append(self.swing_angle)
                self.pos_x_history.append(self.pos_x)
                self.pos_y_history.append(self.pos_y)
                self.pos_z_history.append(self.pos_z)
                
                # Log to file
                if self.log_file:
                    self.log_file.write(f"{datetime.now().isoformat()},{self.boom_angle},{self.swing_angle},{self.roll_angle},{self.pos_x},{self.pos_y},{self.pos_z}\n")
                    self.log_file.flush()
                
                return True
                
        except (json.JSONDecodeError, KeyError, UnicodeDecodeError):
            pass
            
        return False
    
    def calculate_arm_points(self):
        """Calculate 3D points for arm visualization"""
        boom_rad = np.radians(self.boom_angle)
        swing_rad = np.radians(self.swing_angle)
        
        # Base/pivot point
        base = np.array([0, 0, 0])
        
        # Boom endpoint
        boom_end = np.array([
            BOOM_LENGTH * np.cos(boom_rad) * np.cos(swing_rad),
            BOOM_LENGTH * np.cos(boom_rad) * np.sin(swing_rad),
            BOOM_LENGTH * np.sin(boom_rad)
        ])
        
        # Stick endpoint (assuming stick angle = -45° relative to boom for visualization)
        stick_angle_rel = -45  # degrees relative to boom
        stick_angle_abs = boom_rad + np.radians(stick_angle_rel)
        stick_end = boom_end + np.array([
            STICK_LENGTH * np.cos(stick_angle_abs) * np.cos(swing_rad),
            STICK_LENGTH * np.cos(stick_angle_abs) * np.sin(swing_rad),
            STICK_LENGTH * np.sin(stick_angle_abs)
        ])
        
        # Bucket tip
        bucket_angle_rel = -90  # degrees relative to stick
        bucket_angle_abs = stick_angle_abs + np.radians(bucket_angle_rel)
        bucket_tip = stick_end + np.array([
            BUCKET_LENGTH * np.cos(bucket_angle_abs) * np.cos(swing_rad),
            BUCKET_LENGTH * np.cos(bucket_angle_abs) * np.sin(swing_rad),
            BUCKET_LENGTH * np.sin(bucket_angle_abs)
        ])
        
        return base, boom_end, stick_end, bucket_tip
    
    def close(self):
        """Clean up resources"""
        if self.serial:
            self.serial.close()
        if self.log_file:
            self.log_file.close()


def run_visualizer(port, log_file=None):
    """Run the real-time visualizer"""
    viz = ExcavatorVisualizer(port=port, log_file=log_file)
    
    if not viz.connect():
        sys.exit(1)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(14, 8))
    fig.suptitle('Excavator Arm Position Tracker', fontsize=14)
    
    # 3D arm visualization
    ax_3d = fig.add_subplot(2, 2, 1, projection='3d')
    ax_3d.set_xlabel('X (m)')
    ax_3d.set_ylabel('Y (m)')
    ax_3d.set_zlabel('Z (m)')
    ax_3d.set_title('Arm Position')
    
    # Boom angle history
    ax_boom = fig.add_subplot(2, 2, 2)
    ax_boom.set_ylabel('Boom Angle (°)')
    ax_boom.set_title('Boom Angle Over Time')
    ax_boom.grid(True)
    
    # Swing angle history  
    ax_swing = fig.add_subplot(2, 2, 3)
    ax_swing.set_ylabel('Swing Angle (°)')
    ax_swing.set_title('Swing Angle Over Time')
    ax_swing.grid(True)
    
    # Position trace (top view)
    ax_top = fig.add_subplot(2, 2, 4)
    ax_top.set_xlabel('X (m)')
    ax_top.set_ylabel('Y (m)')
    ax_top.set_title('Top View (Position Trace)')
    ax_top.set_aspect('equal')
    ax_top.grid(True)
    
    # Line objects for animation
    arm_line, = ax_3d.plot([], [], [], 'b-', linewidth=3, label='Arm')
    boom_line, = ax_3d.plot([], [], [], 'r-', linewidth=4, label='Boom')
    endpoint, = ax_3d.plot([], [], [], 'go', markersize=10, label='Endpoint')
    
    boom_plot, = ax_boom.plot([], [], 'b-')
    swing_plot, = ax_swing.plot([], [], 'r-')
    trace_plot, = ax_top.plot([], [], 'b-', alpha=0.5)
    current_pos, = ax_top.plot([], [], 'ro', markersize=8)
    
    # Set 3D axis limits
    max_reach = BOOM_LENGTH + STICK_LENGTH + BUCKET_LENGTH
    ax_3d.set_xlim(-max_reach, max_reach)
    ax_3d.set_ylim(-max_reach, max_reach)
    ax_3d.set_zlim(-1, max_reach)
    ax_3d.legend()
    
    # Set 2D axis limits
    ax_top.set_xlim(-max_reach, max_reach)
    ax_top.set_ylim(-max_reach, max_reach)
    
    # Text display for current values
    text_display = fig.text(0.02, 0.02, '', fontsize=10, family='monospace')
    
    def init():
        return arm_line, boom_line, endpoint, boom_plot, swing_plot, trace_plot, current_pos
    
    def update(frame):
        # Read multiple data points per frame for responsiveness
        for _ in range(10):
            viz.read_data()
        
        # Calculate arm points
        base, boom_end, stick_end, bucket_tip = viz.calculate_arm_points()
        
        # Update 3D plot
        arm_x = [base[0], boom_end[0], stick_end[0], bucket_tip[0]]
        arm_y = [base[1], boom_end[1], stick_end[1], bucket_tip[1]]
        arm_z = [base[2], boom_end[2], stick_end[2], bucket_tip[2]]
        
        arm_line.set_data_3d(arm_x[1:], arm_y[1:], arm_z[1:])
        boom_line.set_data_3d([base[0], boom_end[0]], [base[1], boom_end[1]], [base[2], boom_end[2]])
        endpoint.set_data_3d([boom_end[0]], [boom_end[1]], [boom_end[2]])
        
        # Update angle plots
        if len(viz.time_history) > 1:
            times = list(viz.time_history)
            t_start = times[0]
            rel_times = [(t - t_start) for t in times]
            
            boom_plot.set_data(rel_times, list(viz.boom_history))
            ax_boom.relim()
            ax_boom.autoscale_view()
            
            swing_plot.set_data(rel_times, list(viz.swing_history))
            ax_swing.relim()
            ax_swing.autoscale_view()
        
        # Update top view trace
        if len(viz.pos_x_history) > 0:
            trace_plot.set_data(list(viz.pos_x_history), list(viz.pos_y_history))
            current_pos.set_data([viz.pos_x], [viz.pos_y])
        
        # Update text display
        text_display.set_text(
            f'Boom: {viz.boom_angle:7.2f}°  |  Swing: {viz.swing_angle:7.2f}°  |  '
            f'Position: ({viz.pos_x:6.3f}, {viz.pos_y:6.3f}, {viz.pos_z:6.3f}) m'
        )
        
        return arm_line, boom_line, endpoint, boom_plot, swing_plot, trace_plot, current_pos
    
    # Key press handler
    def on_key(event):
        if event.key == 'z':
            viz.zero_position()
        elif event.key == 'r':
            viz.send_command('R')
            print("Reset calibration")
        elif event.key == 'q':
            plt.close()
    
    fig.canvas.mpl_connect('key_press_event', on_key)
    
    print("\nControls:")
    print("  Z - Zero current position")
    print("  R - Reset calibration")
    print("  Q - Quit")
    print()
    
    # Run animation
    ani = FuncAnimation(fig, update, init_func=init, interval=50, blit=False, cache_frame_data=False)
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.93, bottom=0.08)
    
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        viz.close()


def run_logger(port, output_file):
    """Simple data logger without visualization"""
    viz = ExcavatorVisualizer(port=port, log_file=output_file)
    
    if not viz.connect():
        sys.exit(1)
    
    print(f"Logging data to {output_file}")
    print("Press Ctrl+C to stop")
    
    try:
        count = 0
        while True:
            if viz.read_data():
                count += 1
                if count % 50 == 0:
                    print(f"\rLogged {count} samples | "
                          f"Boom: {viz.boom_angle:7.2f}° | "
                          f"Swing: {viz.swing_angle:7.2f}° | "
                          f"Pos: ({viz.pos_x:.2f}, {viz.pos_y:.2f}, {viz.pos_z:.2f})", end='')
    except KeyboardInterrupt:
        print(f"\n\nSaved {count} samples to {output_file}")
    finally:
        viz.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Excavator Arm Position Visualizer')
    parser.add_argument('--port', '-p', default='/dev/cu.usbserial-0001',
                        help='Serial port (default: /dev/cu.usbserial-0001)')
    parser.add_argument('--log', '-l', default=None,
                        help='Log data to CSV file')
    parser.add_argument('--log-only', action='store_true',
                        help='Log only, no visualization')
    
    args = parser.parse_args()
    
    if args.log_only and args.log:
        run_logger(args.port, args.log)
    else:
        run_visualizer(args.port, args.log)
