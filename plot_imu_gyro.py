#!/usr/bin/env python3
"""
Plot IMU gyroscope data from a single file (JSON or TXT format).

Supported formats:
  - TXT: Space-separated columns with headers
         Frame # Time [s] ACC ML [g] ACC AP [g] ACC SI [g] GYR ML [deg/s] GYR AP [deg/s] GYR SI [deg/s] ...
  - JSON: {'imu_data': [{'gyro': {'x': ..., 'y': ..., 'z': ...}}, ...]}

SETUP FOR KAGGLE:
  1. Set INPUT_PATH to your data file (lines 30-31)
  2. Set OUTPUT_PATH to where you want the plot saved (lines 32-33)
  3. Run the script

NO COMMAND LINE ARGUMENTS - Just edit the paths at the top of this file!
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt


# ============================================================================
# CONFIGURATION - SET THESE PATHS FOR KAGGLE
# ============================================================================

# INPUT: Your data file path
INPUT_PATH = '/kaggle/input/your-dataset/your_file.txt'  # <<< SET THIS

# OUTPUT: Where to save the plot
OUTPUT_PATH = '/kaggle/working/gyro_plot.png'  # <<< SET THIS

# Duration to plot (in seconds)
PLOT_DURATION = 10.0  # Plot first 10 seconds

# ============================================================================


def load_imu_data_from_json(json_path):
    """Load IMU data from JSON file"""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        
        imu_data_list = data.get('imu_data', [])
        
        if not imu_data_list:
            print(f"✗ Error: No 'imu_data' found in {json_path}")
            return None
        
        # Extract gyro data
        gyro_x = [sample['gyro']['x'] for sample in imu_data_list]
        gyro_y = [sample['gyro']['y'] for sample in imu_data_list]
        gyro_z = [sample['gyro']['z'] for sample in imu_data_list]
        
        print(f"✓ Loaded {len(imu_data_list)} IMU samples from JSON")
        
        return {
            'gyro_x': gyro_x,
            'gyro_y': gyro_y,
            'gyro_z': gyro_z,
            'num_samples': len(imu_data_list)
        }
    except Exception as e:
        print(f"✗ Error loading JSON data: {e}")
        return None


def load_imu_data_from_txt(txt_path):
    """Load IMU data from TXT file with space-separated columns
    
    Expected format (9 columns):
    Frame # | Time [s] | ACC ML [g] | ACC AP [g] | ACC SI [g] | GYR ML [deg/s] | GYR AP [deg/s] | GYR SI [deg/s] | Freezing event [flag]
    Column:   0         1            2            3            4                5                6                7                8
    """
    try:
        with open(txt_path, 'r') as f:
            lines = f.readlines()
        
        if len(lines) < 2:
            print(f"✗ Error: File is empty or has no data rows")
            return None
        
        # Skip header line (first line)
        # Data format: Frame Time ACC_ML ACC_AP ACC_SI GYR_ML GYR_AP GYR_SI FoG_Flag
        # Indices:     0     1    2      3      4      5      6      7      8
        
        # Standard column indices for gyroscope data
        GYR_ML_IDX = 5  # Mediolateral (X-axis)
        GYR_AP_IDX = 6  # Anteroposterior (Y-axis)
        GYR_SI_IDX = 7  # Superior-Inferior (Z-axis)
        
        print(f"✓ Using standard column format: GYR at columns {GYR_ML_IDX}, {GYR_AP_IDX}, {GYR_SI_IDX}")
        
        # Parse data rows
        gyro_x = []  # ML - Mediolateral
        gyro_y = []  # AP - Anteroposterior
        gyro_z = []  # SI - Superior-Inferior
        
        for i, line in enumerate(lines[1:], start=2):  # Start from line 2 (skip header)
            line = line.strip()
            if not line:
                continue
            
            try:
                values = line.split()
                
                # Check if we have enough columns
                if len(values) < 8:
                    print(f"⚠ Warning: Line {i} has only {len(values)} columns, expected at least 8")
                    continue
                
                # Extract gyro values
                gyro_x.append(float(values[GYR_ML_IDX]))
                gyro_y.append(float(values[GYR_AP_IDX]))
                gyro_z.append(float(values[GYR_SI_IDX]))
                
            except (IndexError, ValueError) as e:
                print(f"⚠ Warning: Skipping line {i}: {e}")
                print(f"   Line content: {line[:100]}")
                continue
        
        if not gyro_x:
            print(f"✗ Error: No valid data rows found")
            return None
        
        print(f"✓ Loaded {len(gyro_x)} IMU samples from TXT")
        
        return {
            'gyro_x': gyro_x,
            'gyro_y': gyro_y,
            'gyro_z': gyro_z,
            'num_samples': len(gyro_x)
        }
        
    except Exception as e:
        print(f"✗ Error loading TXT data: {e}")
        return None


def load_imu_data(file_path):
    """Load IMU data from file (auto-detect format)"""
    if not os.path.exists(file_path):
        print(f"✗ Error: File not found: {file_path}")
        return None
    
    # Detect format by extension
    _, ext = os.path.splitext(file_path)
    ext = ext.lower()
    
    if ext == '.json':
        print("Detected format: JSON")
        return load_imu_data_from_json(file_path)
    elif ext == '.txt':
        print("Detected format: TXT")
        return load_imu_data_from_txt(file_path)
    else:
        # Try to auto-detect by reading first line
        print(f"Unknown extension '{ext}', attempting auto-detect...")
        try:
            with open(file_path, 'r') as f:
                first_char = f.read(1)
            
            if first_char == '{' or first_char == '[':
                print("  Auto-detected: JSON")
                return load_imu_data_from_json(file_path)
            else:
                print("  Auto-detected: TXT")
                return load_imu_data_from_txt(file_path)
        except Exception as e:
            print(f"✗ Error during auto-detection: {e}")
            return None


def plot_first_10_seconds(imu_data, output_path, input_filename):
    """Plot first N seconds of gyroscope data"""
    if imu_data is None:
        return False
    
    gyro_x = imu_data['gyro_x']
    gyro_y = imu_data['gyro_y']
    gyro_z = imu_data['gyro_z']
    num_samples = imu_data['num_samples']
    
    # Calculate how many samples represent PLOT_DURATION seconds
    # Assuming ~128 Hz sampling rate (1280 frames for 10 seconds)
    expected_samples = int(128 * PLOT_DURATION)
    
    # If we have more samples, just take first portion
    # Otherwise plot all data
    if num_samples > expected_samples:
        samples_to_plot = expected_samples
        gyro_x = gyro_x[:samples_to_plot]
        gyro_y = gyro_y[:samples_to_plot]
        gyro_z = gyro_z[:samples_to_plot]
        actual_duration = PLOT_DURATION
    else:
        samples_to_plot = num_samples
        actual_duration = min(PLOT_DURATION, num_samples / 128.0)  # Estimate duration
    
    # Create time axis
    time_axis = np.linspace(0, actual_duration, samples_to_plot)
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.patch.set_facecolor('white')
    fig.suptitle(f'IMU Gyroscope Data - {input_filename}\n(First {PLOT_DURATION:.0f} seconds)', 
                 fontsize=16, fontweight='bold')
    
    # Calculate statistics for each axis
    def get_stats(values):
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values)
        }
    
    stats_x = get_stats(gyro_x)
    stats_y = get_stats(gyro_y)
    stats_z = get_stats(gyro_z)
    
    # Plot Gyro X (Mediolateral)
    axes[0].plot(time_axis, gyro_x, 'b-', linewidth=1.5, alpha=0.8)
    axes[0].axhline(y=stats_x['mean'], color='darkblue', linestyle='--', 
                    linewidth=2, label=f"Mean: {stats_x['mean']:.3f} deg/s")
    axes[0].set_ylabel('Angular Velocity (deg/s)', fontsize=12, fontweight='bold')
    axes[0].set_title('Gyro X (ML - Mediolateral)', fontsize=13, fontweight='bold', 
                      color='blue', pad=10)
    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[0].axhline(y=0, color='k', linestyle='-', linewidth=1, alpha=0.3)
    axes[0].set_xlim(0, actual_duration)
    axes[0].legend(loc='upper right', fontsize=10)
    axes[0].text(0.02, 0.98, f"Range: [{stats_x['min']:.2f}, {stats_x['max']:.2f}] deg/s", 
                 transform=axes[0].transAxes, fontsize=9, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Plot Gyro Y (Anteroposterior)
    axes[1].plot(time_axis, gyro_y, 'g-', linewidth=1.5, alpha=0.8)
    axes[1].axhline(y=stats_y['mean'], color='darkgreen', linestyle='--', 
                    linewidth=2, label=f"Mean: {stats_y['mean']:.3f} deg/s")
    axes[1].set_ylabel('Angular Velocity (deg/s)', fontsize=12, fontweight='bold')
    axes[1].set_title('Gyro Y (AP - Anteroposterior)', fontsize=13, fontweight='bold', 
                      color='green', pad=10)
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].axhline(y=0, color='k', linestyle='-', linewidth=1, alpha=0.3)
    axes[1].set_xlim(0, actual_duration)
    axes[1].legend(loc='upper right', fontsize=10)
    axes[1].text(0.02, 0.98, f"Range: [{stats_y['min']:.2f}, {stats_y['max']:.2f}] deg/s", 
                 transform=axes[1].transAxes, fontsize=9, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    
    # Plot Gyro Z (Superior-Inferior)
    axes[2].plot(time_axis, gyro_z, 'r-', linewidth=1.5, alpha=0.8)
    axes[2].axhline(y=stats_z['mean'], color='darkred', linestyle='--', 
                    linewidth=2, label=f"Mean: {stats_z['mean']:.3f} deg/s")
    axes[2].set_ylabel('Angular Velocity (deg/s)', fontsize=12, fontweight='bold')
    axes[2].set_title('Gyro Z (SI - Superior-Inferior)', fontsize=13, fontweight='bold', 
                      color='red', pad=10)
    axes[2].set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3, linestyle='--')
    axes[2].axhline(y=0, color='k', linestyle='-', linewidth=1, alpha=0.3)
    axes[2].set_xlim(0, actual_duration)
    axes[2].legend(loc='upper right', fontsize=10)
    axes[2].text(0.02, 0.98, f"Range: [{stats_z['min']:.2f}, {stats_z['max']:.2f}] deg/s", 
                 transform=axes[2].transAxes, fontsize=9, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    plt.tight_layout()
    
    # Save figure
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    print(f"✓ Plot saved to: {output_path}")
    print(f"  Plotted {samples_to_plot} samples over {actual_duration:.1f} seconds")
    print(f"\nStatistics:")
    print(f"  Gyro X - Mean: {stats_x['mean']:+.3f} deg/s, Std: {stats_x['std']:.3f} deg/s")
    print(f"  Gyro Y - Mean: {stats_y['mean']:+.3f} deg/s, Std: {stats_y['std']:.3f} deg/s")
    print(f"  Gyro Z - Mean: {stats_z['mean']:+.3f} deg/s, Std: {stats_z['std']:.3f} deg/s")
    
    return True


def main():
    """Main function"""
    # Use configuration paths only - NO COMMAND LINE ARGS
    input_path = INPUT_PATH
    output_path = OUTPUT_PATH
    
    # Get input filename for display
    input_filename = os.path.basename(input_path)
    
    # Create output directory if needed
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 80)
    print("IMU Gyroscope Plotter")
    print("=" * 80)
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")
    print("-" * 80)
    
    # Load IMU data
    imu_data = load_imu_data(input_path)
    
    if imu_data is None:
        print("\n✗ Failed to load IMU data")
        print("\nMake sure to set INPUT_PATH at the top of the script!")
        return
    
    # Plot data
    success = plot_first_10_seconds(imu_data, output_path, input_filename)
    
    if success:
        print("=" * 80)
        print("✓ Done!")
        print(f"✓ Plot saved to: {output_path}")
        print("=" * 80)
    else:
        print("\n✗ Failed to create plot")


if __name__ == '__main__':
    main()

