#!/usr/bin/env python3
"""
Plot IMU Gyroscope Data from JSON file
Creates a sonar-like visualization of the three gyroscope axes
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import sys

def load_imu_data(json_path):
    """Load IMU data from JSON file"""
    print(f"Loading data from {json_path}...")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    imu_data = data.get('imu_data', [])
    if not imu_data:
        print("Error: No IMU data found in file")
        return None, None, None, None
    
    # Extract gyroscope data
    timestamps = []
    gyro_x = []
    gyro_y = []
    gyro_z = []
    
    for sample in imu_data:
        timestamps.append(sample['timestamp'])
        gyro = sample.get('gyro', {})
        gyro_x.append(gyro.get('x', 0.0))
        gyro_y.append(gyro.get('y', 0.0))
        gyro_z.append(gyro.get('z', 0.0))
    
    # Convert to numpy arrays and normalize timestamps to start at 0
    timestamps = np.array(timestamps)
    timestamps = timestamps - timestamps[0]  # Start at t=0
    gyro_x = np.array(gyro_x)
    gyro_y = np.array(gyro_y)
    gyro_z = np.array(gyro_z)
    
    print(f"✓ Loaded {len(timestamps)} IMU samples")
    print(f"  Duration: {timestamps[-1]:.2f} seconds")
    print(f"  Sample rate: ~{len(timestamps)/timestamps[-1]:.1f} Hz")
    print(f"  Gyro X range: [{gyro_x.min():.2f}, {gyro_x.max():.2f}] deg/s")
    print(f"  Gyro Y range: [{gyro_y.min():.2f}, {gyro_y.max():.2f}] deg/s")
    print(f"  Gyro Z range: [{gyro_z.min():.2f}, {gyro_z.max():.2f}] deg/s")
    
    return timestamps, gyro_x, gyro_y, gyro_z

def plot_sonar_style(timestamps, gyro_x, gyro_y, gyro_z, output_file=None):
    """Create sonar-like visualization of gyroscope data"""
    
    # Create figure with dark background (sonar-like)
    fig = plt.figure(figsize=(16, 10), facecolor='#0a0a0a')
    gs = GridSpec(4, 1, height_ratios=[3, 1, 1, 1], hspace=0.3)
    
    # Color scheme (like sonar/radar displays)
    colors = {
        'x': '#00ff41',  # Bright green
        'y': '#00d4ff',  # Cyan
        'z': '#ff00ff'   # Magenta
    }
    
    # Main combined plot (top) - Sonar-style
    ax_main = fig.add_subplot(gs[0])
    ax_main.set_facecolor('#0a0a0a')
    ax_main.grid(True, alpha=0.2, color='#00ff41', linestyle='-', linewidth=0.5)
    
    # Plot all three axes with different colors
    ax_main.plot(timestamps, gyro_x, color=colors['x'], linewidth=1.5, alpha=0.8, label='Gyro X (ML)')
    ax_main.plot(timestamps, gyro_y, color=colors['y'], linewidth=1.5, alpha=0.8, label='Gyro Y (AP)')
    ax_main.plot(timestamps, gyro_z, color=colors['z'], linewidth=1.5, alpha=0.8, label='Gyro Z (SI)')
    
    # Add zero line
    ax_main.axhline(y=0, color='#666666', linestyle='--', linewidth=1, alpha=0.5)
    
    # Styling
    ax_main.set_ylabel('Angular Velocity (deg/s)', color='#00ff41', fontsize=12, fontweight='bold')
    ax_main.set_title('IMU Gyroscope Data - Sonar Display', 
                     color='#00ff41', fontsize=16, fontweight='bold', pad=20)
    ax_main.tick_params(colors='#00ff41')
    ax_main.spines['bottom'].set_color('#00ff41')
    ax_main.spines['top'].set_color('#00ff41')
    ax_main.spines['left'].set_color('#00ff41')
    ax_main.spines['right'].set_color('#00ff41')
    
    # Legend with dark background
    legend = ax_main.legend(loc='upper right', framealpha=0.8, facecolor='#0a0a0a', 
                           edgecolor='#00ff41', fontsize=11)
    for text in legend.get_texts():
        text.set_color('#00ff41')
    
    # Individual axis plots (bottom 3)
    axes_data = [
        (gs[1], gyro_x, 'X (Mediolateral)', colors['x']),
        (gs[2], gyro_y, 'Y (Anteroposterior)', colors['y']),
        (gs[3], gyro_z, 'Z (Superior-Inferior)', colors['z'])
    ]
    
    for grid_pos, data, label, color in axes_data:
        ax = fig.add_subplot(grid_pos)
        ax.set_facecolor('#0a0a0a')
        ax.grid(True, alpha=0.15, color=color, linestyle='-', linewidth=0.3)
        
        # Fill plot for sonar effect
        ax.fill_between(timestamps, 0, data, color=color, alpha=0.3)
        ax.plot(timestamps, data, color=color, linewidth=1.2, alpha=0.9)
        
        # Zero line
        ax.axhline(y=0, color='#444444', linestyle='--', linewidth=0.8, alpha=0.5)
        
        # Styling
        ax.set_ylabel(f'Gyro {label}\n(deg/s)', color=color, fontsize=9, fontweight='bold')
        ax.tick_params(colors=color, labelsize=8)
        ax.spines['bottom'].set_color(color)
        ax.spines['top'].set_color(color)
        ax.spines['left'].set_color(color)
        ax.spines['right'].set_color(color)
        
        # Only show x-axis label on bottom plot
        if grid_pos == gs[3]:
            ax.set_xlabel('Time (seconds)', color='#00ff41', fontsize=11, fontweight='bold')
        else:
            ax.set_xticklabels([])
    
    # Add session info
    fig.text(0.99, 0.01, 
            f'Duration: {timestamps[-1]:.2f}s | Samples: {len(timestamps)} | '
            f'Rate: ~{len(timestamps)/timestamps[-1]:.0f} Hz',
            ha='right', va='bottom', color='#00ff41', fontsize=9, 
            bbox=dict(boxstyle='round', facecolor='#0a0a0a', edgecolor='#00ff41', alpha=0.8))
    
    plt.tight_layout()
    
    # Save or show
    if output_file:
        plt.savefig(output_file, facecolor='#0a0a0a', dpi=150, bbox_inches='tight')
        print(f"✓ Plot saved to {output_file}")
    else:
        plt.show()
    
    plt.close()

def plot_spectrogram_style(timestamps, gyro_x, gyro_y, gyro_z, output_file=None):
    """Create spectrogram/waterfall style visualization"""
    
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), facecolor='#0a0a0a')
    fig.suptitle('IMU Gyroscope Spectrogram View', 
                color='#00ff41', fontsize=16, fontweight='bold')
    
    colors = ['#00ff41', '#00d4ff', '#ff00ff']
    labels = ['Gyro X (ML)', 'Gyro Y (AP)', 'Gyro Z (SI)']
    data_arrays = [gyro_x, gyro_y, gyro_z]
    
    for ax, data, color, label in zip(axes, data_arrays, colors, labels):
        ax.set_facecolor('#0a0a0a')
        
        # Create a waterfall effect by plotting with gradient alpha
        for i in range(0, len(timestamps)-1, 10):
            alpha = 0.3 + 0.7 * (i / len(timestamps))
            ax.plot(timestamps[i:i+11], data[i:i+11], 
                   color=color, linewidth=2, alpha=alpha)
        
        ax.set_ylabel(label, color=color, fontsize=11, fontweight='bold')
        ax.tick_params(colors=color)
        ax.grid(True, alpha=0.2, color=color, linestyle='-', linewidth=0.5)
        ax.spines['bottom'].set_color(color)
        ax.spines['top'].set_color(color)
        ax.spines['left'].set_color(color)
        ax.spines['right'].set_color(color)
    
    axes[-1].set_xlabel('Time (seconds)', color='#00ff41', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, facecolor='#0a0a0a', dpi=150, bbox_inches='tight')
        print(f"✓ Spectrogram plot saved to {output_file}")
    else:
        plt.show()
    
    plt.close()

def main():
    """Main function"""
    if len(sys.argv) < 2:
        print("Usage: python plot_imu_gyro.py <json_file> [output_image.png]")
        print("\nExample:")
        print("  python plot_imu_gyro.py mp_test13.json")
        print("  python plot_imu_gyro.py mp_test13.json imu_plot.png")
        sys.exit(1)
    
    json_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    
    # Load data
    timestamps, gyro_x, gyro_y, gyro_z = load_imu_data(json_file)
    if timestamps is None:
        sys.exit(1)
    
    # Create visualizations
    print("\nCreating sonar-style visualization...")
    if output_file:
        base_name = output_file.rsplit('.', 1)[0]
        sonar_file = f"{base_name}_sonar.png"
        spectro_file = f"{base_name}_spectro.png"
    else:
        sonar_file = None
        spectro_file = None
    
    plot_sonar_style(timestamps, gyro_x, gyro_y, gyro_z, sonar_file)
    
    print("\nCreating spectrogram-style visualization...")
    plot_spectrogram_style(timestamps, gyro_x, gyro_y, gyro_z, spectro_file)
    
    print("\n✓ All plots created successfully!")

if __name__ == '__main__':
    main()

