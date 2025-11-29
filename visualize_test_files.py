#!/usr/bin/env python3
"""
Visualize mp_test*.json files as videos with pose skeletons.
Plot IMU gyroscope data as separate graphs.
No inference - just pure visualization!

Usage:
  python visualize_test_files.py

Input:
  - mp_test*.json files from system_level_test_runs/ (pose data)
  - imu_test*.json files from system_level_test_runs/ (IMU gyro data)

Output:
  - MP4 videos in output_videos/ with pose skeletons (RED FLASH on FoG)
  - PNG plots in output_videos/ with IMU gyroscope graphs (x, y, z)
"""

import json
import os
import numpy as np
import cv2
import glob
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt

# MediaPipe pose connections (33 landmarks)
POSE_CONNECTIONS = [
    # Face
    (0, 1), (1, 2), (2, 3), (3, 7),
    # Upper body
    (0, 4), (4, 5), (5, 6), (6, 8),
    (0, 7), (7, 9), (9, 10),
    # Torso
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    # Lower body
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]

# Settings
TEST_DATA_DIR = 'system_level_test_runs'  # Where mp_test*.json files are
VIDEO_WIDTH = 1280  # Width for pose skeleton
VIDEO_HEIGHT = 720
VIDEO_FPS = 30
OUTPUT_VIDEO_DIR = 'output_videos'  # Local output directory

# Filter to process only specific test numbers (set to None to process all)
PROCESS_ONLY = [19]  # Only process test 19

def load_pose_data(json_path):
    """Load pose data from JSON file"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    pose_data_list = data.get('pose_data', [])
    
    if not pose_data_list:
        return None, f"No pose_data found in JSON"
    
    print(f"  Loaded {len(pose_data_list)} pose frames")
    return pose_data_list, None

def load_imu_data(json_path):
    """Load IMU data from corresponding imu_testxx.json file"""
    # Extract test number from mp_test*.json
    basename = os.path.basename(json_path)
    if not basename.startswith('mp_test'):
        return None, None
    
    test_num = basename.replace('mp_test', '').replace('.json', '')
    imu_path = os.path.join(os.path.dirname(json_path), f'imu_test{test_num}.json')
    
    if not os.path.exists(imu_path):
        print(f"  ⚠ No IMU data found: {os.path.basename(imu_path)}")
        return None, None
    
    try:
        with open(imu_path, 'r') as f:
            data = json.load(f)
        
        imu_data_list = data.get('imu_data', [])
        
        if not imu_data_list:
            print(f"  ⚠ No imu_data found in {os.path.basename(imu_path)}")
            return None, None
        
        # Extract gyro data
        gyro_x = [sample['gyro']['x'] for sample in imu_data_list]
        gyro_y = [sample['gyro']['y'] for sample in imu_data_list]
        gyro_z = [sample['gyro']['z'] for sample in imu_data_list]
        timestamps = [sample.get('timestamp', i) for i, sample in enumerate(imu_data_list)]
        
        print(f"  Loaded {len(imu_data_list)} IMU samples from {os.path.basename(imu_path)}")
        
        return {
            'gyro_x': gyro_x,
            'gyro_y': gyro_y,
            'gyro_z': gyro_z,
            'timestamps': timestamps
        }, None
    except Exception as e:
        print(f"  ✗ Error loading IMU data: {e}")
        return None, str(e)

def plot_gyro_data(imu_data, output_path, test_name):
    """Create static plot with 3 gyroscope graphs"""
    if imu_data is None:
        return False
    
    gyro_x = imu_data['gyro_x']
    gyro_y = imu_data['gyro_y']
    gyro_z = imu_data['gyro_z']
    
    # Create time axis (in seconds) - assuming full 10 seconds of data
    num_samples = len(gyro_x)
    duration = 10.0  # 10 seconds
    time_axis = np.linspace(0, duration, num_samples)
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(3, 1, figsize=(12, 8))
    fig.patch.set_facecolor('white')
    fig.suptitle(f'IMU Gyroscope Data - {test_name}', fontsize=14, fontweight='bold')
    
    # Plot Gyro X (Mediolateral)
    axes[0].plot(time_axis, gyro_x, 'b-', linewidth=1.5)
    axes[0].set_ylabel('Angular Velocity (deg/s)', fontsize=11)
    axes[0].set_title('Gyro X (ML - Mediolateral)', fontsize=12, fontweight='bold', color='blue')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
    axes[0].set_xlim(0, duration)
    
    # Plot Gyro Y (Anteroposterior)
    axes[1].plot(time_axis, gyro_y, 'g-', linewidth=1.5)
    axes[1].set_ylabel('Angular Velocity (deg/s)', fontsize=11)
    axes[1].set_title('Gyro Y (AP - Anteroposterior)', fontsize=12, fontweight='bold', color='green')
    axes[1].grid(True, alpha=0.3)
    axes[1].axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
    axes[1].set_xlim(0, duration)
    
    # Plot Gyro Z (Superior-Inferior)
    axes[2].plot(time_axis, gyro_z, 'r-', linewidth=1.5)
    axes[2].set_ylabel('Angular Velocity (deg/s)', fontsize=11)
    axes[2].set_title('Gyro Z (SI - Superior-Inferior)', fontsize=12, fontweight='bold', color='red')
    axes[2].set_xlabel('Time (seconds)', fontsize=11)
    axes[2].grid(True, alpha=0.3)
    axes[2].axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
    axes[2].set_xlim(0, duration)
    
    plt.tight_layout()
    
    # Save figure
    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    
    print(f"  ✓ IMU plot saved to: {output_path}")
    return True

def draw_pose_skeleton(frame, landmarks, is_fog=False):
    """Draw pose skeleton on frame with optional red flash for FoG"""
    # If FoG detected, add red overlay
    if is_fog:
        # Create semi-transparent red overlay
        overlay = frame.copy()
        overlay[:] = (0, 0, 255)  # Red in BGR
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    
    # Draw connections
    for connection in POSE_CONNECTIONS:
        start_idx, end_idx = connection
        
        if start_idx >= len(landmarks) or end_idx >= len(landmarks):
            continue
        
        start_lm = landmarks[start_idx]
        end_lm = landmarks[end_idx]
        
        # Get coordinates (normalized 0-1)
        start_x = int(start_lm['x'] * VIDEO_WIDTH)
        start_y = int(start_lm['y'] * VIDEO_HEIGHT)
        end_x = int(end_lm['x'] * VIDEO_WIDTH)
        end_y = int(end_lm['y'] * VIDEO_HEIGHT)
        
        # Check visibility
        start_vis = start_lm.get('visibility', 1.0)
        end_vis = end_lm.get('visibility', 1.0)
        
        # Draw line if both landmarks are visible
        if start_vis > 0.5 and end_vis > 0.5:
            cv2.line(frame, (start_x, start_y), (end_x, end_y), (0, 0, 0), 2)
    
    # Draw keypoints
    for landmark in landmarks:
        x = int(landmark['x'] * VIDEO_WIDTH)
        y = int(landmark['y'] * VIDEO_HEIGHT)
        visibility = landmark.get('visibility', 1.0)
        
        if visibility > 0.5:
            cv2.circle(frame, (x, y), 4, (0, 0, 0), -1)
    
    # Add FoG indicator text if FoG detected
    if is_fog:
        cv2.putText(frame, "FoG DETECTED", (VIDEO_WIDTH - 250, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3)
    
    return frame

def create_video(pose_data_list, output_path):
    """Create video with pose skeletons and red flash for FoG"""
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))
    
    print(f"  Creating video with {len(pose_data_list)} frames...")
    
    # Count FoG frames
    fog_count = 0
    
    for frame_idx, frame_data in enumerate(pose_data_list):
        landmarks = frame_data.get('landmarks', [])
        
        if len(landmarks) < 33:
            print(f"    Warning: Frame {frame_idx} has only {len(landmarks)} landmarks, skipping")
            continue
        
        # Check for FoG label (could be 'FoG', 'fog', or similar keys)
        is_fog = False
        if 'FoG' in frame_data:
            is_fog = frame_data['FoG'] == 1
        elif 'fog' in frame_data:
            is_fog = frame_data['fog'] == 1
        elif 'prediction' in frame_data:
            is_fog = frame_data['prediction'] == 1
        
        if is_fog:
            fog_count += 1
        
        # Create frame with white background
        frame = np.ones((VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8) * 255
        
        # Draw pose skeleton with FoG indication
        frame = draw_pose_skeleton(frame, landmarks, is_fog)
        
        # Add frame number in corner
        cv2.putText(frame, f"Frame {frame_idx}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (128, 128, 128), 2)
        
        # Write frame
        out.write(frame)
        
        # Print progress every 100 frames
        if (frame_idx + 1) % 100 == 0:
            print(f"    Progress: {frame_idx + 1}/{len(pose_data_list)} frames")
    
    out.release()
    
    fog_percentage = (fog_count / len(pose_data_list)) * 100 if pose_data_list else 0
    print(f"  ✓ Video saved to: {output_path}")
    print(f"  ✓ FoG detected in {fog_count}/{len(pose_data_list)} frames ({fog_percentage:.1f}%)")
    return True

def main():
    """Main function to visualize all test files"""
    # Create output directory
    os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)
    
    # Find mp_test*.json files in system_level_test_runs/
    if not os.path.exists(TEST_DATA_DIR):
        print(f"Error: {TEST_DATA_DIR}/ directory not found!")
        return
    
    print(f"Searching for mp_test*.json files in {TEST_DATA_DIR}/...")
    all_test_files = sorted(glob.glob(os.path.join(TEST_DATA_DIR, 'mp_test*.json')))
    
    # Filter by PROCESS_ONLY if specified
    if PROCESS_ONLY is not None:
        test_files = []
        for tf in all_test_files:
            basename = os.path.basename(tf)
            # Extract test number (e.g., mp_test19.json -> 19)
            try:
                test_num = int(basename.replace('mp_test', '').replace('.json', ''))
                if test_num in PROCESS_ONLY:
                    test_files.append(tf)
            except ValueError:
                continue
        print(f"Filtering: Only processing tests {PROCESS_ONLY}")
    else:
        test_files = all_test_files
    
    if not test_files:
        print(f"No matching mp_test*.json files found in {TEST_DATA_DIR}/")
        if PROCESS_ONLY:
            print(f"Looking for: mp_test{PROCESS_ONLY[0]}.json" if len(PROCESS_ONLY) == 1 else f"Looking for: {PROCESS_ONLY}")
        return
    
    print(f"\nFound {len(test_files)} test file(s) to process:")
    for tf in test_files:
        print(f"  - {os.path.basename(tf)}")
    
    print("\n" + "=" * 80)
    print("Processing files...")
    print("=" * 80)
    
    results = []
    
    for json_file in test_files:
        basename = os.path.basename(json_file)
        test_name = basename.replace('.json', '')
        print(f"\n{basename}:")
        
        # Load pose data
        pose_data_list, error = load_pose_data(json_file)
        
        if error:
            print(f"  ✗ ERROR: {error}")
            results.append({'file': basename, 'error': error})
            continue
        
        # Load IMU data
        imu_data, imu_error = load_imu_data(json_file)
        
        # Create video (pose only)
        video_filename = basename.replace('.json', '_visualization.mp4')
        video_path = os.path.join(OUTPUT_VIDEO_DIR, video_filename)
        
        success = create_video(pose_data_list, video_path)
        
        if not success:
            print(f"  ✗ Failed to create video")
            results.append({'file': basename, 'error': 'Failed to create video'})
            continue
        
        # Create IMU plot if IMU data available
        imu_plotted = False
        if imu_data:
            plot_filename = basename.replace('.json', '_imu_gyro.png')
            plot_path = os.path.join(OUTPUT_VIDEO_DIR, plot_filename)
            imu_plotted = plot_gyro_data(imu_data, plot_path, test_name)
        
        # Count FoG frames for summary
        fog_count = sum(1 for f in pose_data_list if f.get('FoG') == 1 or f.get('fog') == 1 or f.get('prediction') == 1)
        fog_percentage = (fog_count / len(pose_data_list)) * 100 if pose_data_list else 0
        results.append({
            'file': basename,
            'total_frames': len(pose_data_list),
            'fog_frames': fog_count,
            'fog_percentage': fog_percentage,
            'has_imu': imu_plotted
        })
    
    print("\n" + "=" * 95)
    print("Summary:")
    print("=" * 95)
    print(f"{'File':<30} {'FoG Frames':<20} {'IMU Plot':<15}")
    print("-" * 95)
    
    for result in results:
        if 'error' in result:
            print(f"{result['file']:<30} ERROR: {result['error']}")
        else:
            imu_status = "✓ Plotted" if result.get('has_imu') else "✗ Not found"
            fog_info = f"{result['fog_frames']:>4}/{result['total_frames']:<4} ({result['fog_percentage']:>5.1f}%)"
            print(f"{result['file']:<30} {fog_info:<20} {imu_status:<15}")
    
    print("=" * 95)
    print(f"✓ All outputs saved to: {OUTPUT_VIDEO_DIR}/")
    print("  Output files:")
    print("    - *_visualization.mp4: Pose skeleton video (RED FLASH when FoG detected)")
    print("    - *_imu_gyro.png: IMU gyroscope plots (x, y, z axes over 10 seconds)")
    print("=" * 95)

if __name__ == '__main__':
    main()

