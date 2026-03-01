#!/usr/bin/env python3
"""
Process test files and create MP4 videos with:
  - Pose skeleton overlayed on input video (left side)
  - Red flashes for FoG events
  - Live sliding window of IMU data (right side)

This script visualizes pre-computed data - NO MODEL INFERENCE.
It expects:
  - Input video file (MP4)
  - Pose data with landmarks
  - IMU gyroscope data
  - FoG predictions (probabilities and binary predictions)

FOR KAGGLE USE:
  1. Set INPUT_JSON_PATH to your data file with pose + predictions (line 38)
  2. Set INPUT_IMU_JSON_PATH to your IMU data file (line 41)
  3. Set INPUT_VIDEO_PATH to your input video file (line 44)
  4. Set OUTPUT_VIDEO_PATH for the output MP4 (line 47)
  5. Run the script

NO COMMAND LINE ARGUMENTS - Just edit the paths at the top of this file!
"""

import json
import os
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

# ============================================================================
# CONFIGURATION - SET THESE PATHS FOR KAGGLE
# ============================================================================

# INPUT: Pose data JSON file (mp_test*.json) with landmarks and FoG predictions
INPUT_JSON_PATH = '/kaggle/input/process-test-files-kaggle/mp_test21.json'  # <<< SET THIS

# INPUT: IMU data JSON file (imu_test*.json) with gyroscope data
INPUT_IMU_JSON_PATH = '/kaggle/input/process-test-files-kaggle/imu_test21.json'  # <<< SET THIS

# INPUT: Video file to overlay skeleton onto (MP4 format)
INPUT_VIDEO_PATH = '/kaggle/input/process-test-files-kaggle/video_test21.mp4'  # <<< SET THIS

# OUTPUT: Where to save the video
OUTPUT_VIDEO_PATH = '/kaggle/working/posevideoimu21.mp4'  # <<< SET THIS

# Video duration settings
PLOT_DURATION = None  # None = full video, or set to seconds (e.g., 30.0 for 30 seconds)

# IMU sliding window settings (in seconds)
IMU_WINDOW_DURATION = 5.0  # Show 5 seconds of IMU data in the sliding window

# FoG detection threshold (for red flash visualization)
THRESHOLD = 0.25  # Red flash when probability > this threshold

# ============================================================================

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

# Video settings
VIDEO_WIDTH = 1920  # Total video width (pose + IMU plot)
VIDEO_HEIGHT = 720
POSE_WIDTH = 1280  # Width for pose skeleton (left side)
IMU_PLOT_WIDTH = VIDEO_WIDTH - POSE_WIDTH  # Width for IMU plot (right side)
VIDEO_FPS = 30

# Coordinate conversion (MediaPipe normalized coords to pixel coords)
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
VITPOSE_WIDTH = POSE_WIDTH
VITPOSE_HEIGHT = VIDEO_HEIGHT

def mp_to_pixel(x_norm, y_norm, target_w=POSE_WIDTH, target_h=VIDEO_HEIGHT):
    """Convert MediaPipe normalized coords (0-1) to pixel coords
    
    MediaPipe outputs normalized coordinates where (0,0) is top-left and (1,1) is bottom-right.
    We scale these to the pose frame dimensions.
    """
    x_pixel = x_norm * target_w
    y_pixel = y_norm * target_h
    return x_pixel, y_pixel

def load_data():
    """Load pose, IMU, and prediction data from JSON files
    
    Expected JSON structure for mp_test*.json:
    {
        "session_info": {...},  # Optional metadata
        "pose_data": [
            {
                "timestamp": float,
                "landmarks": [{"x": float, "y": float, "z": float, "visibility": float}, ...],  # 33 landmarks
                "FoG": int (0 or 1),  # FoG prediction
                "FoG_probability": float  # FoG probability
            },
            ...
        ]
    }
    
    Expected JSON structure for imu_test*.json:
    {
        "imu_data": [
            {
                "timestamp": float,
                "gyro": {"x": float, "y": float, "z": float},
                "accel": {"x": float, "y": float, "z": float}  # Optional, not used
            },
            ...
        ]
    }
    """
    if not os.path.exists(INPUT_JSON_PATH):
        print(f"Error: JSON file not found: {INPUT_JSON_PATH}")
        return None, None, None
    
    print(f"Loading data from: {INPUT_JSON_PATH}")
    with open(INPUT_JSON_PATH, 'r') as f:
        data = json.load(f)
    
    pose_data_list = data.get('pose_data', [])
    
    if not pose_data_list:
        print("Error: No pose_data found in JSON")
        return None, None, None
    
    print(f"✓ Loaded {len(pose_data_list)} pose frames")
    
    # Try to load IMU data from main file first
    imu_data_list = data.get('imu_data', [])
    
    # If no IMU data in main file, try separate file
    if not imu_data_list and INPUT_IMU_JSON_PATH and os.path.exists(INPUT_IMU_JSON_PATH):
        print(f"Loading IMU data from: {INPUT_IMU_JSON_PATH}")
        try:
            with open(INPUT_IMU_JSON_PATH, 'r') as f:
                imu_data = json.load(f)
                imu_data_list = imu_data.get('imu_data', [])
                print(f"✓ Loaded {len(imu_data_list)} IMU samples")
        except Exception as e:
            print(f"Warning: Failed to load IMU file: {e}")
            imu_data_list = []
    
    if not imu_data_list:
        print("Warning: No IMU data found - will use zeros for visualization")
    
    return pose_data_list, imu_data_list, data

def process_imu_data(imu_data_list, pose_timestamps):
    """Process IMU data and align with pose timestamps
    
    Uses RELATIVE timestamps (time from start) to align IMU and pose data,
    since they may be recorded at different absolute times.
    
    Returns array of shape (n_frames, 3) with gyroscope data
    """
    if not imu_data_list or len(pose_timestamps) == 0:
        print("Using zero-filled IMU data")
        return np.zeros((len(pose_timestamps), 3), dtype=np.float32)
    
    imu_sorted = sorted(imu_data_list, key=lambda x: x.get('timestamp', 0))
    
    # Convert to relative timestamps (time from start)
    imu_start_time = imu_sorted[0]['timestamp']
    pose_start_time = pose_timestamps[0]
    
    # Create relative timestamp arrays
    imu_relative_times = np.array([s['timestamp'] - imu_start_time for s in imu_sorted])
    pose_relative_times = pose_timestamps - pose_start_time
    
    print(f"  IMU relative time range: 0.0 to {imu_relative_times[-1]:.3f}s")
    print(f"  Pose relative time range: 0.0 to {pose_relative_times[-1]:.3f}s")
    
    # Extract all IMU gyro values
    imu_gyro_data = np.array([[
        s['gyro'].get('x', 0.0),
        s['gyro'].get('y', 0.0),
        s['gyro'].get('z', 0.0)
    ] for s in imu_sorted], dtype=np.float32)
    
    # Downsample IMU to pose frame rate using interpolation
    aligned_imu = np.zeros((len(pose_relative_times), 3), dtype=np.float32)
    
    for i, pose_t in enumerate(pose_relative_times):
        # Find closest IMU sample by relative time
        idx = np.searchsorted(imu_relative_times, pose_t)
        
        if idx == 0:
            # Before first IMU sample - use first sample
            aligned_imu[i] = imu_gyro_data[0]
        elif idx >= len(imu_relative_times):
            # After last IMU sample - use last sample
            aligned_imu[i] = imu_gyro_data[-1]
        else:
            # Interpolate between two nearest samples
            t0 = imu_relative_times[idx - 1]
            t1 = imu_relative_times[idx]
            
            # Linear interpolation weight
            if t1 - t0 > 0:
                alpha = (pose_t - t0) / (t1 - t0)
                aligned_imu[i] = (1 - alpha) * imu_gyro_data[idx - 1] + alpha * imu_gyro_data[idx]
            else:
                # Same timestamp, use the later sample
                aligned_imu[i] = imu_gyro_data[idx]
    
    return aligned_imu

def extract_landmarks_and_predictions(pose_data_list):
    """Extract landmarks and predictions from pose data
    
    Supports multiple field name formats:
    - 'prediction' / 'probability' (standard)
    - 'FoG' / 'FoG_probability' (from mp_test*.json files)
    
    Returns:
        - all_landmarks: List of landmark lists (one per frame)
        - timestamps: Array of timestamps
        - predictions: List of prediction dicts
    """
    all_landmarks = []
    timestamps = []
    predictions = []
    has_predictions = False
    
    for frame_idx, frame_data in enumerate(pose_data_list):
        landmarks = frame_data.get('landmarks', [])
        if len(landmarks) < 33:
            # Pad with zeros if needed
            while len(landmarks) < 33:
                landmarks.append({'x': 0.0, 'y': 0.0, 'z': 0.0, 'visibility': 0.0})
        
        # Convert normalized coords to pixel coords
        pixel_landmarks = []
        for lm in landmarks[:33]:  # Only use first 33
            x_pixel, y_pixel = mp_to_pixel(lm.get('x', 0.0), lm.get('y', 0.0))
            pixel_landmarks.append({
                'x': x_pixel,
                'y': y_pixel,
                'z': lm.get('z', 0.0),
                'visibility': lm.get('visibility', 1.0)
            })
        
        all_landmarks.append(pixel_landmarks)
        timestamps.append(frame_data.get('timestamp', frame_idx / VIDEO_FPS))
        
        # Check for predictions - support multiple field name formats
        # Format 1: 'prediction' and 'probability'
        # Format 2: 'FoG' and 'FoG_probability' (from mp_test files)
        fog_pred = None
        fog_prob = None
        
        if 'prediction' in frame_data:
            fog_pred = frame_data['prediction']
            fog_prob = frame_data.get('probability', 0.0)
            has_predictions = True
        elif 'FoG' in frame_data:
            fog_pred = frame_data['FoG']
            fog_prob = frame_data.get('FoG_probability', 0.0)
            has_predictions = True
        
        if fog_pred is not None:
            predictions.append({
                'frame_index': frame_idx,
                'timestamp': frame_data.get('timestamp', frame_idx / VIDEO_FPS),
                'prediction': fog_pred,
                'probability': fog_prob
            })
    
    if not has_predictions:
        print("Warning: No predictions found in data - all frames will be treated as non-FoG")
        # Create dummy predictions (all zeros)
        predictions = [
            {
                'frame_index': i,
                'timestamp': ts,
                'prediction': 0,
                'probability': 0.0
            }
            for i, ts in enumerate(timestamps)
        ]
    
    return all_landmarks, np.array(timestamps), predictions

def create_imu_plot_frame(gyro_data, current_frame, window_frames, timestamps):
    """Create a matplotlib figure showing IMU data in a sliding window
    
    Args:
        gyro_data: Full gyroscope data array (n_frames, 3)
        current_frame: Current frame index
        window_frames: Number of frames to show in the window
        timestamps: Full timestamps array
    
    Returns:
        numpy array representing the plot image
    """
    # Create figure with 3 subplots
    fig = plt.figure(figsize=(IMU_PLOT_WIDTH / 100, VIDEO_HEIGHT / 100), dpi=100, facecolor='white')
    axes = fig.subplots(3, 1)
    
    # Calculate window range
    start_frame = max(0, current_frame - window_frames + 1)
    end_frame = current_frame + 1
    
    # Extract window data
    gyro_window = gyro_data[start_frame:end_frame]
    time_window = timestamps[start_frame:end_frame] - timestamps[start_frame]
    
    # Calculate actual time span of the window
    if len(time_window) > 1:
        actual_duration = time_window[-1]
    else:
        actual_duration = 0.0
    
    # Set x-axis limit to IMU_WINDOW_DURATION (fixed)
    x_max = IMU_WINDOW_DURATION
    
    # Calculate statistics for the current window (like plot_imu_gyro.py)
    if len(gyro_window) > 0:
        stats_x = {'mean': np.mean(gyro_window[:, 0])}
        stats_y = {'mean': np.mean(gyro_window[:, 1])}
        stats_z = {'mean': np.mean(gyro_window[:, 2])}
    else:
        stats_x = {'mean': 0.0}
        stats_y = {'mean': 0.0}
        stats_z = {'mean': 0.0}
    
    # Plot Gyro X (ML - Mediolateral) - auto-scaling like plot_imu_gyro.py
    axes[0].plot(time_window, gyro_window[:, 0], 'b-', linewidth=1.5, alpha=0.8)
    axes[0].axhline(y=stats_x['mean'], color='darkblue', linestyle='--', linewidth=1, alpha=0.7)
    axes[0].set_ylabel('Gyro X\n(deg/s)', fontsize=8, fontweight='bold')
    axes[0].set_title('ML', fontsize=9, fontweight='bold', color='blue')
    axes[0].grid(True, alpha=0.3, linestyle='--')
    axes[0].axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    axes[0].tick_params(labelsize=6)
    axes[0].set_xlim(0, x_max)
    # Let matplotlib auto-scale y-axis based on data
    
    # Plot Gyro Y (AP - Anteroposterior)
    axes[1].plot(time_window, gyro_window[:, 1], 'g-', linewidth=1.5, alpha=0.8)
    axes[1].axhline(y=stats_y['mean'], color='darkgreen', linestyle='--', linewidth=1, alpha=0.7)
    axes[1].set_ylabel('Gyro Y\n(deg/s)', fontsize=8, fontweight='bold')
    axes[1].set_title('AP', fontsize=9, fontweight='bold', color='green')
    axes[1].grid(True, alpha=0.3, linestyle='--')
    axes[1].axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    axes[1].tick_params(labelsize=6)
    axes[1].set_xlim(0, x_max)
    # Let matplotlib auto-scale y-axis based on data
    
    # Plot Gyro Z (SI - Superior-Inferior)
    axes[2].plot(time_window, gyro_window[:, 2], 'r-', linewidth=1.5, alpha=0.8)
    axes[2].axhline(y=stats_z['mean'], color='darkred', linestyle='--', linewidth=1, alpha=0.7)
    axes[2].set_ylabel('Gyro Z\n(deg/s)', fontsize=8, fontweight='bold')
    axes[2].set_title('SI', fontsize=9, fontweight='bold', color='red')
    axes[2].set_xlabel('Time (s)', fontsize=8, fontweight='bold')
    axes[2].grid(True, alpha=0.3, linestyle='--')
    axes[2].axhline(y=0, color='k', linestyle='-', linewidth=0.5, alpha=0.3)
    axes[2].tick_params(labelsize=6)
    axes[2].set_xlim(0, x_max)
    # Let matplotlib auto-scale y-axis based on data
    
    # Add title
    fig.suptitle('IMU Data (Sliding Window)', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    # Convert figure to numpy array
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    
    # Get the RGBA buffer from the figure
    buf = canvas.buffer_rgba()
    
    # Convert to numpy array
    plot_img = np.frombuffer(buf, dtype=np.uint8)
    plot_img = plot_img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    
    # Convert RGBA to BGR for OpenCV
    plot_img = cv2.cvtColor(plot_img, cv2.COLOR_RGBA2BGR)
    
    plt.close(fig)
    
    return plot_img

def draw_pose_skeleton(frame, landmarks, is_positive=False, probability=None):
    """Draw pose skeleton on frame (overlayed on video)"""
    if not landmarks or len(landmarks) < 33:
        return frame
    
    # Draw connections
    for connection in POSE_CONNECTIONS:
        start_idx, end_idx = connection
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            start_landmark = landmarks[start_idx]
            end_landmark = landmarks[end_idx]
            
            if start_landmark.get('visibility', 1.0) < 0.5 or end_landmark.get('visibility', 1.0) < 0.5:
                continue
            
            x1 = int(start_landmark['x'])
            y1 = int(start_landmark['y'])
            x2 = int(end_landmark['x'])
            y2 = int(end_landmark['y'])
            
            cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)
    
    # Draw landmarks
    for i, landmark in enumerate(landmarks[:33]):
        if landmark.get('visibility', 1.0) < 0.5:
            continue
        
        x = int(landmark['x'])
        y = int(landmark['y'])
        cv2.circle(frame, (x, y), 3, (0, 0, 0), -1)
    
    # Flash red overlay if positive prediction
    if is_positive:
        red_overlay = frame.copy()
        red_overlay[:, :] = [0, 0, 255]  # Red in BGR
        frame = cv2.addWeighted(frame, 0.7, red_overlay, 0.3, 0)
        
        # Add "FREEZING" text in big bold font
        freezing_text = "FREEZING"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 3.0
        thickness = 8
        color = (0, 0, 255)  # Red in BGR
        
        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(freezing_text, font, font_scale, thickness)
        
        # Position in top-left corner with padding
        padding = 30
        x_pos = padding
        y_pos = text_height + padding
        
        # Draw semi-transparent background for better readability
        cv2.rectangle(frame, 
                     (x_pos - 15, y_pos - text_height - 15), 
                     (x_pos + text_width + 15, y_pos + baseline + 15), 
                     (255, 255, 255), -1)
        
        # Draw the text
        cv2.putText(frame, freezing_text, (x_pos, y_pos), font, font_scale, color, thickness)
    
    # Display probability
    if probability is not None:
        prob_text = f"FoG: {probability:.3f}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        color = (255, 0, 0) if is_positive else (0, 0, 0)
        
        (text_width, text_height), baseline = cv2.getTextSize(prob_text, font, font_scale, thickness)
        
        padding = 10
        x_pos = POSE_WIDTH - text_width - padding
        y_pos = text_height + padding
        
        cv2.rectangle(frame, 
                     (x_pos - 5, y_pos - text_height - 5), 
                     (x_pos + text_width + 5, y_pos + baseline + 5), 
                     (255, 255, 255), -1)
        
        cv2.putText(frame, prob_text, (x_pos, y_pos), font, font_scale, color, thickness)
    
    return frame

def create_video_with_imu(predictions, all_landmarks, gyro_data, timestamps, output_path):
    """Create video with pose skeleton (left) and IMU plot (right)"""
    if not predictions or not all_landmarks:
        print("Error: No predictions or landmarks to create video")
        return False
    
    # Load input video
    if not os.path.exists(INPUT_VIDEO_PATH):
        print(f"Error: Input video not found: {INPUT_VIDEO_PATH}")
        return False
    
    video_capture = cv2.VideoCapture(INPUT_VIDEO_PATH)
    if not video_capture.isOpened():
        print(f"Error: Could not open video: {INPUT_VIDEO_PATH}")
        return False
    
    print(f"✓ Loaded input video: {INPUT_VIDEO_PATH}")
    
    # Calculate window frames for IMU plot (e.g., 5 seconds at 30 FPS = 150 frames)
    window_frames = int(IMU_WINDOW_DURATION * VIDEO_FPS)
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))
    
    # Create prediction lookup
    pred_dict = {p['frame_index']: p for p in predictions}
    
    # Determine number of frames to process
    if PLOT_DURATION is not None:
        max_frames = min(len(all_landmarks), int(PLOT_DURATION * VIDEO_FPS))
    else:
        max_frames = len(all_landmarks)
    
    print(f"Creating video with {max_frames} frames...")
    
    for frame_idx in range(max_frames):
        # Read frame from input video
        ret, video_frame = video_capture.read()
        if not ret:
            print(f"Warning: Could not read frame {frame_idx} from video, using white background")
            video_frame = np.ones((VIDEO_HEIGHT, POSE_WIDTH, 3), dtype=np.uint8) * 255
        else:
            # Resize video frame to match pose frame dimensions
            video_frame = cv2.resize(video_frame, (POSE_WIDTH, VIDEO_HEIGHT))
        
        # Get prediction for this frame
        pred = pred_dict.get(frame_idx, None)
        is_positive = pred['prediction'] == 1 if pred else False
        probability = pred['probability'] if pred else None
        
        # Draw pose skeleton on video frame (left side)
        pose_frame = draw_pose_skeleton(video_frame, all_landmarks[frame_idx], is_positive, probability)
        
        # Create IMU plot frame (right side)
        imu_plot = create_imu_plot_frame(gyro_data, frame_idx, window_frames, timestamps)
        
        # Ensure IMU plot matches video height
        if imu_plot.shape[0] != VIDEO_HEIGHT or imu_plot.shape[1] != IMU_PLOT_WIDTH:
            imu_plot = cv2.resize(imu_plot, (IMU_PLOT_WIDTH, VIDEO_HEIGHT))
        
        # Combine pose frame and IMU plot horizontally
        combined_frame = np.hstack([pose_frame, imu_plot])
        
        # Write frame
        out.write(combined_frame)
        
        # Progress indicator
        if (frame_idx + 1) % 100 == 0:
            print(f"  Processed {frame_idx + 1}/{max_frames} frames...")
    
    video_capture.release()
    out.release()
    print(f"✓ Video saved to: {output_path}")
    
    return True

def main():
    """Main function"""
    print("=" * 80)
    print("Process Test Files - Video with IMU Data (Visualization Only)")
    print("=" * 80)
    print(f"Input JSON:   {INPUT_JSON_PATH}")
    if INPUT_IMU_JSON_PATH:
        print(f"Input IMU:    {INPUT_IMU_JSON_PATH}")
    print(f"Input Video:  {INPUT_VIDEO_PATH}")
    print(f"Output Video: {OUTPUT_VIDEO_PATH}")
    print("-" * 80)
    
    # Create output directory
    output_dir = os.path.dirname(OUTPUT_VIDEO_PATH)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    pose_data_list, imu_data_list, full_data = load_data()
    if pose_data_list is None:
        print("✗ Failed to load data. Exiting.")
        return
    
    # Extract landmarks and predictions
    print("\nProcessing pose data and predictions...")
    all_landmarks, timestamps, predictions = extract_landmarks_and_predictions(pose_data_list)
    print(f"✓ Extracted {len(all_landmarks)} frames with landmarks")
    print(f"✓ Extracted {len(predictions)} predictions")
    
    # Process IMU data
    print("\nProcessing IMU data...")
    imu_data = process_imu_data(imu_data_list, timestamps)
    print(f"✓ Aligned {len(imu_data)} IMU samples with pose frames")
    
    # Calculate statistics
    total_frames = len(predictions)
    positive_frames = sum(1 for p in predictions if p['prediction'] == 1)
    percentage = (positive_frames / total_frames) * 100.0 if total_frames > 0 else 0.0
    
    if predictions and any(p.get('probability', 0) > 0 for p in predictions):
        probabilities = [p.get('probability', 0.0) for p in predictions]
        prob_mean = np.mean(probabilities)
        prob_min = np.min(probabilities)
        prob_max = np.max(probabilities)
        
        print("\nPrediction Statistics:")
        print(f"  Total frames:     {total_frames}")
        print(f"  FoG frames:       {positive_frames}")
        print(f"  FoG percentage:   {percentage:.2f}%")
        print(f"  Probability mean: {prob_mean:.4f}")
        print(f"  Probability min:  {prob_min:.4f}")
        print(f"  Probability max:  {prob_max:.4f}")
    else:
        print("\nNo prediction probabilities found in data.")
        print(f"  Total frames: {total_frames}")
        print(f"  FoG frames:   {positive_frames}")
    
    # Create video
    print("\nCreating video with IMU data...")
    success = create_video_with_imu(predictions, all_landmarks, imu_data, timestamps, OUTPUT_VIDEO_PATH)
    
    if success:
        print("=" * 80)
        print("✓ Done!")
        print(f"✓ Video saved to: {OUTPUT_VIDEO_PATH}")
        print("=" * 80)
    else:
        print("\n✗ Failed to create video")

if __name__ == '__main__':
    main()

