#!/usr/bin/env python3
"""
Process mp_test*.json files using TensorFlow Keras hybrid model.
Outputs prediction percentages and generates videos with pose skeletons.
Red flash indicates positive predictions (FoG detected).

Usage:
  python process_test_files_kaggle.py

Input:
  - mp_test*.json files from system_level_test_runs/ (pose data)
  - imu_test*.json files from system_level_test_runs/ (IMU data)
  - fog_hybrid_model.h5 (hybrid model)

Output:
  - MP4 videos in output_videos/ with pose skeletons and red FoG flashes
  - Console output with statistics
"""

import json
import os
import numpy as np
import cv2

# TensorFlow for Kaggle (full tensorflow available)
try:
    import tensorflow as tf
    TF_AVAILABLE = True
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Keras version (tf.keras): {tf.keras.__version__}")
except ImportError:
    TF_AVAILABLE = False
    print("Error: TensorFlow not available.")
    exit(1)

# MediaPipe pose connections (33 landmarks)
# These are the standard connections for MediaPipe Pose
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

# Model configuration (matching tfapp.py - hybrid model)
MODEL_PATH = 'fog_hybrid_model.h5'  # Local path
TEST_DATA_DIR = 'system_level_test_runs'  # Where mp_test*.json files are
WINDOW_PTS = 300  # 10 seconds at 30Hz
LOWER_BODY_INDICES = [13, 14, 15, 16]  # left_knee, right_knee, left_ankle, right_ankle
NUM_KEYPOINTS = len(LOWER_BODY_INDICES)
NUM_IMU_FEATURES = 3  # 3 gyroscope features (AsX, AsY, AsZ)
SMOOTHING_WINDOW = 3
THRESHOLD = 0.25  # Updated to match tfapp.py threshold

# Video settings (match ViTPose training dimensions)
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 30
OUTPUT_VIDEO_DIR = 'output_videos'  # Local output directory

# Coordinate conversion: MediaPipe (normalized 0-1) -> ViTPose (pixel coordinates)
# ViTPose format: (x, y) - verified from videomodel.cpp line 172: x, y = keypoints[idx][0], keypoints[idx][1]
# MediaPipe processes frames at camera resolution (640x480), outputs normalized (0-1)
# ViTPose training data dimensions: 1280x720
# Conversion: normalized -> camera pixels (640x480) -> ViTPose pixels (1280x720)
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
VITPOSE_WIDTH = 1280
VITPOSE_HEIGHT = 720

def mp_to_vitpose(x_norm, y_norm, camera_w=CAMERA_WIDTH, camera_h=CAMERA_HEIGHT, 
                  target_w=VITPOSE_WIDTH, target_h=VITPOSE_HEIGHT):
    """Convert MediaPipe normalized coords to ViTPose pixel coords (x, y format)
    MediaPipe coords are normalized relative to camera resolution, scale to ViTPose resolution
    """
    # First convert normalized to camera pixels, then scale to target resolution
    x_camera = x_norm * camera_w
    y_camera = y_norm * camera_h
    # Scale from camera resolution to ViTPose resolution
    x_vitpose = x_camera * (target_w / camera_w)
    y_vitpose = y_camera * (target_h / camera_h)
    return x_vitpose, y_vitpose

def load_model():
    """Load Keras hybrid model (.h5) using TensorFlow's Keras"""
    if not TF_AVAILABLE:
        print("TensorFlow not available - model inference disabled")
        return None
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found: {MODEL_PATH}")
        return None
    
    try:
        # Use tf.keras (Keras 3.x bundled with TensorFlow 2.16+)
        print("Loading hybrid model...")
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print(f"Model loaded successfully from {MODEL_PATH}")
        
        print(f"Model input shape: {model.input_shape}")
        print(f"Model output shape: {model.output_shape}")
        
        # Run warmup inference with zeros to initialize LSTM state variables
        # Hybrid model has TWO inputs: [imu_input, pose_input]
        try:
            warmup_imu = np.zeros((1, WINDOW_PTS, NUM_IMU_FEATURES), dtype=np.float32)
            warmup_pose = np.zeros((1, WINDOW_PTS, NUM_KEYPOINTS * 2), dtype=np.float32)
            _ = model.predict([warmup_imu, warmup_pose], verbose=0)
            print("Model warmup complete (LSTM state initialized)")
        except Exception as e:
            print(f"Warning: Model warmup failed: {e}")
        
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return None

def smooth_keypoints(keypoints, window_size=3):
    """Apply moving average smoothing to keypoints
    
    Input shape: (batch, frames, features) where features can be NUM_KEYPOINTS * 2 or NUM_IMU_FEATURES
    Smoothing is applied along the frames dimension (axis 1).
    """
    # Pad along the frames dimension for edge handling
    padded = np.pad(keypoints, ((0,0), (window_size//2, window_size//2), (0,0)), mode='edge')
    smoothed = np.zeros_like(keypoints)
    for i in range(keypoints.shape[1]):
        smoothed[:, i, :] = np.mean(padded[:, i:i+window_size, :], axis=1)
    return smoothed

def smooth_landmarks(landmarks_list, window_size=3):
    """Apply moving average smoothing to all landmarks across frames"""
    if len(landmarks_list) < 2:
        return landmarks_list
    
    # Convert to numpy arrays: (frames, 33, 2) for x, y coordinates
    n_frames = len(landmarks_list)
    n_landmarks = len(landmarks_list[0]) if landmarks_list else 33
    
    # Extract x, y coordinates
    coords = np.zeros((n_frames, n_landmarks, 2))
    for i, frame_landmarks in enumerate(landmarks_list):
        for j, lm in enumerate(frame_landmarks[:n_landmarks]):
            coords[i, j, 0] = lm.get('x', 0.0)
            coords[i, j, 1] = lm.get('y', 0.0)
    
    # Apply smoothing: reshape to (1, frames, landmarks*2) for compatibility with new smooth_keypoints
    coords_reshaped = coords.reshape(1, n_frames, n_landmarks * 2)
    smoothed_coords = smooth_keypoints(coords_reshaped, window_size=window_size)
    smoothed_coords = smoothed_coords.reshape(n_frames, n_landmarks, 2)
    
    # Reconstruct landmark dictionaries with smoothed coordinates
    smoothed_landmarks = []
    for i, frame_landmarks in enumerate(landmarks_list):
        smoothed_frame = []
        for j, lm in enumerate(frame_landmarks[:n_landmarks]):
            smoothed_frame.append({
                'x': float(smoothed_coords[i, j, 0]),
                'y': float(smoothed_coords[i, j, 1]),
                'z': lm.get('z', 0.0),
                'visibility': lm.get('visibility', 1.0)
            })
        # Add any extra landmarks beyond n_landmarks
        if len(frame_landmarks) > n_landmarks:
            smoothed_frame.extend(frame_landmarks[n_landmarks:])
        smoothed_landmarks.append(smoothed_frame)
    
    return smoothed_landmarks

def calculate_motion_features(keypoints):
    """Calculate frame-to-frame motion differences"""
    differences = keypoints[:, 1:, :] - keypoints[:, :-1, :]
    first_frame = np.zeros_like(keypoints[:, 0:1, :])
    return np.concatenate([first_frame, differences], axis=1)

def downsample_imu_to_pose_rate(imu_data_list, pose_timestamps):
    """Downsample IMU data to match pose frame rate by averaging
    
    IMU typically samples at 50-128Hz, but pose is at 30Hz.
    For each pose frame, we average all IMU samples within that frame's time window.
    
    Args:
        imu_data_list: List of IMU data dicts with 'timestamp' and 'gyro' fields
        pose_timestamps: Array of pose frame timestamps (30Hz)
    
    Returns:
        np.array of shape (n_frames, 3) with averaged gyroscope values
    """
    if not imu_data_list or len(pose_timestamps) == 0:
        return np.zeros((len(pose_timestamps), 3), dtype=np.float32)
    
    # Sort IMU data by timestamp
    imu_sorted = sorted(imu_data_list, key=lambda x: x.get('timestamp', 0))
    
    # Calculate time step between pose frames
    if len(pose_timestamps) > 1:
        pose_dt = np.mean(np.diff(pose_timestamps))
    else:
        pose_dt = 1.0 / 30.0  # Default to 30Hz
    
    downsampled = []
    
    for i, pose_ts in enumerate(pose_timestamps):
        # Define time window for this pose frame
        # Window is centered on the pose timestamp
        window_start = pose_ts - pose_dt / 2
        window_end = pose_ts + pose_dt / 2
        
        # Collect all IMU samples within this window
        window_samples = []
        for imu_sample in imu_sorted:
            imu_ts = imu_sample.get('timestamp', 0)
            if window_start <= imu_ts < window_end:
                gyro = imu_sample.get('gyro', {})
                window_samples.append([
                    gyro.get('x', 0.0),
                    gyro.get('y', 0.0),
                    gyro.get('z', 0.0)
                ])
        
        # Average all samples in the window (or use zeros if no samples)
        if window_samples:
            avg_gyro = np.mean(window_samples, axis=0)
            downsampled.append(avg_gyro)
        else:
            # No IMU data in this window - use nearest neighbor or zeros
            min_diff = float('inf')
            nearest_gyro = [0.0, 0.0, 0.0]
            for imu_sample in imu_sorted:
                diff = abs(imu_sample.get('timestamp', 0) - pose_ts)
                if diff < min_diff:
                    min_diff = diff
                    gyro = imu_sample.get('gyro', {})
                    nearest_gyro = [
                        gyro.get('x', 0.0),
                        gyro.get('y', 0.0),
                        gyro.get('z', 0.0)
                    ]
            downsampled.append(nearest_gyro)
    
    return np.array(downsampled, dtype=np.float32)

def process_pose_json_for_inference(json_path):
    """Load and process pose + IMU JSON file for hybrid model inference
    
    Returns: (pose_features, imu_features, timestamps, all_landmarks, original_frame_count)
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    pose_data_list = data.get('pose_data', [])
    imu_data_list = data.get('imu_data', [])
    
    # If no IMU data in main file, try to load from corresponding imu_test*.json
    if not imu_data_list:
        # Extract the test number from filename (e.g., mp_test10.json -> 10)
        basename = os.path.basename(json_path)
        if basename.startswith('mp_test') and basename.endswith('.json'):
            test_num = basename.replace('mp_test', '').replace('.json', '')
            imu_json_path = json_path.replace(basename, f'imu_test{test_num}.json')
            
            if os.path.exists(imu_json_path):
                print(f"  Loading IMU data from: {os.path.basename(imu_json_path)}")
                try:
                    with open(imu_json_path, 'r') as imu_f:
                        imu_data = json.load(imu_f)
                        imu_data_list = imu_data.get('imu_data', [])
                        print(f"  Loaded {len(imu_data_list)} IMU samples from separate file")
                except Exception as e:
                    print(f"  Warning: Failed to load IMU file: {e}")
                    imu_data_list = []
            else:
                print(f"  Warning: No IMU data found in main file or {os.path.basename(imu_json_path)}")
                print(f"  Using zero-filled IMU data (pose-only mode)")
    
    if not pose_data_list:
        return None, None, None, None, None, f"No pose_data found in JSON. Keys: {list(data.keys())}"
    
    # Extract keypoints 13, 14, 15, 16 (left_knee, right_knee, left_ankle, right_ankle)
    keypoints_list = []
    timestamps = []
    all_landmarks = []  # Store all landmarks for video generation
    skipped_frames = 0
    
    for frame_data in pose_data_list:
        landmarks = frame_data.get('landmarks', [])
        if len(landmarks) < 17:  # Need at least index 16
            skipped_frames += 1
            continue
        
        # Extract x, y coordinates for indices 13, 14, 15, 16
        # Convert MediaPipe normalized (0-1) to ViTPose pixel coordinates
        frame_kp = []
        for idx in LOWER_BODY_INDICES:
            if idx < len(landmarks):
                landmark = landmarks[idx]
                x, y = mp_to_vitpose(landmark['x'], landmark['y'])
                frame_kp.extend([x, y])
            else:
                frame_kp.extend([0.0, 0.0])
        
        keypoints_list.append(frame_kp)
        timestamps.append(frame_data.get('timestamp', 0))
        # Store scaled landmarks for video (convert all 33 landmarks from normalized to ViTPose pixel coords)
        scaled_landmarks = []
        for lm in landmarks:
            x_vitpose, y_vitpose = mp_to_vitpose(lm['x'], lm['y'])
            scaled_landmarks.append({
                'x': x_vitpose,
                'y': y_vitpose,
                'z': lm.get('z', 0.0),
                'visibility': lm.get('visibility', 1.0)
            })
        all_landmarks.append(scaled_landmarks)
    
    # Track original frame count before padding
    original_frame_count = len(keypoints_list)
    
    if len(keypoints_list) < WINDOW_PTS:
        return None, None, None, None, None, f"Insufficient frames: {len(keypoints_list)} < {WINDOW_PTS} required"
    
    # Convert to numpy array: (frames, 8) where 8 = 4 keypoints * 2 coordinates
    keypoints = np.array(keypoints_list, dtype=np.float32)
    timestamps = np.array(timestamps)
    
    # Downsample IMU data to match pose frame rate (proper averaging)
    print(f"  Downsampling IMU data: {len(imu_data_list)} samples → {len(timestamps)} frames")
    imu_features = downsample_imu_to_pose_rate(imu_data_list, timestamps)
    
    # Process pose features
    # Shape: (1, n_frames, 8) - 8 features = 4 keypoints × 2 coords
    keypoints_reshaped = keypoints.reshape(1, len(keypoints), NUM_KEYPOINTS * 2)
    keypoints_smoothed = smooth_keypoints(keypoints_reshaped, window_size=SMOOTHING_WINDOW)
    keypoints_processed = keypoints_smoothed.reshape(len(keypoints), NUM_KEYPOINTS * 2)
    
    # Calculate motion features
    keypoints_motion = calculate_motion_features(keypoints_processed.reshape(1, len(keypoints_processed), NUM_KEYPOINTS * 2))
    keypoints_motion = keypoints_motion.reshape(len(keypoints_processed), NUM_KEYPOINTS * 2)
    
    # Process IMU features (smooth IMU data)
    imu_reshaped = imu_features.reshape(1, len(imu_features), NUM_IMU_FEATURES)
    imu_smoothed = smooth_keypoints(imu_reshaped, window_size=SMOOTHING_WINDOW)
    imu_processed = imu_smoothed.reshape(len(imu_features), NUM_IMU_FEATURES)
    
    # Apply smoothing to all landmarks for video visualization
    all_landmarks_smoothed = smooth_landmarks(all_landmarks, window_size=SMOOTHING_WINDOW)
    
    return keypoints_motion, imu_processed, timestamps, all_landmarks_smoothed, original_frame_count

def draw_pose_skeleton(frame, landmarks, is_positive=False, probability=None):
    """Draw pose skeleton on a white background frame using scaled coordinates"""
    # Create white background
    frame.fill(255)
    
    if not landmarks or len(landmarks) < 33:
        return frame
    
    # Draw connections (landmarks are already in pixel coordinates)
    for connection in POSE_CONNECTIONS:
        start_idx, end_idx = connection
        if start_idx < len(landmarks) and end_idx < len(landmarks):
            start_landmark = landmarks[start_idx]
            end_landmark = landmarks[end_idx]
            
            # Skip if visibility is too low
            if start_landmark.get('visibility', 1.0) < 0.5 or end_landmark.get('visibility', 1.0) < 0.5:
                continue
            
            # Coordinates are already scaled to pixel coordinates
            x1 = int(start_landmark['x'])
            y1 = int(start_landmark['y'])
            x2 = int(end_landmark['x'])
            y2 = int(end_landmark['y'])
            
            # Draw line (black)
            cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 0), 2)
    
    # Draw landmarks (black circles) - coordinates already scaled
    for i, landmark in enumerate(landmarks[:33]):
        if landmark.get('visibility', 1.0) < 0.5:
            continue
        
        x = int(landmark['x'])
        y = int(landmark['y'])
        cv2.circle(frame, (x, y), 3, (0, 0, 0), -1)
    
    # Flash red overlay if positive prediction
    if is_positive:
        # Create red overlay with transparency
        red_overlay = frame.copy()
        red_overlay[:, :] = [0, 0, 255]  # Red in BGR
        frame = cv2.addWeighted(frame, 0.7, red_overlay, 0.3, 0)
    
    # Display probability in top right corner
    if probability is not None:
        prob_text = f"FoG Prob: {probability:.3f}"
        # Set text properties
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.8
        thickness = 2
        color = (255, 0, 0) if is_positive else (0, 0, 0)  # Red if positive, black otherwise
        
        # Get text size to position it properly
        (text_width, text_height), baseline = cv2.getTextSize(prob_text, font, font_scale, thickness)
        
        # Position in top right corner with padding
        padding = 10
        x_pos = VIDEO_WIDTH - text_width - padding
        y_pos = text_height + padding
        
        # Draw white background rectangle for better visibility
        cv2.rectangle(frame, 
                     (x_pos - 5, y_pos - text_height - 5), 
                     (x_pos + text_width + 5, y_pos + baseline + 5), 
                     (255, 255, 255), -1)
        
        # Draw text
        cv2.putText(frame, prob_text, (x_pos, y_pos), font, font_scale, color, thickness)
    
    return frame

def run_inference_on_file(model, json_path):
    """Run hybrid model inference on a JSON file and return predictions with landmarks and stats"""
    # Process the JSON file
    result = process_pose_json_for_inference(json_path)
    if result[0] is None:
        error_msg = result[5] if len(result) > 5 and isinstance(result[5], str) else "Insufficient data or processing error"
        return None, None, None, error_msg
    
    pose_features, imu_features, timestamps, all_landmarks, original_frame_count = result
    
    # Create sliding windows of WINDOW_PTS frames (no overlap, matching tfapp.py)
    predictions = []
    
    n_frames = len(pose_features)
    # Calculate number of windows (no overlap, 10 seconds each)
    n_windows = (n_frames - WINDOW_PTS) // WINDOW_PTS + 1
    
    if n_frames < WINDOW_PTS:
        return None, None, None, f"Insufficient frames: {n_frames} < {WINDOW_PTS} required"
    
    for w in range(n_windows):
        start_idx = w * WINDOW_PTS
        end_idx = (w + 1) * WINDOW_PTS
        
        if end_idx > n_frames:
            start_idx = n_frames - WINDOW_PTS
            end_idx = n_frames
        
        if start_idx < 0:
            break
        
        # Prepare TWO separate inputs for the hybrid model
        # IMU input: shape (1, WINDOW_PTS, 3)
        imu_window = imu_features[start_idx:end_idx].reshape(1, WINDOW_PTS, NUM_IMU_FEATURES).astype(np.float32)
        # Pose input: shape (1, WINDOW_PTS, 8)
        pose_window = pose_features[start_idx:end_idx].reshape(1, WINDOW_PTS, NUM_KEYPOINTS * 2).astype(np.float32)
        
        # Run inference with TWO inputs: [imu_input, pose_input]
        try:
            prediction = model.predict([imu_window, pose_window], verbose=0)
            
            # Model output shape: (batch, timesteps, 1) or (batch, 1)
            if len(prediction.shape) == 3:
                # (batch, timesteps, 1) - take first batch, all timesteps
                pred_values = prediction[0, :, 0]
            elif len(prediction.shape) == 2:
                if prediction.shape[1] == 1:
                    # (batch, 1) - single prediction for the window
                    pred_value = prediction[0, 0]
                    pred_values = np.full(WINDOW_PTS, pred_value)
                else:
                    # (batch, timesteps) - take first batch
                    pred_values = prediction[0, :]
            else:
                # Single value
                pred_values = np.full(WINDOW_PTS, float(prediction))
            
            # Store prediction for each frame in the window
            window_timestamps = timestamps[start_idx:end_idx]
            for i, ts in enumerate(window_timestamps):
                frame_idx = start_idx + i
                
                prob = float(pred_values[i])
                # Use threshold of 0.75 (optimal from training)
                pred_binary = 1 if prob > THRESHOLD else 0
                
                predictions.append({
                    'timestamp': float(ts),
                    'probability': prob,
                    'prediction': pred_binary,
                    'frame_index': frame_idx
                })
        except Exception as e:
            print(f"  Error during inference on window {w}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Sort by timestamp
    predictions.sort(key=lambda x: x['timestamp'])
    
    # Calculate probability statistics
    if predictions:
        probabilities = [p['probability'] for p in predictions]
        prob_stats = {
            'min': float(np.min(probabilities)),
            'max': float(np.max(probabilities)),
            'mean': float(np.mean(probabilities)),
            'count_above_0.5': sum(1 for p in probabilities if p > 0.5),
            'count_above_0.75': sum(1 for p in probabilities if p > THRESHOLD),
            'percentage_above_0.5': round(sum(1 for p in probabilities if p > 0.5) / len(probabilities) * 100, 2),
            'percentage_above_0.75': round(sum(1 for p in probabilities if p > THRESHOLD) / len(probabilities) * 100, 2)
        }
    else:
        prob_stats = None
    
    return predictions, all_landmarks, prob_stats, None

def create_video(predictions, all_landmarks, output_path):
    """Create video with pose skeletons and red flash for positive predictions"""
    if not predictions or not all_landmarks:
        print("No predictions or landmarks to create video")
        return False
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))
    
    # Create a mapping from frame index to prediction
    pred_dict = {p['frame_index']: p for p in predictions}
    
    print(f"Creating video with {len(all_landmarks)} frames...")
    
    for frame_idx, landmarks in enumerate(all_landmarks):
        # Get prediction for this frame
        pred = pred_dict.get(frame_idx, None)
        is_positive = pred['prediction'] == 1 if pred else False
        probability = pred['probability'] if pred else None
        
        # Create frame with white background
        frame = np.ones((VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8) * 255
        
        # Draw pose skeleton with probability
        frame = draw_pose_skeleton(frame, landmarks, is_positive, probability)
        
        # Write frame
        out.write(frame)
    
    out.release()
    print(f"Video saved to: {output_path}")
    return True

def calculate_percentage(predictions):
    """Calculate percentage of positive predictions"""
    if not predictions:
        return 0.0, 0, 0
    
    total_frames = len(predictions)
    positive_frames = sum(1 for p in predictions if p['prediction'] == 1)
    percentage = (positive_frames / total_frames) * 100.0
    
    return percentage, positive_frames, total_frames

def main():
    """Main function to process all test files"""
    # Create output directory
    os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)
    
    # Load model
    print("Loading hybrid model...")
    model = load_model()
    if model is None:
        print("Failed to load model. Exiting.")
        return
    
    # Find mp_test*.json files in system_level_test_runs/
    test_files = []
    
    if os.path.exists(TEST_DATA_DIR):
        print(f"Searching for mp_test*.json files in {TEST_DATA_DIR}/...")
        
        # Find all mp_test*.json files
        import glob
        test_files = sorted(glob.glob(os.path.join(TEST_DATA_DIR, 'mp_test*.json')))
        
        if test_files:
            print(f"Found {len(test_files)} test file(s):")
            for tf in test_files:
                print(f"  - {os.path.basename(tf)}")
        else:
            print(f"No mp_test*.json files found in {TEST_DATA_DIR}/")
            return
    else:
        print(f"Error: {TEST_DATA_DIR}/ directory not found!")
        return
    
    print(f"\nFound {len(test_files)} test file(s).\n")
    print("=" * 100)
    print(f"{'File':<20} {'Total':<10} {'Positives':<10} {'%':<8} {'Min Prob':<10} {'Max Prob':<10} {'Mean Prob':<10}")
    print("=" * 100)
    
    results = []
    
    for json_file in test_files:
        basename = os.path.basename(json_file)
        print(f"\nProcessing {basename}...")
        
        predictions, all_landmarks, prob_stats, error = run_inference_on_file(model, json_file)
        
        if error:
            print(f"  ERROR: {error}")
            results.append({
                'file': basename,
                'error': error
            })
            print(f"{basename:<20} ERROR")
            continue
        
        percentage, positives, total = calculate_percentage(predictions)
        
        results.append({
            'file': basename,
            'percentage': percentage,
            'positives': positives,
            'total': total,
            'prob_stats': prob_stats
        })
        
        # Print results with probability statistics
        if prob_stats:
            print(f"{basename:<20} {total:<10} {positives:<10} {percentage:>6.2f}% {prob_stats['min']:>9.4f} {prob_stats['max']:>9.4f} {prob_stats['mean']:>9.4f}")
            print(f"  Probability Stats:")
            print(f"    Above 0.5: {prob_stats['count_above_0.5']}/{total} ({prob_stats['percentage_above_0.5']}%)")
            print(f"    Above 0.75: {prob_stats['count_above_0.75']}/{total} ({prob_stats['percentage_above_0.75']}%)")
        else:
            print(f"{basename:<20} {total:<10} {positives:<10} {percentage:>6.2f}%")
        
        # Create video
        video_filename = basename.replace('.json', '_predictions.mp4')
        video_path = os.path.join(OUTPUT_VIDEO_DIR, video_filename)
        
        print(f"  Creating video: {video_filename}...")
        create_video(predictions, all_landmarks, video_path)
    
    print("=" * 100)
    print("\nSummary:")
    print("-" * 100)
    
    for result in results:
        if 'error' in result:
            print(f"{result['file']:<20} ERROR: {result['error']}")
        else:
            stats = result['prob_stats']
            if stats:
                print(f"{result['file']:<20} {result['percentage']:>6.2f}% positive ({result['positives']}/{result['total']}) | " +
                      f"Prob: min={stats['min']:.4f}, max={stats['max']:.4f}, mean={stats['mean']:.4f}")
            else:
                print(f"{result['file']:<20} {result['percentage']:>6.2f}% positive ({result['positives']}/{result['total']})")
    
    # Calculate overall statistics if all succeeded
    successful_results = [r for r in results if 'error' not in r]
    if successful_results:
        total_all_frames = sum(r['total'] for r in successful_results)
        total_all_positives = sum(r['positives'] for r in successful_results)
        overall_percentage = (total_all_positives / total_all_frames) * 100.0 if total_all_frames > 0 else 0.0
        
        print("-" * 100)
        print(f"{'OVERALL':<20} {overall_percentage:>6.2f}% positive ({total_all_positives}/{total_all_frames} frames)")
        print("=" * 100)
    
    print(f"\nVideos saved to: {OUTPUT_VIDEO_DIR}")

if __name__ == '__main__':
    main()

