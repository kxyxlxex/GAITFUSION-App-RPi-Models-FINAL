#!/usr/bin/env python3
"""
Process mp_test*.json files using TensorFlow Lite model on Kaggle.
Outputs prediction percentages and generates videos with pose skeletons.
Red flash indicates positive predictions (FoG detected).

IMPORTANT: Update the following paths for your Kaggle environment:
- MODEL_PATH: Path to your fog_video_model.tflite file
- OUTPUT_VIDEO_DIR: Where to save output videos
- json_pattern: Pattern to find mp_test*.json files
"""

import json
import os
import numpy as np
import cv2

# TensorFlow for Kaggle (full tensorflow available)
try:
    import tensorflow as tf
    tflite = tf.lite
    TFLITE_AVAILABLE = True
except ImportError:
    TFLITE_AVAILABLE = False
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

# Model configuration (matching app.py)
MODEL_PATH = '/kaggle/input/process-test-files-kaggle/fog_video_model.tflite'
WINDOW_PTS = 300  # 10 seconds at 30Hz
LOWER_BODY_INDICES = [13, 14, 15, 16]  # left_knee, right_knee, left_ankle, right_ankle
NUM_KEYPOINTS = len(LOWER_BODY_INDICES)
SMOOTHING_WINDOW = 3
THRESHOLD = 0.75

# Video settings (match ViTPose training dimensions)
VIDEO_WIDTH = 1280
VIDEO_HEIGHT = 720
VIDEO_FPS = 30
OUTPUT_VIDEO_DIR = '/kaggle/working/videos'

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
    """Load TensorFlow Lite model"""
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found: {MODEL_PATH}")
        return None
    
    try:
        interpreter = tflite.Interpreter(MODEL_PATH)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        
        print(f"Model loaded successfully. Expected input shape: {input_details[0]['shape']}")
        return interpreter, input_details, output_details
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def smooth_keypoints(keypoints, window_size=3):
    """Apply moving average smoothing to keypoints"""
    # keypoints shape: (1, frames, num_keypoints, 2)
    # Need to pad along the frames dimension (axis 1)
    pad_width = ((0, 0), (window_size//2, window_size//2), (0, 0), (0, 0))
    padded = np.pad(keypoints, pad_width, mode='edge')
    smoothed = np.zeros_like(keypoints)
    for i in range(keypoints.shape[1]):
        smoothed[:, i, :, :] = np.mean(padded[:, i:i+window_size, :, :], axis=1)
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
    
    # Apply smoothing: reshape to (1, frames, landmarks, 2) for compatibility
    coords_reshaped = coords.reshape(1, n_frames, n_landmarks, 2)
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

def process_pose_json_for_inference(json_path):
    """Load and process pose JSON file for model inference"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    pose_data_list = data.get('pose_data', [])
    if not pose_data_list:
        return None, None, None, f"No pose_data found in JSON. Keys: {list(data.keys())}"
    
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
    
    # Pad with the last real frame if we have fewer than WINDOW_PTS frames
    n_frames = len(keypoints_list)
    if n_frames < WINDOW_PTS:
        padding_needed = WINDOW_PTS - n_frames
        if n_frames > 0:
            # Get the last real frame's data
            last_keypoint = keypoints_list[-1]
            last_timestamp = timestamps[-1]
            last_landmarks = all_landmarks[-1]
            
            # Pad by repeating the last frame
            keypoints_list.extend([last_keypoint] * padding_needed)
            timestamps.extend([last_timestamp] * padding_needed)
            all_landmarks.extend([last_landmarks] * padding_needed)
            print(f"  Padded {padding_needed} frames with last frame (had {n_frames} frames, need {WINDOW_PTS})")
        else:
            # No frames at all - pad with zeros as fallback
            zero_keypoint = [0.0] * (NUM_KEYPOINTS * 2)
            keypoints_list.extend([zero_keypoint] * padding_needed)
            timestamps.extend([0.0] * padding_needed)
            empty_landmarks = [{'x': 0.0, 'y': 0.0, 'z': 0.0, 'visibility': 0.0}] * 33
            all_landmarks.extend([empty_landmarks] * padding_needed)
            print(f"  Padded {padding_needed} frames with zeros (no frames available)")
    
    # Convert to numpy array: (frames, 8) where 8 = 4 keypoints * 2 coordinates
    keypoints = np.array(keypoints_list, dtype=np.float32)
    timestamps = np.array(timestamps)
    
    # Apply smoothing
    keypoints_reshaped = keypoints.reshape(1, len(keypoints), NUM_KEYPOINTS, 2)
    keypoints_smoothed = smooth_keypoints(keypoints_reshaped, window_size=SMOOTHING_WINDOW)
    keypoints_processed = keypoints_smoothed.reshape(len(keypoints), NUM_KEYPOINTS * 2)
    
    # Calculate motion features
    keypoints_motion = calculate_motion_features(keypoints_processed.reshape(1, len(keypoints_processed), NUM_KEYPOINTS * 2))
    keypoints_motion = keypoints_motion.reshape(len(keypoints_processed), NUM_KEYPOINTS * 2)
    
    # Apply smoothing to all landmarks for video visualization
    all_landmarks_smoothed = smooth_landmarks(all_landmarks, window_size=SMOOTHING_WINDOW)
    
    return keypoints_motion, timestamps, all_landmarks_smoothed, original_frame_count

def draw_pose_skeleton(frame, landmarks, is_positive=False):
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
    
    return frame

def run_inference_on_file(interpreter, input_details, output_details, json_path):
    """Run model inference on a JSON file and return predictions with landmarks"""
    # Process the JSON file
    result = process_pose_json_for_inference(json_path)
    if result[0] is None:
        error_msg = result[3] if len(result) > 3 and isinstance(result[3], str) else "Insufficient data or processing error"
        return None, None, error_msg
    
    keypoints, timestamps, all_landmarks, original_frame_count = result
    
    # Create sliding windows of WINDOW_PTS frames (no overlap, matching app.py)
    predictions = []
    
    n_frames = len(keypoints)
    # After padding, we should have at least WINDOW_PTS frames
    # Calculate number of windows (no overlap, 10 seconds each)
    # If there's a remainder, don't predict on the last stretch - just stop
    n_windows = n_frames // WINDOW_PTS
    
    if n_windows == 0:
        return None, None, f"Insufficient frames after padding: {n_frames} < {WINDOW_PTS} required"
    
    for w in range(n_windows):
        start_idx = w * WINDOW_PTS
        end_idx = (w + 1) * WINDOW_PTS
        
        # Skip if this window would go beyond available frames
        if end_idx > n_frames:
            break
        
        window_data = keypoints[start_idx:end_idx]
        
        # Ensure correct shape: (1, 300, 8)
        window_input = window_data.reshape(1, WINDOW_PTS, NUM_KEYPOINTS * 2).astype(np.float32)
        
        # Run inference
        try:
            interpreter.set_tensor(input_details[0]['index'], window_input)
            interpreter.invoke()
            prediction = interpreter.get_tensor(output_details[0]['index'])
            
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
            # Only store predictions for actual (non-padded) frames
            window_timestamps = timestamps[start_idx:end_idx]
            for i, ts in enumerate(window_timestamps):
                frame_idx = start_idx + i
                # Only include actual frames (not padded ones)
                if frame_idx >= original_frame_count:
                    continue
                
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
            print(f"Error during inference: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Sort by timestamp
    predictions.sort(key=lambda x: x['timestamp'])
    
    return predictions, all_landmarks, None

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
        
        # Create frame with white background
        frame = np.ones((VIDEO_HEIGHT, VIDEO_WIDTH, 3), dtype=np.uint8) * 255
        
        # Draw pose skeleton
        frame = draw_pose_skeleton(frame, landmarks, is_positive)
        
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
    print("Loading model...")
    model_result = load_model()
    if model_result is None:
        print("Failed to load model. Exiting.")
        return
    
    interpreter, input_details, output_details = model_result
    
    # Find mp_test2, 3, 4, 5, 6, 7.json files
    dataset_path = '/kaggle/input/process-test-files-kaggle'
    test_files = []
    for num in [2, 3, 4, 5, 6, 7]:
        json_file = os.path.join(dataset_path, f'mp_test{num}.json')
        if os.path.exists(json_file):
            test_files.append(json_file)
        else:
            print(f"Warning: {json_file} not found")
    
    if not test_files:
        print("No mp_test*.json files found (2, 3, 4, 5, 6, 7).")
        return
    
    print(f"\nFound {len(test_files)} test file(s).\n")
    print("=" * 70)
    print(f"{'File':<20} {'Total Frames':<15} {'Positives':<12} {'Percentage':<12}")
    print("=" * 70)
    
    results = []
    
    for json_file in test_files:
        predictions, all_landmarks, error = run_inference_on_file(interpreter, input_details, output_details, json_file)
        
        if error:
            print(f"{json_file:<20} ERROR: {error}")
            results.append({
                'file': json_file,
                'error': error
            })
            continue
        
        percentage, positives, total = calculate_percentage(predictions)
        
        # Debug: show probability statistics
        if predictions:
            probs = [p['probability'] for p in predictions]
            print(f"  Probability stats: min={min(probs):.3f}, max={max(probs):.3f}, mean={np.mean(probs):.3f}")
        
        results.append({
            'file': json_file,
            'percentage': percentage,
            'positives': positives,
            'total': total
        })
        
        print(f"{json_file:<20} {total:<15} {positives:<12} {percentage:>10.2f}%")
        
        # Create video
        video_filename = os.path.basename(json_file).replace('.json', '_predictions.mp4')
        video_path = os.path.join(OUTPUT_VIDEO_DIR, video_filename)
        
        print(f"  Creating video: {video_filename}...")
        create_video(predictions, all_landmarks, video_path)
    
    print("=" * 70)
    print("\nSummary:")
    print("-" * 70)
    
    for result in results:
        if 'error' in result:
            print(f"{result['file']:<20} ERROR: {result['error']}")
        else:
            print(f"{result['file']:<20} {result['percentage']:>10.2f}% positive ({result['positives']}/{result['total']} frames)")
    
    # Calculate overall statistics if all succeeded
    successful_results = [r for r in results if 'error' not in r]
    if successful_results:
        total_all_frames = sum(r['total'] for r in successful_results)
        total_all_positives = sum(r['positives'] for r in successful_results)
        overall_percentage = (total_all_positives / total_all_frames) * 100.0 if total_all_frames > 0 else 0.0
        
        print("-" * 70)
        print(f"{'OVERALL':<20} {total_all_frames:<15} {total_all_positives:<12} {overall_percentage:>10.2f}%")
        print("=" * 70)
    
    print(f"\nVideos saved to: {OUTPUT_VIDEO_DIR}")

if __name__ == '__main__':
    main()

