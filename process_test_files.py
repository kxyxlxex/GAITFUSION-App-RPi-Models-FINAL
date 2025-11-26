#!/usr/bin/env python3
"""
Process mp_test*.json files using the TensorFlow Lite model.
Outputs prediction percentages (positive predictions / total frames).
"""

import json
import os
import numpy as np
import glob

# Try to import TensorFlow Lite
try:
    import tflite_runtime.interpreter as tflite
    TFLITE_AVAILABLE = True
except ImportError:
    try:
        import tensorflow as tf
        TFLITE_AVAILABLE = True
        tflite = tf.lite
    except ImportError:
        TFLITE_AVAILABLE = False
        print("Error: TensorFlow Lite not available.")
        exit(1)

# Model configuration (matching app.py)
MODEL_PATH = 'fog_video_model.tflite'
WINDOW_PTS = 300  # 10 seconds at 30Hz
LOWER_BODY_INDICES = [13, 14, 15, 16]  # left_knee, right_knee, left_ankle, right_ankle
NUM_KEYPOINTS = len(LOWER_BODY_INDICES)
SMOOTHING_WINDOW = 3
THRESHOLD = 0.75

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
        if hasattr(tflite, 'Interpreter'):
            # tflite_runtime
            interpreter = tflite.Interpreter(model_path=MODEL_PATH)
        else:
            # tensorflow.lite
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
    padded = np.pad(keypoints, ((0,0), (window_size//2, window_size//2), (0,0)), mode='edge')
    smoothed = np.zeros_like(keypoints)
    for i in range(keypoints.shape[1]):
        smoothed[:, i, :] = np.mean(padded[:, i:i+window_size, :], axis=1)
    return smoothed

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
        return None, None
    
    # Extract keypoints 13, 14, 15, 16 (left_knee, right_knee, left_ankle, right_ankle)
    keypoints_list = []
    timestamps = []
    
    for frame_data in pose_data_list:
        landmarks = frame_data.get('landmarks', [])
        if len(landmarks) < 17:  # Need at least index 16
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
    
    if len(keypoints_list) < WINDOW_PTS:
        return None, None
    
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
    
    return keypoints_motion, timestamps

def run_inference_on_file(interpreter, input_details, output_details, json_path):
    """Run model inference on a JSON file and return predictions"""
    # Process the JSON file
    keypoints, timestamps = process_pose_json_for_inference(json_path)
    if keypoints is None:
        return None, "Insufficient data or processing error"
    
    # Create sliding windows of WINDOW_PTS frames (no overlap, matching app.py)
    predictions = []
    
    n_frames = len(keypoints)
    if n_frames < WINDOW_PTS:
        return None, f"Insufficient frames: {n_frames} < {WINDOW_PTS} required"
    
    # Calculate number of windows (no overlap, matching app.py)
    n_windows = (n_frames - WINDOW_PTS) // WINDOW_PTS + 1
    
    for w in range(n_windows):
        start_idx = w * WINDOW_PTS
        end_idx = (w + 1) * WINDOW_PTS
        
        if end_idx > n_frames:
            # Last window - take from the end
            start_idx = n_frames - WINDOW_PTS
            end_idx = n_frames
        
        if start_idx < 0:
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
            window_timestamps = timestamps[start_idx:end_idx]
            for i, ts in enumerate(window_timestamps):
                prob = float(pred_values[i])
                # Use threshold of 0.75 (optimal from training)
                pred_binary = 1 if prob > THRESHOLD else 0
                
                predictions.append({
                    'timestamp': float(ts),
                    'probability': prob,
                    'prediction': pred_binary
                })
        except Exception as e:
            print(f"Error during inference: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Sort by timestamp
    predictions.sort(key=lambda x: x['timestamp'])
    
    return predictions, None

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
    # Load model
    print("Loading model...")
    model_result = load_model()
    if model_result is None:
        print("Failed to load model. Exiting.")
        return
    
    interpreter, input_details, output_details = model_result
    
    # Find all mp_test*.json files
    test_files = sorted(glob.glob('mp_test*.json'))
    
    if not test_files:
        print("No mp_test*.json files found.")
        return
    
    print(f"\nFound {len(test_files)} test file(s).\n")
    print("=" * 70)
    print(f"{'File':<20} {'Total Frames':<15} {'Positives':<12} {'Percentage':<12}")
    print("=" * 70)
    
    results = []
    
    for json_file in test_files:
        predictions, error = run_inference_on_file(interpreter, input_details, output_details, json_file)
        
        if error:
            print(f"{json_file:<20} ERROR: {error}")
            results.append({
                'file': json_file,
                'error': error
            })
            continue
        
        percentage, positives, total = calculate_percentage(predictions)
        results.append({
            'file': json_file,
            'percentage': percentage,
            'positives': positives,
            'total': total
        })
        
        print(f"{json_file:<20} {total:<15} {positives:<12} {percentage:>10.2f}%")
    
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

if __name__ == '__main__':
    main()

