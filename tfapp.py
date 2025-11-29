from flask import Flask, render_template, Response, jsonify, request
import cv2
import mediapipe as mp
import numpy as np
import json
import os
from datetime import datetime
from threading import Thread, Lock
import threading
import time
from picamera2 import Picamera2
import asyncio
import bleak
from collections import deque
from imu_handler import IMUDevice
import signal
from werkzeug.serving import WSGIRequestHandler

try:
    from libcamera import Transform
    HAS_TRANSFORM = True
except ImportError:
    HAS_TRANSFORM = False

try:
    import tensorflow as tf
    # TensorFlow 2.16+ includes Keras 3.x by default (tf.keras)
    # The model was saved with Keras 3.8.0, so we need TF 2.16+
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("Warning: TensorFlow not available. Model inference will be disabled.")

app = Flask(__name__)

# Configure request timeout settings to prevent broken pipe
# Increase timeout for long-running operations
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB
WSGIRequestHandler.timeout = 300  # 5 minute timeout for requests

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Pose estimator is created ONLY when needed for post-processing
# This ensures MediaPipe doesn't run during recording
pose_estimator = None

camera = None
is_recording = False
is_processing = False  # Track if we're processing video/running inference
processing_status = ""  # Current processing step for website
frame_lock = Lock()
camera_lock = Lock()
video_writer_lock = Lock()  # Protect video_writer access across threads
current_frame = None
output_file = None
video_file = None
imu_file = None  # IMU data file
video_writer = None
processing_result = None  # Store results when background processing completes

# IMU device and data
imu_device = None
imu_data = {'accel': {'x': 0.0, 'y': 0.0, 'z': 0.0}, 'gyro': {'x': 0.0, 'y': 0.0, 'z': 0.0}}
imu_history = {
    'accel': {'x': deque(maxlen=200), 'y': deque(maxlen=200), 'z': deque(maxlen=200)},
    'gyro': {'x': deque(maxlen=200), 'y': deque(maxlen=200), 'z': deque(maxlen=200)},
    'timestamps': deque(maxlen=200)
}
imu_recording_buffer = []  # Buffer to store IMU data during recording
loop = None
loop_thread = None

def get_pose_estimator():
    """Get or create pose estimator for post-processing (model_complexity=1 for balance of speed/accuracy)"""
    global pose_estimator
    if pose_estimator is None:
        print("Creating MediaPipe pose estimator (model_complexity=1)...")
        pose_estimator = mp_pose.Pose(
            model_complexity=1,  # LITE model for faster processing
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
    return pose_estimator

def imu_callback(device):
    """Callback when IMU data is received - applies calibration to gyroscope data"""
    global imu_data, imu_history, imu_recording_buffer, is_recording
    timestamp = datetime.now().timestamp()
    
    # Read raw gyroscope values
    raw_gyro_x = device.get('AsX') or 0.0
    raw_gyro_y = device.get('AsY') or 0.0
    raw_gyro_z = device.get('AsZ') or 0.0
    
    # Apply calibration (subtract offsets to remove sensor bias)
    calibrated_gyro_x = raw_gyro_x - IMU_GYRO_CALIBRATION['x']
    calibrated_gyro_y = raw_gyro_y - IMU_GYRO_CALIBRATION['y']
    calibrated_gyro_z = raw_gyro_z - IMU_GYRO_CALIBRATION['z']
    
    imu_data = {
        'accel': {
            'x': device.get('AccX') or 0.0,
            'y': device.get('AccY') or 0.0,
            'z': device.get('AccZ') or 0.0
        },
        'gyro': {
            'x': calibrated_gyro_x,
            'y': calibrated_gyro_y,
            'z': calibrated_gyro_z
        }
    }
    
    imu_history['accel']['x'].append(imu_data['accel']['x'])
    imu_history['accel']['y'].append(imu_data['accel']['y'])
    imu_history['accel']['z'].append(imu_data['accel']['z'])
    imu_history['gyro']['x'].append(imu_data['gyro']['x'])
    imu_history['gyro']['y'].append(imu_data['gyro']['y'])
    imu_history['gyro']['z'].append(imu_data['gyro']['z'])
    imu_history['timestamps'].append(timestamp)
    
    # If recording, add to buffer
    if is_recording:
        imu_recording_buffer.append({
            'timestamp': timestamp,
            'accel': imu_data['accel'].copy(),
            'gyro': imu_data['gyro'].copy()
        })

def run_async_loop():
    """Run asyncio event loop in separate thread"""
    global loop
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_forever()

def start_loop():
    """Start async loop in background thread"""
    global loop_thread
    if loop_thread is None or not loop_thread.is_alive():
        loop_thread = threading.Thread(target=run_async_loop, daemon=True)
        loop_thread.start()

def is_imu_connected():
    """Check if IMU device is connected"""
    if imu_device is None:
        return False
    # Convert to bool to avoid _DeprecatedIsConnectedReturn serialization issues
    return bool(imu_device.is_open and imu_device.is_connected)

MODEL_PATH = 'fog_hybrid_model.h5'
WINDOW_PTS = 300
LOWER_BODY_INDICES = [13, 14, 15, 16]
NUM_KEYPOINTS = len(LOWER_BODY_INDICES)
NUM_IMU_FEATURES = 3  # 3 gyroscope features (AsX, AsY, AsZ)
SMOOTHING_WINDOW = 3
PREDICTION_THRESHOLD = 0.25  # Threshold for binary classification

# IMU Gyroscope Calibration Offsets (calculated from imu_calibration.json)
# These offsets are subtracted from raw gyroscope readings to remove sensor bias
IMU_GYRO_CALIBRATION = {
    'x': -0.1492,  # deg/s
    'y': -0.1161,  # deg/s
    'z': -0.1959   # deg/s
}

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
VITPOSE_WIDTH = 1280
VITPOSE_HEIGHT = 720

def mp_to_vitpose(x_norm, y_norm, camera_w=CAMERA_WIDTH, camera_h=CAMERA_HEIGHT, 
                  target_w=VITPOSE_WIDTH, target_h=VITPOSE_HEIGHT):
    """Convert MediaPipe normalized coords to ViTPose pixel coords"""
    x_camera = x_norm * camera_w
    y_camera = y_norm * camera_h
    x_vitpose = x_camera * (target_w / camera_w)
    y_vitpose = y_camera * (target_h / camera_h)
    return x_vitpose, y_vitpose

model = None

OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def close_camera():
    """Safely close camera"""
    global camera
    if camera:
        try:
            camera.stop()
        except:
            pass
        try:
            camera.close()
        except:
            pass
        camera = None

def load_model():
    """Load Keras model (.h5) using TensorFlow's Keras 3.x (tf.keras)"""
    global model
    if not TF_AVAILABLE:
        print("TensorFlow not available - model inference disabled")
        return False
    
    print(f"TensorFlow version: {tf.__version__}")
    print(f"Keras version (tf.keras): {tf.keras.__version__}")
    
    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found: {MODEL_PATH}")
        return False
    
    try:
        # Use tf.keras (Keras 3.x bundled with TensorFlow 2.16+)
        # This should handle models saved with Keras 3.8.0 correctly
        print("Loading model...")
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print(f"Model loaded successfully from {MODEL_PATH}")
        
        print(f"Model input shape: {model.input_shape}")
        print(f"Model output shape: {model.output_shape}")
        
        # Run warmup inference with zeros to initialize LSTM state variables
        # This is required for stateful models - the first inference initializes internal state
        # Hybrid model has TWO inputs: [imu_input, pose_input]
        try:
            warmup_imu = np.zeros((1, WINDOW_PTS, NUM_IMU_FEATURES), dtype=np.float32)
            warmup_pose = np.zeros((1, WINDOW_PTS, NUM_KEYPOINTS * 2), dtype=np.float32)
            _ = model.predict([warmup_imu, warmup_pose], verbose=0)
            print("Model warmup complete (LSTM state initialized)")
        except Exception as e:
            print(f"Warning: Model warmup failed: {e}")
        
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        import traceback
        traceback.print_exc()
        return False

def reset_model():
    """Reset LSTM state by running warmup inference with zeros"""
    global model
    
    if model is None:
        return load_model()
    
    # Run warmup inference with zeros to reset LSTM state
    # This is faster than reloading and properly initializes state variables
    # Hybrid model has TWO inputs: [imu_input, pose_input]
    try:
        warmup_imu = np.zeros((1, WINDOW_PTS, NUM_IMU_FEATURES), dtype=np.float32)
        warmup_pose = np.zeros((1, WINDOW_PTS, NUM_KEYPOINTS * 2), dtype=np.float32)
        _ = model.predict([warmup_imu, warmup_pose], verbose=0)
        print("Model state reset via warmup inference")
        return True
    except Exception as e:
        print(f"Warmup failed, reloading model: {e}")
        return load_model()

def smooth_keypoints(keypoints, window_size=3):
    """Apply moving average smoothing to keypoints
    
    Input shape: (batch, frames, features) where features = NUM_KEYPOINTS * 2 = 8
    Smoothing is applied along the frames dimension (axis 1).
    """
    # Pad along the frames dimension for edge handling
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
    
    Returns: (pose_features, imu_features, timestamps) as separate arrays
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    pose_data_list = data.get('pose_data', [])
    imu_data_list = data.get('imu_data', [])
    
    if not pose_data_list:
        return None, None, None
    
    keypoints_list = []
    timestamps = []
    
    # Extract pose keypoints and timestamps
    for frame_data in pose_data_list:
        landmarks = frame_data.get('landmarks', [])
        if len(landmarks) < 17:
            continue
        
        frame_kp = []
        for idx in LOWER_BODY_INDICES:
            if idx < len(landmarks):
                x, y = mp_to_vitpose(landmarks[idx]['x'], landmarks[idx]['y'])
                frame_kp.extend([x, y])
            else:
                frame_kp.extend([0.0, 0.0])
        
        keypoints_list.append(frame_kp)
        timestamps.append(frame_data.get('timestamp', 0))
    
    if len(keypoints_list) < WINDOW_PTS:
        return None, None, None
    
    keypoints = np.array(keypoints_list, dtype=np.float32)
    timestamps = np.array(timestamps)
    
    # Downsample IMU data to match pose frame rate (proper averaging)
    print(f"Downsampling IMU data: {len(imu_data_list)} samples → {len(timestamps)} frames")
    imu_features = downsample_imu_to_pose_rate(imu_data_list, timestamps)
    
    # Process pose features
    # Shape: (1, n_frames, 8) - 8 features = 4 keypoints × 2 coords
    keypoints_reshaped = keypoints.reshape(1, len(keypoints), NUM_KEYPOINTS * 2)
    keypoints_smoothed = smooth_keypoints(keypoints_reshaped, window_size=SMOOTHING_WINDOW)
    keypoints_processed = keypoints_smoothed.reshape(len(keypoints), NUM_KEYPOINTS * 2)
    
    keypoints_motion = calculate_motion_features(keypoints_processed.reshape(1, len(keypoints_processed), NUM_KEYPOINTS * 2))
    keypoints_motion = keypoints_motion.reshape(len(keypoints_processed), NUM_KEYPOINTS * 2)
    
    # Process IMU features
    # Smooth IMU data
    imu_reshaped = imu_features.reshape(1, len(imu_features), NUM_IMU_FEATURES)
    imu_smoothed = smooth_keypoints(imu_reshaped, window_size=SMOOTHING_WINDOW)
    imu_processed = imu_smoothed.reshape(len(imu_features), NUM_IMU_FEATURES)
    
    # Return separate arrays for the two model inputs
    return keypoints_motion, imu_processed, timestamps

def run_inference_on_session(json_path):
    """Run hybrid model inference on a recorded session JSON file (pose + IMU)
    
    Hybrid model expects TWO separate inputs: [imu_input, pose_input]
    """
    global model, processing_status
    
    if model is None:
        return None, "Model not loaded"
    
    # Reset model state before inference (important for stateful models like LSTMs)
    reset_model()
    
    # Process the JSON file (now returns separate pose and IMU features)
    pose_features, imu_features, timestamps = process_pose_json_for_inference(json_path)
    if pose_features is None or imu_features is None:
        return None, "Insufficient data or processing error"
    
    predictions = []
    n_frames = len(pose_features)
    if n_frames < WINDOW_PTS:
        return None, f"Insufficient frames: {n_frames} < {WINDOW_PTS} required"
    
    n_windows = (n_frames - WINDOW_PTS) // WINDOW_PTS + 1
    processing_status = f"Running FoG inference (0/{n_windows} windows)..."
    inference_start = time.time()
    last_status_update = time.time()
    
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
        
        try:
            # Use TensorFlow Keras model.predict() with TWO inputs: [imu_input, pose_input]
            prediction = model.predict([imu_window, pose_window], verbose=0)
            
            if len(prediction.shape) == 3:
                pred_values = prediction[0, :, 0]
            elif len(prediction.shape) == 2:
                if prediction.shape[1] == 1:
                    pred_values = np.full(WINDOW_PTS, prediction[0, 0])
                else:
                    pred_values = prediction[0, :]
            else:
                pred_values = np.full(WINDOW_PTS, float(prediction))
            
            window_timestamps = timestamps[start_idx:end_idx]
            for i, ts in enumerate(window_timestamps):
                prob = float(pred_values[i])
                predictions.append({
                    'timestamp': float(ts),
                    'probability': prob,
                    'prediction': 1 if prob > PREDICTION_THRESHOLD else 0
                })
            
            # Update processing status FREQUENTLY (every 0.5 seconds) to keep connection alive
            current_time = time.time()
            if (current_time - last_status_update) > 0.5:
                elapsed = current_time - inference_start
                windows_per_sec = (w + 1) / elapsed if elapsed > 0 else 0
                eta = (n_windows - w - 1) / windows_per_sec if windows_per_sec > 0 else 0
                processing_status = f"Running FoG inference ({w+1}/{n_windows} windows, ETA: {eta:.0f}s)"
                last_status_update = current_time
            
        except Exception as e:
            print(f"Error during inference on window {w}: {e}")
            import traceback
            traceback.print_exc()
            # Try resetting the model and continue
            reset_model()
            continue
    
    predictions.sort(key=lambda x: x['timestamp'])
    
    return predictions, None

def init_camera():
    """Initialize Raspberry Pi Camera Module"""
    global camera
    close_camera()
    time.sleep(1.0)
    
    try:
        print("Initializing camera...")
        camera = Picamera2()
        
        # Print available sensor modes for debugging
        try:
            sensor_modes = camera.sensor_modes
            print(f"Available sensor modes: {len(sensor_modes)}")
            for i, mode in enumerate(sensor_modes):
                print(f"  Mode {i}: {mode}")
        except Exception as e:
            print(f"Could not get sensor modes: {e}")
        
        # Try configurations in order - prioritize formats that work well with IMX708
        configs = []
        
        # First try: default video configuration (let picamera2 choose best settings)
        configs.append(("default video config", lambda: camera.create_video_configuration()))
        
        # Second: try preview configuration (often more compatible)
        configs.append(("default preview config", lambda: camera.create_preview_configuration()))
        
        # Third: try with explicit sizes that IMX708 supports well
        if HAS_TRANSFORM:
            configs.extend([
                ("1280x720 RGB888 with transform", lambda: camera.create_video_configuration(
                    main={"size": (1280, 720), "format": "RGB888"},
                    transform=Transform(0)
                )),
                ("640x480 RGB888 with transform", lambda: camera.create_video_configuration(
                    main={"size": (640, 480), "format": "RGB888"},
                    transform=Transform(0)
                )),
                ("640x480 XRGB8888 with transform", lambda: camera.create_video_configuration(
                    main={"size": (640, 480), "format": "XRGB8888"},
                    transform=Transform(0)
                )),
                ("640x480 with transform", lambda: camera.create_video_configuration(
                    main={"size": (640, 480)},
                    transform=Transform(0)
                )),
            ])
        
        configs.extend([
            ("1280x720 RGB888", lambda: camera.create_video_configuration(
                main={"size": (1280, 720), "format": "RGB888"}
            )),
            ("640x480 RGB888", lambda: camera.create_video_configuration(
                main={"size": (640, 480), "format": "RGB888"}
            )),
            ("640x480 XRGB8888", lambda: camera.create_video_configuration(
                main={"size": (640, 480), "format": "XRGB8888"}
            )),
            ("640x480 default format", lambda: camera.create_video_configuration(
                main={"size": (640, 480)}
            )),
        ])
        
        for i, (config_name, config_func) in enumerate(configs):
            try:
                print(f"Trying config {i+1}: {config_name}...")
                video_config = config_func()
                print(f"  Created config: {video_config}")
                
                camera.configure(video_config)
                print(f"  Configured successfully")
                
                camera.start()
                print(f"  Started successfully")
                
                # Set frame rate: 30 fps = 33333 microseconds per frame
                try:
                    camera.set_controls({"FrameDurationLimits": (33333, 33333)})
                except Exception as e:
                    print(f"  Warning: Could not set frame rate: {e}")
                
                print(f"✓ Camera initialized successfully with config: {config_name}")
                return True
            except Exception as e:
                print(f"  Failed: {e}")
                # Stop camera if it was started
                try:
                    camera.stop()
                except:
                    pass
                continue
        
        print("All camera configurations failed")
        close_camera()
        camera = None
        return False
        
    except Exception as e:
        print(f"Camera initialization error: {e}")
        import traceback
        traceback.print_exc()
        close_camera()
        camera = None
        return False

def get_frame():
    """Capture a frame from the camera"""
    global camera
    try:
        with camera_lock:
            if camera is None:
                return None
            frame = camera.capture_array()
            if frame.shape[2] == 4:
                frame = frame[:, :, :3]
            elif len(frame.shape) != 3 or frame.shape[2] != 3:
                if len(frame.shape) == 2:
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            return frame
    except Exception as e:
        print(f"Error capturing frame: {e}")
        return None

def process_video_for_pose(video_path):
    """Process video file to extract pose landmarks (MediaPipe runs HERE, after recording)"""
    global processing_status
    
    print(f"Processing video for pose extraction: {video_path}")
    processing_status = "Extracting pose landmarks from video..."
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, f"Could not open video file: {video_path}"
    
    # Get pose estimator (created on first use, model_complexity=1)
    pose = get_pose_estimator()
    
    pose_data_list = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_time = time.time()
    last_status_update = time.time()
    last_print_time = time.time()
    
    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Convert BGR to RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process with MediaPipe (THIS is when MediaPipe runs - AFTER recording!)
            results = pose.process(frame_rgb)
            
            # Calculate timestamp (use video time or real time)
            timestamp = start_time + (frame_idx / fps) if fps > 0 else time.time()
            
            if results.pose_landmarks:
                landmark_data = {
                    'timestamp': timestamp,
                    'landmarks': []
                }
                for landmark in results.pose_landmarks.landmark:
                    landmark_data['landmarks'].append({
                        'x': landmark.x,
                        'y': landmark.y,
                        'z': landmark.z,
                        'visibility': landmark.visibility
                    })
                pose_data_list.append(landmark_data)
            
            frame_idx += 1
            
            # Update status FREQUENTLY (every 0.5 seconds) to keep connection alive
            # This ensures the client's 1-second polling always gets fresh updates
            current_time = time.time()
            if (current_time - last_status_update) > 0.5:
                progress = (frame_idx / frame_count * 100) if frame_count > 0 else 0
                elapsed = current_time - start_time
                fps_actual = frame_idx / elapsed if elapsed > 0 else 0
                processing_status = f"Extracting poses: {frame_idx}/{frame_count} ({progress:.0f}%) - {fps_actual:.1f} fps"
                last_status_update = current_time
                
                # Print to console less frequently (every 5 seconds)
                if (current_time - last_print_time) > 5.0:
                    print(f"  Processed {frame_idx}/{frame_count} frames ({progress:.0f}%) @ {fps_actual:.1f} fps")
                    last_print_time = current_time
                
    except KeyboardInterrupt:
        print("\n  Processing interrupted by user")
        cap.release()
        return None, "Processing interrupted"
    except Exception as e:
        print(f"\n  Error during pose extraction: {e}")
        import traceback
        traceback.print_exc()
        cap.release()
        return None, f"Error during pose extraction: {str(e)}"
    finally:
        cap.release()
        
        # Release MediaPipe to free memory (important on Pi!)
        global pose_estimator
        if pose_estimator is not None:
            try:
                pose_estimator.close()
            except:
                pass
            pose_estimator = None
            print("  Released MediaPipe pose estimator to free memory")
    
    print(f"✓ Extracted pose data from {len(pose_data_list)} frames")
    return pose_data_list, None

def video_capture_worker():
    """Worker thread for continuous video preview and recording"""
    global current_frame, video_writer, is_recording, output_file, video_file, imu_file, imu_recording_buffer
    
    frame_interval = 1.0 / 30
    frames_recorded = 0
    MAX_FRAMES = 300  # 10 seconds at 30 FPS
    
    while True:
        loop_start = time.time()
        frame = get_frame()
        if frame is not None:
            # Convert RGB to BGR for display and video
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Write to video if recording (with lock to prevent race condition on release)
            with video_writer_lock:
                if is_recording and video_writer is not None:
                    try:
                        video_writer.write(frame_bgr)
                        frames_recorded += 1
                        
                        # Auto-stop at 300 frames (10 seconds)
                        if frames_recorded >= MAX_FRAMES:
                            print(f"\n✓ Reached {MAX_FRAMES} frames - auto-stopping recording")
                            is_recording = False
                            
                            # Copy IMU buffer before clearing
                            imu_buffer_copy = list(imu_recording_buffer)
                            
                            # Stop video writer
                            try:
                                video_writer.release()
                                video_writer = None
                                print(f"✓ Video saved: {video_file}")
                            except Exception as e:
                                print(f"Error stopping video recording: {e}")
                                video_writer = None
                            
                            # Save IMU data to separate file
                            if imu_file and imu_buffer_copy:
                                try:
                                    import json
                                    with open(imu_file, 'w') as f:
                                        json.dump({'imu_data': imu_buffer_copy}, f, indent=2)
                                    print(f"✓ IMU data saved: {imu_file} ({len(imu_buffer_copy)} samples)")
                                except Exception as e:
                                    print(f"Error saving IMU data: {e}")
                            
                            # Check video file exists
                            if video_file and os.path.exists(video_file):
                                # Start background processing thread with IMU data
                                vid_file = video_file
                                out_file = output_file
                                output_file = None
                                video_file = None
                                imu_file = None
                                frames_recorded = 0
                                
                                from threading import Thread
                                global is_processing, processing_status, processing_result
                                is_processing = True
                                processing_status = "Stopping video recording..."
                                processing_result = None
                                
                                Thread(target=process_video_background, args=(vid_file, out_file, imu_buffer_copy), daemon=True).start()
                                print("✓ Background processing started")
                            else:
                                print(f"✗ Video file not found: {video_file}")
                                frames_recorded = 0
                    except Exception as e:
                        print(f"Error writing video frame: {e}")
                else:
                    frames_recorded = 0  # Reset counter when not recording
            
            with frame_lock:
                current_frame = frame_bgr
        
        elapsed_time = time.time() - loop_start
        sleep_time = max(0, frame_interval - elapsed_time)
        if sleep_time > 0:
            time.sleep(sleep_time)

def generate_frames():
    """Generator function for video streaming with broken pipe handling"""
    global current_frame
    while True:
        try:
            with frame_lock:
                if current_frame is not None:
                    frame = current_frame.copy()
                else:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
            
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            
            # Throttle to ~15 FPS to reduce CPU load (browser doesn't need 30+ FPS for preview)
            time.sleep(0.066)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as e:
            # Client disconnected - exit gracefully
            print(f"Client disconnected from video feed: {e}")
            break
        except Exception as e:
            print(f"Error in video streaming: {e}")
            # Continue trying to stream
            time.sleep(0.1)

@app.errorhandler(BrokenPipeError)
def handle_broken_pipe(e):
    """Handle broken pipe errors gracefully"""
    print(f"Broken pipe error caught: {e}")
    return '', 499

@app.errorhandler(ConnectionResetError)
def handle_connection_reset(e):
    """Handle connection reset errors gracefully"""
    print(f"Connection reset error caught: {e}")
    return '', 499

@app.errorhandler(ConnectionAbortedError)
def handle_connection_aborted(e):
    """Handle connection aborted errors gracefully"""
    print(f"Connection aborted error caught: {e}")
    return '', 499

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route with error handling"""
    try:
        return Response(
            generate_frames(),
            mimetype='multipart/x-mixed-replace; boundary=frame',
            headers={
                'Cache-Control': 'no-cache, no-store, must-revalidate',
                'Pragma': 'no-cache',
                'Expires': '0',
                'Connection': 'close'  # Close connection after response to prevent hanging
            }
        )
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError) as e:
        print(f"Video feed connection closed: {e}")
        return '', 499  # Client Closed Request
    except Exception as e:
        print(f"Error in video_feed: {e}")
        return '', 500

@app.route('/start_session', methods=['POST'])
def start_session():
    """Start a new recording session (video + IMU)"""
    global is_recording, output_file, video_file, imu_file, video_writer, camera, imu_recording_buffer
    
    if is_recording:
        return jsonify({'status': 'error', 'message': 'Session already running'}), 400
    
    if camera is None:
        return jsonify({'status': 'error', 'message': 'Camera not initialized'}), 500
    
    # Get camera resolution for video writer
    try:
        camera_config = camera.camera_configuration()
        width = camera_config['main']['size'][0]
        height = camera_config['main']['size'][1]
    except:
        # Fallback to default
        width, height = 640, 480
    
    # Create output filenames with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    json_filename = f'pose_session_{timestamp}.json'
    video_filename = f'pose_session_{timestamp}.mp4'
    imu_filename = f'imu_session_{timestamp}.json'
    output_file = os.path.join(OUTPUT_DIR, json_filename)
    video_file = os.path.join(OUTPUT_DIR, video_filename)
    imu_file = os.path.join(OUTPUT_DIR, imu_filename)
    
    # Clear IMU recording buffer
    imu_recording_buffer.clear()
    
    try:
        # Create video writer
        print(f"Starting video recording: {video_file} ({width}x{height})")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(video_file, fourcc, 30.0, (width, height))
        
        if not video_writer.isOpened():
            raise Exception("Failed to open video writer")
        
        print("✓ Video recording started")
        if is_imu_connected():
            print("✓ IMU recording started")
        else:
            print("⚠ IMU not connected - recording video only")
    except Exception as e:
        print(f"Failed to start video recording: {e}")
        video_writer = None
        return jsonify({'status': 'error', 'message': f'Failed to start video recording: {str(e)}'}), 500
    
    is_recording = True
    
    return jsonify({
        'status': 'success',
        'message': 'Session started',
        'output_file': output_file,
        'video_file': video_file,
        'imu_file': imu_file,
        'imu_connected': is_imu_connected()
    })

def process_video_background(vid_file, out_file, imu_buf):
    """Background thread: extract poses from video, save IMU data, and run inference"""
    global is_processing, processing_status, processing_result
    
    try:
        # Process video to extract pose data
        processing_status = "Extracting poses from video..."
        print("Processing video for pose extraction...")
        pose_data_list, error = process_video_for_pose(vid_file)
        
        if error:
            processing_status = f"Error: {error}"
            processing_result = {'status': 'error', 'message': f'Failed to process video: {error}'}
            is_processing = False
            return
        
        if not pose_data_list or len(pose_data_list) == 0:
            processing_status = "Error: No pose data extracted"
            processing_result = {'status': 'error', 'message': 'No pose data extracted from video'}
            is_processing = False
            return
        
        # Build session data with pose and IMU
        frames_count = len(pose_data_list)
        imu_frames_count = len(imu_buf)
        session_data = {
            'session_info': {
                'start_time': pose_data_list[0]['timestamp'] if pose_data_list else None,
                'end_time': pose_data_list[-1]['timestamp'] if pose_data_list else None,
                'total_frames': frames_count,
                'imu_frames': imu_frames_count,
                'inference_complete': False,
                'video_file': vid_file
            },
            'pose_data': pose_data_list,
            'imu_data': imu_buf
        }
        
        print(f"✓ Captured {imu_frames_count} IMU samples")
        
        # Run inference if model is available
        fog_count = 0
        inference_success = False
        
        if model is not None:
            try:
                processing_status = "Running FoG model inference..."
                print("Running FoG inference...")
                
                # Save temp file for inference
                with open(out_file, 'w') as f:
                    json.dump(session_data, f, indent=2)
                
                predictions, error = run_inference_on_session(out_file)
                if error:
                    print(f"Inference error: {error}")
                elif predictions:
                    # Calculate probability statistics
                    probabilities = [p['probability'] for p in predictions]
                    min_prob = float(np.min(probabilities))
                    max_prob = float(np.max(probabilities))
                    mean_prob = float(np.mean(probabilities))
                    count_above_025 = sum(1 for p in probabilities if p > PREDICTION_THRESHOLD)
                    count_above_05 = sum(1 for p in probabilities if p > 0.5)
                    pct_above_025 = round(count_above_025 / len(probabilities) * 100, 2) if probabilities else 0
                    pct_above_05 = round(count_above_05 / len(probabilities) * 100, 2) if probabilities else 0
                    
                    # Create a lookup dict from timestamp to prediction
                    pred_lookup = {p['timestamp']: {'prediction': p['prediction'], 'probability': p['probability']} for p in predictions}
                    
                    # Add FoG field and probability to each frame in pose_data
                    for frame in session_data['pose_data']:
                        frame_ts = frame['timestamp']
                        if frame_ts in pred_lookup:
                            frame['FoG'] = pred_lookup[frame_ts]['prediction']
                            frame['FoG_probability'] = pred_lookup[frame_ts]['probability']
                        else:
                            # Find closest timestamp match (within 0.1 second tolerance)
                            closest_pred = None
                            min_diff = float('inf')
                            for pred in predictions:
                                diff = abs(pred['timestamp'] - frame_ts)
                                if diff < min_diff and diff < 0.1:
                                    min_diff = diff
                                    closest_pred = pred
                            frame['FoG'] = closest_pred['prediction'] if closest_pred else None
                            frame['FoG_probability'] = closest_pred['probability'] if closest_pred else None
                        
                        if frame.get('FoG') == 1:
                            fog_count += 1
                    
                    # Update session info with inference results and probability statistics
                    session_data['session_info']['inference_complete'] = True
                    session_data['session_info']['inference_timestamp'] = time.time()
                    session_data['session_info']['fog_frames'] = fog_count
                    session_data['session_info']['fog_percentage'] = round(fog_count / frames_count * 100, 2) if frames_count > 0 else 0
                    session_data['session_info']['probability_stats'] = {
                        'min': min_prob,
                        'max': max_prob,
                        'mean': mean_prob,
                        'count_above_0.25': count_above_025,
                        'count_above_0.5': count_above_05,
                        'percentage_above_0.25': pct_above_025,
                        'percentage_above_0.5': pct_above_05
                    }
                    inference_success = True
                    print(f"✓ Inference complete! FoG detected in {fog_count}/{frames_count} frames ({session_data['session_info']['fog_percentage']}%)")
                    print(f"  Probability Stats:")
                    print(f"    Min: {min_prob:.4f}, Max: {max_prob:.4f}, Mean: {mean_prob:.4f}")
                    print(f"    Above 0.25: {count_above_025}/{len(probabilities)} ({pct_above_025}%)")
                    print(f"    Above 0.5: {count_above_05}/{len(probabilities)} ({pct_above_05}%)")
            except Exception as e:
                print(f"Inference failed: {e}")
                import traceback
                traceback.print_exc()
        
        # Save final JSON with pose data and predictions
        processing_status = "Saving results..."
        with open(out_file, 'w') as f:
            json.dump(session_data, f, indent=2)
        print(f"✓ Results saved to {out_file}")
        
        # Done!
        processing_status = "Complete!"
        processing_result = {
            'status': 'success',
            'message': 'Processing complete' + (' with FoG inference' if inference_success else ''),
            'output_file': out_file,
            'video_file': vid_file,
            'frames_recorded': frames_count,
            'fog_frames': fog_count if inference_success else None,
            'fog_percentage': session_data['session_info'].get('fog_percentage') if inference_success else None,
            'probability_stats': session_data['session_info'].get('probability_stats') if inference_success else None
        }
        is_processing = False
        
    except Exception as e:
        print(f"Error in background processing: {e}")
        import traceback
        traceback.print_exc()
        processing_status = f"Error: {str(e)}"
        processing_result = {'status': 'error', 'message': f'Processing error: {str(e)}'}
        is_processing = False

@app.route('/stop_session', methods=['POST'])
def stop_session():
    """Stop recording and start background processing (returns immediately)"""
    global is_recording, is_processing, processing_status, processing_result, output_file, video_file, imu_file, imu_recording_buffer
    
    if not is_recording:
        return jsonify({'status': 'error', 'message': 'No session running'}), 400
    
    # Stop recording
    is_recording = False
    is_processing = True
    processing_status = "Stopping video recording..."
    processing_result = None  # Clear previous results
    
    # Copy IMU buffer before clearing
    imu_buffer_copy = list(imu_recording_buffer)
    
    # Stop video writer (with lock to prevent race condition)
    global video_writer
    time.sleep(0.1)  # Let worker thread finish current frame
    with video_writer_lock:
        if video_writer is not None:
            try:
                print("Stopping video recording...")
                video_writer.release()
                video_writer = None
                print(f"✓ Video saved: {video_file}")
            except Exception as e:
                print(f"Error stopping video recording: {e}")
                video_writer = None
    
    # Save IMU data to separate file
    if imu_file and imu_buffer_copy:
        try:
            with open(imu_file, 'w') as f:
                json.dump({'imu_data': imu_buffer_copy}, f, indent=2)
            print(f"✓ IMU data saved: {imu_file} ({len(imu_buffer_copy)} samples)")
        except Exception as e:
            print(f"Error saving IMU data: {e}")
    
    # Check video file exists
    if not video_file or not os.path.exists(video_file):
        is_processing = False
        processing_status = ""
        output_file = None
        video_file = None
        imu_file = None
        return jsonify({'status': 'error', 'message': 'Video file not found'}), 500
    
    # Start background processing thread with IMU data
    vid_file = video_file
    out_file = output_file
    output_file = None
    video_file = None
    imu_file = None
    
    Thread(target=process_video_background, args=(vid_file, out_file, imu_buffer_copy), daemon=True).start()
    
    return jsonify({
        'status': 'success',
        'message': 'Recording stopped, processing started in background',
        'video_file': vid_file,
        'output_file': out_file,
        'imu_samples': len(imu_buffer_copy)
    })

@app.route('/status', methods=['GET'])
def get_status():
    """Get current session status including processing state and results
    
    This endpoint is polled frequently by the client (every 1 second) to keep
    the connection alive during long operations and provide real-time updates.
    """
    global is_recording, is_processing, processing_status, processing_result, output_file, camera, current_frame, model
    try:
        response = {
            'is_recording': is_recording,
            'is_processing': is_processing,
            'processing_status': processing_status,
            'output_file': output_file,
            'camera_initialized': camera is not None,
            'camera_working': camera is not None and current_frame is not None,
            'model_loaded': model is not None,
            'imu_connected': is_imu_connected(),
            'timestamp': time.time()
        }
        # Include results when processing is complete
        if processing_result is not None:
            response['result'] = processing_result
        
        # Add keep-alive headers to prevent connection timeout
        resp = jsonify(response)
        resp.headers['Connection'] = 'keep-alive'
        resp.headers['Keep-Alive'] = 'timeout=300, max=1000'
        resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        return resp
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        # Client disconnected - return empty response
        return jsonify({'error': 'connection_closed'}), 499
    except Exception as e:
        print(f"Error in get_status: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/get_results', methods=['GET'])
def get_results():
    """Get the results of the last processing run"""
    global processing_result, is_processing
    if is_processing:
        return jsonify({'status': 'processing', 'message': 'Processing still in progress'}), 202
    if processing_result is None:
        return jsonify({'status': 'error', 'message': 'No results available'}), 404
    return jsonify(processing_result)

@app.route('/run_inference', methods=['POST', 'GET'])
def run_inference():
    """Run model inference on a specific session file"""
    json_path = None
    if request.method == 'POST':
        data = request.get_json() or {}
        json_path = data.get('json_path')
    else:
        json_path = request.args.get('json_path')
    
    if not json_path:
        return jsonify({'status': 'error', 'message': 'No json_path provided'}), 400
    
    if not os.path.exists(json_path):
        return jsonify({'status': 'error', 'message': f'File not found: {json_path}'}), 404
    
    print(f"Running FoG inference on {json_path}...")
    predictions, error = run_inference_on_session(json_path)
    
    if error:
        return jsonify({'status': 'error', 'message': error}), 500
    
    # Calculate probability statistics
    probabilities = [p['probability'] for p in predictions]
    min_prob = float(np.min(probabilities))
    max_prob = float(np.max(probabilities))
    mean_prob = float(np.mean(probabilities))
    count_above_025 = sum(1 for p in probabilities if p > PREDICTION_THRESHOLD)
    count_above_05 = sum(1 for p in probabilities if p > 0.5)
    pct_above_025 = round(count_above_025 / len(probabilities) * 100, 2) if probabilities else 0
    pct_above_05 = round(count_above_05 / len(probabilities) * 100, 2) if probabilities else 0
    
    # Load the existing file and add FoG predictions
    with open(json_path, 'r') as f:
        session_data = json.load(f)
    
    pose_data = session_data.get('pose_data', [])
    pred_lookup = {p['timestamp']: {'prediction': p['prediction'], 'probability': p['probability']} for p in predictions}
    fog_count = 0
    
    for frame in pose_data:
        frame_ts = frame['timestamp']
        if frame_ts in pred_lookup:
            frame['FoG'] = pred_lookup[frame_ts]['prediction']
            frame['FoG_probability'] = pred_lookup[frame_ts]['probability']
        else:
            closest_pred = None
            min_diff = float('inf')
            for pred in predictions:
                diff = abs(pred['timestamp'] - frame_ts)
                if diff < min_diff and diff < 0.1:
                    min_diff = diff
                    closest_pred = pred
            frame['FoG'] = closest_pred['prediction'] if closest_pred else None
            frame['FoG_probability'] = closest_pred['probability'] if closest_pred else None
        
        if frame.get('FoG') == 1:
            fog_count += 1
    
    # Update session info with inference results and probability statistics
    session_data['session_info']['inference_complete'] = True
    session_data['session_info']['inference_timestamp'] = time.time()
    session_data['session_info']['fog_frames'] = fog_count
    session_data['session_info']['fog_percentage'] = round(fog_count / len(pose_data) * 100, 2) if pose_data else 0
    session_data['session_info']['probability_stats'] = {
        'min': min_prob,
        'max': max_prob,
        'mean': mean_prob,
        'count_above_0.25': count_above_025,
        'count_above_0.5': count_above_05,
        'percentage_above_0.25': pct_above_025,
        'percentage_above_0.5': pct_above_05
    }
    session_data['pose_data'] = pose_data
    
    # Save updated file
    with open(json_path, 'w') as f:
        json.dump(session_data, f, indent=2)
    
    print(f"✓ Inference complete! FoG detected in {fog_count}/{len(pose_data)} frames ({session_data['session_info']['fog_percentage']}%)")
    print(f"  Probability Stats:")
    print(f"    Min: {min_prob:.4f}, Max: {max_prob:.4f}, Mean: {mean_prob:.4f}")
    print(f"    Above 0.25: {count_above_025}/{len(probabilities)} ({pct_above_025}%)")
    print(f"    Above 0.5: {count_above_05}/{len(probabilities)} ({pct_above_05}%)")
    
    return jsonify({
        'status': 'success',
        'message': 'Inference complete, file updated with FoG predictions',
        'file': json_path,
        'probability_stats': session_data['session_info']['probability_stats']
    })

@app.route('/api/imu-data')
def get_imu_data():
    """Get latest IMU data with error handling and keep-alive"""
    global imu_data, imu_history
    
    try:
        if is_imu_connected():
            resp = jsonify({
                'latest': imu_data,
                'history': {
                    'accel': {
                        'x': list(imu_history['accel']['x']),
                        'y': list(imu_history['accel']['y']),
                        'z': list(imu_history['accel']['z'])
                    },
                    'gyro': {
                        'x': list(imu_history['gyro']['x']),
                        'y': list(imu_history['gyro']['y']),
                        'z': list(imu_history['gyro']['z'])
                    },
                    'timestamps': list(imu_history['timestamps'])
                },
                'timestamp': time.time()
            })
        else:
            resp = jsonify({
                'latest': {'accel': {'x': 0, 'y': 0, 'z': 0}, 'gyro': {'x': 0, 'y': 0, 'z': 0}},
                'history': {'accel': {'x': [], 'y': [], 'z': []}, 'gyro': {'x': [], 'y': [], 'z': []}, 'timestamps': []},
                'timestamp': time.time()
            })
        
        # Add keep-alive headers
        resp.headers['Connection'] = 'keep-alive'
        resp.headers['Keep-Alive'] = 'timeout=300, max=1000'
        resp.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate'
        return resp
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        # Client disconnected - return empty response
        return jsonify({'error': 'connection_closed'}), 499
    except Exception as e:
        print(f"Error in get_imu_data: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/imu/scan', methods=['GET'])
def scan_imu():
    """Scan for Bluetooth IMU devices"""
    async def _scan():
        try:
            devices = await bleak.BleakScanner.discover(timeout=10.0)
            found = []
            for d in devices:
                if d.name:
                    name_upper = d.name.upper()
                    if any(keyword in name_upper for keyword in ["WT", "WIT", "BWT", "WITMOTION"]):
                        found.append({'name': d.name, 'address': d.address})
            return found
        except Exception as e:
            print(f"Scan error: {e}")
            return []
    
    start_loop()
    try:
        devices = asyncio.run_coroutine_threadsafe(_scan(), loop).result(timeout=15)
        return jsonify({'status': 'success', 'devices': devices})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/imu/connect', methods=['POST'])
def connect_imu():
    """Connect to IMU device"""
    global imu_device, loop
    
    data = request.json
    mac_address = data.get('address')
    
    if not mac_address:
        return jsonify({'status': 'error', 'message': 'MAC address required'}), 400
    
    async def _connect():
        global imu_device
        try:
            print(f"\n{'='*60}")
            print(f"Scanning for device: {mac_address}")
            print(f"{'='*60}")
            
            ble_device = await bleak.BleakScanner.find_device_by_address(mac_address, timeout=20)
            
            if not ble_device:
                print(f"✗ Device not found: {mac_address}")
                return {'status': 'error', 'message': f'Device not found at address {mac_address}. Make sure IMU is powered on and nearby.'}
            
            print(f"✓ Device found: {ble_device.name or 'Unknown'} at {mac_address}")
            
            # Disconnect any existing connection first
            if imu_device:
                print("  → Disconnecting previous connection...")
                try:
                    await imu_device.disconnect()
                except:
                    pass
                imu_device = None
                await asyncio.sleep(1)  # Give time for cleanup
            
            # Create new device handler
            imu_device = IMUDevice("IMU1", ble_device, imu_callback)
            
            # Connect with retry logic (in imu_handler.py)
            await imu_device.connect(max_retries=3)
            
            # Wait for connection to stabilize and data to start flowing
            print("  → Waiting for data stream to stabilize...")
            for attempt in range(10):
                await asyncio.sleep(0.5)
                if is_imu_connected():
                    break
            
            if not is_imu_connected():
                print("  ✗ Connection established but data not flowing")
                return {'status': 'error', 'message': 'Connection timeout - device connected but not sending data'}
            
            print("  ✓ Data stream active")
            
            # Configure IMU output rate to 100Hz (closest to 128Hz training data)
            # WiT Motion supports: 50, 100, 200 Hz (not 128Hz exactly)
            # 100Hz is 22% different from 128Hz training data (acceptable)
            print("\n" + "="*60)
            print("🔧 Configuring IMU output rate...")
            print("="*60)
            rate_success = await imu_device.set_output_rate(100)
            print("="*60 + "\n")
            
            if rate_success:
                return {
                    'status': 'success', 
                    'message': 'Connected! Configured to 100Hz. PLEASE DISCONNECT AND RECONNECT to apply changes.'
                }
            else:
                return {
                    'status': 'warning', 
                    'message': 'Connected but rate config may have failed. Try disconnecting and reconnecting.'
                }
                
        except ConnectionError as e:
            print(f"\n✗ Connection failed: {e}")
            # Clean up
            if imu_device:
                try:
                    await imu_device.disconnect()
                except:
                    pass
                imu_device = None
            return {'status': 'error', 'message': f'Connection failed: {str(e)}'}
            
        except Exception as e:
            print(f"\n✗ Unexpected error: {type(e).__name__}: {e}")
            import traceback
            traceback.print_exc()
            # Clean up
            if imu_device:
                try:
                    await imu_device.disconnect()
                except:
                    pass
                imu_device = None
            return {'status': 'error', 'message': f'Unexpected error: {str(e)}'}
    
    start_loop()
    try:
        result = asyncio.run_coroutine_threadsafe(_connect(), loop).result(timeout=25)
        return jsonify(result)
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

@app.route('/api/imu/disconnect', methods=['POST'])
def disconnect_imu():
    """Disconnect from IMU device"""
    global imu_device, imu_history, loop
    
    if imu_device:
        async def _disconnect():
            await imu_device.disconnect()
        
        start_loop()
        try:
            asyncio.run_coroutine_threadsafe(_disconnect(), loop).result(timeout=5)
        except:
            pass
        imu_device = None
        for key in imu_history:
            if isinstance(imu_history[key], dict):
                for subkey in imu_history[key]:
                    if isinstance(imu_history[key][subkey], deque):
                        imu_history[key][subkey].clear()
            elif isinstance(imu_history[key], deque):
                imu_history[key].clear()
        return jsonify({'status': 'success', 'message': 'Disconnected'})
    else:
        return jsonify({'status': 'error', 'message': 'Not connected'}), 400

@app.route('/api/imu/status', methods=['GET'])
def imu_status():
    """Get IMU connection status"""
    connected = is_imu_connected()
    return jsonify({
        'connected': connected,
        'device': imu_device.device_name if connected and imu_device else None
    })

@app.route('/list_sessions', methods=['GET'])
def list_sessions():
    """List all recorded sessions"""
    sessions = []
    if os.path.exists(OUTPUT_DIR):
        for filename in sorted(os.listdir(OUTPUT_DIR)):
            if filename.endswith('.json'):
                filepath = os.path.join(OUTPUT_DIR, filename)
                try:
                    with open(filepath, 'r') as f:
                        data = json.load(f)
                        session_info = data.get('session_info', {})
                        sessions.append({
                            'filename': filename,
                            'filepath': filepath,
                            'start_time': session_info.get('start_time'),
                            'end_time': session_info.get('end_time'),
                            'total_frames': session_info.get('total_frames', 0)
                        })
                except:
                    pass
    
    return jsonify({
        'status': 'success',
        'sessions': sessions
    })

def signal_handler(sig, frame):
    """Handle graceful shutdown on SIGINT/SIGTERM"""
    print("\n\nShutdown signal received, cleaning up...")
    close_camera()
    
    # Cleanup IMU connection
    global imu_device, loop
    if imu_device:
        async def _cleanup():
            await imu_device.disconnect()
        if loop:
            try:
                asyncio.run_coroutine_threadsafe(_cleanup(), loop).result(timeout=5)
            except:
                pass
    
    print("Cleanup complete, exiting...")
    os._exit(0)

if __name__ == '__main__':
    # Register signal handlers for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    print("═══ IMU Gyroscope Calibration ═══")
    print(f"Calibration offsets (from imu_calibration.json):")
    print(f"  x: {IMU_GYRO_CALIBRATION['x']:+.4f} deg/s")
    print(f"  y: {IMU_GYRO_CALIBRATION['y']:+.4f} deg/s")
    print(f"  z: {IMU_GYRO_CALIBRATION['z']:+.4f} deg/s")
    print("✓ Calibration will be applied to all incoming IMU data\n")
    
    print("Loading hybrid model...")
    if load_model():
        print("✓ Hybrid model loaded successfully")
    else:
        print("⚠ Model not loaded - inference will be disabled")
    
    print("Initializing camera...")
    if init_camera():
        print("✓ Camera initialized successfully")
        
        print("Starting async loop for IMU...")
        start_loop()
        print("✓ Async loop started")
        
        print("Starting web server on http://0.0.0.0:5000")
        print("Note: Using extended timeouts to handle long MediaPipe operations")
        Thread(target=video_capture_worker, daemon=True).start()
        try:
            # Run with threaded mode and configure for stability
            app.run(
                host='0.0.0.0',
                port=5000,
                threaded=True,
                debug=False,
                use_reloader=False  # Disable reloader to prevent double initialization
            )
        except KeyboardInterrupt:
            print("\nKeyboard interrupt received")
        finally:
            close_camera()
            # Cleanup IMU connection
            if imu_device:
                async def _cleanup():
                    await imu_device.disconnect()
                if loop:
                    try:
                        asyncio.run_coroutine_threadsafe(_cleanup(), loop).result(timeout=5)
                    except:
                        pass
    else:
        print("=" * 60)
        print("ERROR: Failed to initialize camera!")
        print("=" * 60)
        print("Troubleshooting:")
        print("  1. Make sure the camera is connected")
        print("  2. Enable camera in raspi-config: sudo raspi-config")
        print("  3. Activate virtual environment: source venv/bin/activate")
        print("  4. Install dependencies: ./setup.sh")
        print("=" * 60)

