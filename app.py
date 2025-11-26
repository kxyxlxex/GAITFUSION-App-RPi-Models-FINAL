from flask import Flask, render_template, Response, jsonify, request
import cv2
import mediapipe as mp
import numpy as np
import json
import os
from datetime import datetime
from threading import Thread, Lock
import time
from picamera2 import Picamera2

# Try to import Transform - may not be available in all versions
try:
    from libcamera import Transform
    HAS_TRANSFORM = True
except ImportError:
    HAS_TRANSFORM = False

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
        print("Warning: TensorFlow Lite not available. Model inference will be disabled.")

app = Flask(__name__)

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    model_complexity=2,  # 0=Lite (faster), 1=Heavy (default), 2=Full (most accurate)
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Global variables for video capture
camera = None
is_recording = False
frame_lock = Lock()
camera_lock = Lock()
current_frame = None
pose_data = []
output_file = None

# Model configuration (matching videomodel.cpp)
MODEL_PATH = 'fog_video_model.tflite'
WINDOW_PTS = 300  # 10 seconds at 30Hz
LOWER_BODY_INDICES = [13, 14, 15, 16]  # left_knee, right_knee, left_ankle, right_ankle
NUM_KEYPOINTS = len(LOWER_BODY_INDICES)
SMOOTHING_WINDOW = 3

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

# Model inference
model_interpreter = None
model_input_details = None
model_output_details = None

# Output directory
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
    """Load TensorFlow Lite model"""
    global model_interpreter, model_input_details, model_output_details
    if not TFLITE_AVAILABLE:
        print("TensorFlow Lite not available - model inference disabled")
        return False
    
    if not os.path.exists(MODEL_PATH):
        print(f"Model file not found: {MODEL_PATH}")
        return False
    
    try:
        if hasattr(tflite, 'Interpreter'):
            # tflite_runtime
            model_interpreter = tflite.Interpreter(model_path=MODEL_PATH)
        else:
            # tensorflow.lite
            model_interpreter = tflite.Interpreter(MODEL_PATH)
        
        model_interpreter.allocate_tensors()
        model_input_details = model_interpreter.get_input_details()
        model_output_details = model_interpreter.get_output_details()
        
        # Verify input shape
        expected_shape = model_input_details[0]['shape']
        print(f"Model loaded successfully. Expected input shape: {expected_shape}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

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

def run_inference_on_session(json_path):
    """Run model inference on a recorded session JSON file"""
    global model_interpreter
    
    if model_interpreter is None:
        return None, "Model not loaded"
    
    # Process the JSON file
    keypoints, timestamps = process_pose_json_for_inference(json_path)
    if keypoints is None:
        return None, "Insufficient data or processing error"
    
    # Create sliding windows of WINDOW_PTS frames (no overlap, matching training code)
    predictions = []
    
    n_frames = len(keypoints)
    if n_frames < WINDOW_PTS:
        return None, f"Insufficient frames: {n_frames} < {WINDOW_PTS} required"
    
    # Calculate number of windows (no overlap, matching videomodel.cpp)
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
            model_interpreter.set_tensor(model_input_details[0]['index'], window_input)
            model_interpreter.invoke()
            prediction = model_interpreter.get_tensor(model_output_details[0]['index'])
            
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
                pred_binary = 1 if prob > 0.75 else 0
                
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

def init_camera():
    """Initialize Raspberry Pi Camera Module"""
    global camera
    close_camera()
    time.sleep(1.0)
    
    try:
        print("Initializing camera...")
        camera = Picamera2()
        
        # Try configurations in order
        # Explicitly pass transform to avoid internal attribute errors
        configs = []
        
        # Configure for 30 fps: FrameDurationLimits in microseconds (1,000,000 / 30 = 33333)
        fps_30_duration = (33333, 33333)  # min and max microseconds per frame
        
        if HAS_TRANSFORM:
            # Try with explicit Transform(0) - no rotation
            configs.extend([
                lambda: camera.create_video_configuration(
                    main={"size": (640, 480), "format": "RGB888"},
                    controls={"FrameDurationLimits": fps_30_duration},
                    transform=Transform(0)
                ),
                lambda: camera.create_video_configuration(
                    main={"size": (640, 480), "format": "XRGB8888"},
                    controls={"FrameDurationLimits": fps_30_duration},
                    transform=Transform(0)
                ),
                lambda: camera.create_video_configuration(
                    main={"size": (640, 480)},
                    controls={"FrameDurationLimits": fps_30_duration},
                    transform=Transform(0)
                ),
                lambda: camera.create_video_configuration(transform=Transform(0)),
            ])
        
        # Also try without transform parameter
        configs.extend([
            lambda: camera.create_video_configuration(
                main={"size": (640, 480), "format": "RGB888"},
                controls={"FrameDurationLimits": fps_30_duration}
            ),
            lambda: camera.create_video_configuration(
                main={"size": (640, 480), "format": "XRGB8888"},
                controls={"FrameDurationLimits": fps_30_duration}
            ),
            lambda: camera.create_video_configuration(
                main={"size": (640, 480)},
                controls={"FrameDurationLimits": fps_30_duration}
            ),
            lambda: camera.create_video_configuration(),
        ])
        
        for i, config_func in enumerate(configs):
            try:
                video_config = config_func()
                # Ensure transform attribute exists before configure() - 
                # picamera2's configure() may access it internally
                if not hasattr(video_config, 'transform'):
                    try:
                        if HAS_TRANSFORM:
                            setattr(video_config, 'transform', Transform(0))
                        else:
                            # Try setting to 0 or None as fallback
                            setattr(video_config, 'transform', 0)
                    except:
                        pass
                camera.configure(video_config)
                camera.start()
                print(f"Camera initialized successfully (config {i+1})")
                return True
            except Exception as e:
                error_msg = str(e)
                if 'transform' in error_msg.lower():
                    print(f"Config {i+1} failed (transform issue): {error_msg}")
                else:
                    print(f"Config {i+1} failed: {error_msg}")
                continue  # Try next config
        
        # All configs failed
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
            # Handle different frame formats
            if frame.shape[2] == 4:  # XRGB8888 format (4 channels)
                frame = frame[:, :, :3]  # Take first 3 channels (RGB)
            elif len(frame.shape) != 3 or frame.shape[2] != 3:
                if len(frame.shape) == 2:  # Grayscale
                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            # picamera2 returns RGB, MediaPipe expects RGB
            return frame
    except Exception as e:
        print(f"Error capturing frame: {e}")
        return None

def process_frame(frame):
    """Process frame with MediaPipe pose estimation"""
    if frame is None:
        return None, None
    
    # MediaPipe processes RGB images
    results = pose.process(frame)
    
    # Draw pose landmarks on the frame
    annotated_frame = frame.copy()
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(
            annotated_frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 0, 0), thickness=2)
        )
    
    # Convert back to BGR for OpenCV display
    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
    
    return annotated_frame, results

def save_pose_data(results, timestamp):
    """Save pose landmarks to the current output file"""
    global output_file
    if output_file and results.pose_landmarks:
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
        pose_data.append(landmark_data)

def video_capture_worker():
    """Worker thread for continuous video capture and processing"""
    global current_frame, is_recording, pose_data, output_file
    
    target_fps = 30
    frame_interval = 1.0 / target_fps  # Time per frame in seconds
    
    while True:
        loop_start = time.time()
        
        frame = get_frame()
        if frame is not None:
            timestamp = time.time()
            annotated_frame, results = process_frame(frame)
            
            with frame_lock:
                current_frame = annotated_frame
            
            # Save pose data if recording
            if is_recording and output_file and results.pose_landmarks:
                save_pose_data(results, timestamp)
        
        # Calculate elapsed time and sleep only if processing was faster than frame interval
        elapsed_time = time.time() - loop_start
        sleep_time = max(0, frame_interval - elapsed_time)
        if sleep_time > 0:
            time.sleep(sleep_time)

def generate_frames():
    """Generator function for video streaming"""
    global current_frame
    while True:
        with frame_lock:
            if current_frame is not None:
                frame = current_frame.copy()
            else:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
        
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/start_session', methods=['POST'])
def start_session():
    """Start a new recording session"""
    global is_recording, pose_data, output_file
    
    if is_recording:
        return jsonify({'status': 'error', 'message': 'Session already running'}), 400
    
    # Create output filename with timestamp
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f'pose_session_{timestamp}.json'
    output_file = os.path.join(OUTPUT_DIR, filename)
    
    pose_data = []
    is_recording = True
    
    return jsonify({
        'status': 'success',
        'message': 'Session started',
        'output_file': output_file
    })

@app.route('/stop_session', methods=['POST'])
def stop_session():
    """Stop the current recording session and save data"""
    global is_recording, pose_data, output_file
    
    if not is_recording:
        return jsonify({'status': 'error', 'message': 'No session running'}), 400
    
    is_recording = False
    
    # Save pose data to file
    if output_file and pose_data:
        with open(output_file, 'w') as f:
            json.dump({
                'session_info': {
                    'start_time': pose_data[0]['timestamp'] if pose_data else None,
                    'end_time': pose_data[-1]['timestamp'] if pose_data else None,
                    'total_frames': len(pose_data)
                },
                'pose_data': pose_data
            }, f, indent=2)
        
        saved_file = output_file
        
        # Automatically run inference on the saved session
        inference_results = None
        inference_error = None
        if model_interpreter is not None:
            predictions, error = run_inference_on_session(saved_file)
            if error:
                inference_error = error
            else:
                inference_results = predictions
        
        output_file = None
        return jsonify({
            'status': 'success',
            'message': 'Session stopped and saved',
            'output_file': saved_file,
            'frames_recorded': len(pose_data),
            'inference_complete': inference_results is not None,
            'inference_error': inference_error,
            'predictions_count': len(inference_results) if inference_results else 0
        })
    
    output_file = None
    return jsonify({
        'status': 'success',
        'message': 'Session stopped',
        'frames_recorded': len(pose_data) if pose_data else 0
    })

@app.route('/status', methods=['GET'])
def get_status():
    """Get current session status"""
    global is_recording, output_file, camera, current_frame, model_interpreter
    # Check if camera is working by checking if we're receiving frames
    camera_initialized = camera is not None
    camera_working = camera_initialized and current_frame is not None
    
    return jsonify({
        'is_recording': is_recording,
        'output_file': output_file,
        'frames_recorded': len(pose_data) if pose_data else 0,
        'camera_initialized': camera_initialized,
        'camera_working': camera_working,
        'model_loaded': model_interpreter is not None
    })

@app.route('/run_inference', methods=['POST'])
def run_inference():
    """Run model inference on a specific session file"""
    data = request.get_json()
    json_path = data.get('json_path') if data else None
    
    if not json_path:
        # Try to get from query parameter
        json_path = request.args.get('json_path')
    
    if not json_path:
        return jsonify({'status': 'error', 'message': 'No json_path provided'}), 400
    
    if not os.path.exists(json_path):
        return jsonify({'status': 'error', 'message': f'File not found: {json_path}'}), 404
    
    predictions, error = run_inference_on_session(json_path)
    
    if error:
        return jsonify({
            'status': 'error',
            'message': error
        }), 500
    
    return jsonify({
        'status': 'success',
        'predictions': predictions,
        'count': len(predictions) if predictions else 0
    })

@app.route('/get_predictions', methods=['GET'])
def get_predictions():
    """Get predictions for a session file"""
    json_path = request.args.get('json_path')
    
    if not json_path:
        return jsonify({'status': 'error', 'message': 'No json_path provided'}), 400
    
    if not os.path.exists(json_path):
        return jsonify({'status': 'error', 'message': f'File not found: {json_path}'}), 404
    
    predictions, error = run_inference_on_session(json_path)
    
    if error:
        return jsonify({
            'status': 'error',
            'message': error
        }), 500
    
    return jsonify({
        'status': 'success',
        'predictions': predictions,
        'count': len(predictions) if predictions else 0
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

if __name__ == '__main__':
    # Load model first
    print("Loading model...")
    if load_model():
        print("✓ Model loaded successfully")
    else:
        print("⚠ Model not loaded - inference will be disabled")
    
    print("Initializing camera...")
    if init_camera():
        print("✓ Camera initialized successfully")
        print("Starting web server on http://0.0.0.0:5000")
        # Start a thread to continuously capture and process frames
        capture_thread = Thread(target=video_capture_worker, daemon=True)
        capture_thread.start()
        try:
            app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
        finally:
            close_camera()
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
