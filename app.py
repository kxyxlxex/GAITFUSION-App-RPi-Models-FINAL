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

try:
    from libcamera import Transform
    HAS_TRANSFORM = True
except ImportError:
    HAS_TRANSFORM = False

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

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
    model_complexity=1,
    min_detection_confidence=0.1,
    min_tracking_confidence=0.1
)

camera = None
is_recording = False
frame_lock = Lock()
camera_lock = Lock()
current_frame = None
output_file = None
video_file = None
video_writer = None

MODEL_PATH = 'fog_video_model.tflite'
WINDOW_PTS = 300
LOWER_BODY_INDICES = [13, 14, 15, 16]
NUM_KEYPOINTS = len(LOWER_BODY_INDICES)
SMOOTHING_WINDOW = 3
PREDICTION_THRESHOLD = 0.75  # Default threshold (optimal threshold from training should be used)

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

model_interpreter = None
model_input_details = None
model_output_details = None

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
            model_interpreter = tflite.Interpreter(model_path=MODEL_PATH)
        else:
            model_interpreter = tflite.Interpreter(MODEL_PATH)
        
        model_interpreter.allocate_tensors()
        model_input_details = model_interpreter.get_input_details()
        model_output_details = model_interpreter.get_output_details()
        print(f"Model loaded successfully. Input shape: {model_input_details[0]['shape']}")
        return True
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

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

def process_pose_json_for_inference(json_path):
    """Load and process pose JSON file for model inference"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    pose_data_list = data.get('pose_data', [])
    if not pose_data_list:
        return None, None
    
    keypoints_list = []
    timestamps = []
    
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
        return None, None
    
    keypoints = np.array(keypoints_list, dtype=np.float32)
    timestamps = np.array(timestamps)
    
    # Shape: (1, n_frames, 8) - 8 features = 4 keypoints × 2 coords
    keypoints_reshaped = keypoints.reshape(1, len(keypoints), NUM_KEYPOINTS * 2)
    keypoints_smoothed = smooth_keypoints(keypoints_reshaped, window_size=SMOOTHING_WINDOW)
    keypoints_processed = keypoints_smoothed.reshape(len(keypoints), NUM_KEYPOINTS * 2)
    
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
    
    predictions = []
    n_frames = len(keypoints)
    if n_frames < WINDOW_PTS:
        return None, f"Insufficient frames: {n_frames} < {WINDOW_PTS} required"
    
    n_windows = (n_frames - WINDOW_PTS) // WINDOW_PTS + 1
    
    for w in range(n_windows):
        start_idx = w * WINDOW_PTS
        end_idx = (w + 1) * WINDOW_PTS
        
        if end_idx > n_frames:
            start_idx = n_frames - WINDOW_PTS
            end_idx = n_frames
        
        if start_idx < 0:
            break
        
        window_input = keypoints[start_idx:end_idx].reshape(1, WINDOW_PTS, NUM_KEYPOINTS * 2).astype(np.float32)
        
        try:
            model_interpreter.set_tensor(model_input_details[0]['index'], window_input)
            model_interpreter.invoke()
            prediction = model_interpreter.get_tensor(model_output_details[0]['index'])
            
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
        except Exception as e:
            print(f"Error during inference: {e}")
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
    """Process video file to extract pose landmarks"""
    print(f"Processing video for pose extraction: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, f"Could not open video file: {video_path}"
    
    pose_data_list = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_time = time.time()
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process with MediaPipe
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
        if frame_idx % 30 == 0:
            print(f"  Processed {frame_idx}/{frame_count} frames...")
    
    cap.release()
    print(f"✓ Extracted pose data from {len(pose_data_list)} frames")
    return pose_data_list, None

def create_annotated_video(video_path, output_path, pose_data_list, fog_predictions=None):
    """Create annotated video with pose overlay and optional FoG indicators"""
    print(f"Creating annotated video: {output_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, f"Could not open video file: {video_path}"
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Create lookup for pose data and FoG predictions by frame index
    pose_by_frame = {i: data for i, data in enumerate(pose_data_list)}
    fog_by_frame = {}
    if fog_predictions:
        # Match predictions to frames by timestamp
        for i, pose_data in enumerate(pose_data_list):
            frame_ts = pose_data['timestamp']
            closest_pred = None
            min_diff = float('inf')
            for pred in fog_predictions:
                diff = abs(pred['timestamp'] - frame_ts)
                if diff < min_diff and diff < 0.1:
                    min_diff = diff
                    closest_pred = pred
            if closest_pred:
                fog_by_frame[i] = closest_pred['prediction'] == 1
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Get pose data for this frame
        if frame_idx in pose_by_frame:
            # Re-process to get landmarks for drawing
            results = pose.process(frame_rgb)
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    frame_rgb,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2, circle_radius=2),
                    mp_drawing.DrawingSpec(color=(0, 0, 0), thickness=2)
                )
            
            # Add FoG indicator if available
            if frame_idx in fog_by_frame and fog_by_frame[frame_idx]:
                # Draw red overlay or text indicating FoG
                cv2.rectangle(frame_rgb, (10, 10), (200, 60), (255, 0, 0), -1)
                cv2.putText(frame_rgb, "FoG DETECTED", (20, 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Convert back to BGR for video writer
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
        
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  Annotated {frame_idx} frames...")
    
    cap.release()
    out.release()
    print(f"✓ Created annotated video: {output_path}")
    return True, None

def video_capture_worker():
    """Worker thread for continuous video preview and recording"""
    global current_frame, video_writer, is_recording
    
    frame_interval = 1.0 / 30
    
    while True:
        loop_start = time.time()
        frame = get_frame()
        if frame is not None:
            # Convert RGB to BGR for display and video
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            
            # Write to video if recording
            if is_recording and video_writer is not None:
                try:
                    video_writer.write(frame_bgr)
                except Exception as e:
                    print(f"Error writing video frame: {e}")
            
            with frame_lock:
                current_frame = frame_bgr
        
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
        
        ret, buffer = cv2.imencode('.jpg', frame)
        if ret:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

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
    global is_recording, output_file, video_file, video_writer, camera
    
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
    output_file = os.path.join(OUTPUT_DIR, json_filename)
    video_file = os.path.join(OUTPUT_DIR, video_filename)
    
    try:
        # Create video writer
        print(f"Starting video recording: {video_file} ({width}x{height})")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(video_file, fourcc, 30.0, (width, height))
        
        if not video_writer.isOpened():
            raise Exception("Failed to open video writer")
        
        print("✓ Video recording started")
    except Exception as e:
        print(f"Failed to start video recording: {e}")
        video_writer = None
        return jsonify({'status': 'error', 'message': f'Failed to start video recording: {str(e)}'}), 500
    
    is_recording = True
    
    return jsonify({
        'status': 'success',
        'message': 'Session started',
        'output_file': output_file,
        'video_file': video_file
    })

@app.route('/stop_session', methods=['POST'])
def stop_session():
    """Stop the current recording session, process video, and save data"""
    global is_recording, output_file, video_file, camera
    
    try:
        if not is_recording:
            return jsonify({'status': 'error', 'message': 'No session running'}), 400
        
        is_recording = False
        
        # Stop video recording
        global video_writer
        if video_writer is not None:
            try:
                print("Stopping video recording...")
                video_writer.release()
                video_writer = None
                print(f"✓ Video saved: {video_file}")
            except Exception as e:
                print(f"Error stopping video recording: {e}")
                video_writer = None
        
        if not video_file or not os.path.exists(video_file):
            output_file = None
            video_file = None
            return jsonify({
                'status': 'error',
                'message': 'Video file not found'
            }), 500
        
        # Process video to extract pose data
        print("Processing video for pose extraction...")
        pose_data_list, error = process_video_for_pose(video_file)
        
        if error:
            output_file = None
            video_file = None
            return jsonify({
                'status': 'error',
                'message': f'Failed to process video: {error}'
            }), 500
        
        if not pose_data_list or len(pose_data_list) == 0:
            output_file = None
            video_file = None
            return jsonify({
                'status': 'error',
                'message': 'No pose data extracted from video'
            }), 500
        
        # Save initial JSON without inference
        saved_file = output_file
        frames_count = len(pose_data_list)
        session_data = {
            'session_info': {
                'start_time': pose_data_list[0]['timestamp'] if pose_data_list else None,
                'end_time': pose_data_list[-1]['timestamp'] if pose_data_list else None,
                'total_frames': frames_count,
                'inference_complete': False,
                'video_file': video_file
            },
            'pose_data': pose_data_list
        }
        
        with open(saved_file, 'w') as f:
            json.dump(session_data, f, indent=2)
        
        print(f"✓ Pose data saved to {saved_file} with {frames_count} frames")
        
        # Run inference if model is available
        inference_success = False
        fog_count = 0
        predictions = None
        
        if model_interpreter is not None:
            try:
                print("Running FoG inference...")
                predictions, error = run_inference_on_session(saved_file)
                if error:
                    print(f"Inference error: {error}")
                elif predictions:
                    # Create a lookup dict from timestamp to prediction
                    pred_lookup = {p['timestamp']: p['prediction'] for p in predictions}
                    
                    # Add FoG field to each frame in pose_data
                    for frame in session_data['pose_data']:
                        frame_ts = frame['timestamp']
                        # Find closest prediction by timestamp
                        if frame_ts in pred_lookup:
                            frame['FoG'] = pred_lookup[frame_ts]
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
                        
                        if frame.get('FoG') == 1:
                            fog_count += 1
                    
                    # Update session info
                    session_data['session_info']['inference_complete'] = True
                    session_data['session_info']['inference_timestamp'] = time.time()
                    session_data['session_info']['fog_frames'] = fog_count
                    session_data['session_info']['fog_percentage'] = round(fog_count / frames_count * 100, 2) if frames_count > 0 else 0
                    
                    # Re-save with FoG predictions included
                    with open(saved_file, 'w') as f:
                        json.dump(session_data, f, indent=2)
                    
                    inference_success = True
                    print(f"✓ Inference complete! FoG detected in {fog_count}/{frames_count} frames ({session_data['session_info']['fog_percentage']}%)")
            except Exception as e:
                print(f"Inference failed: {e}")
                import traceback
                traceback.print_exc()
        
        # Create annotated video with pose overlay and FoG indicators
        original_video_file = video_file  # Save before clearing
        annotated_video_file = video_file.replace('.mp4', '_annotated.mp4')
        print("Creating annotated video...")
        success, error = create_annotated_video(video_file, annotated_video_file, pose_data_list, predictions)
        
        if not success:
            print(f"Warning: Failed to create annotated video: {error}")
            annotated_video_file = None
        
        output_file = None
        video_file = None
        
        return jsonify({
            'status': 'success',
            'message': 'Session stopped and processed' + (' with FoG inference' if inference_success else ''),
            'output_file': saved_file,
            'video_file': original_video_file,
            'annotated_video_file': annotated_video_file,
            'frames_recorded': frames_count
        })
    
    except Exception as e:
        print(f"Error in stop_session: {e}")
        import traceback
        traceback.print_exc()
        is_recording = False
        output_file = None
        video_file = None
        # Clean up video writer
        global video_writer
        if video_writer is not None:
            try:
                video_writer.release()
            except:
                pass
            video_writer = None
        return jsonify({
            'status': 'error',
            'message': f'Server error: {str(e)}'
        }), 500

@app.route('/status', methods=['GET'])
def get_status():
    """Get current session status"""
    global is_recording, output_file, camera, current_frame, model_interpreter
    return jsonify({
        'is_recording': is_recording,
        'output_file': output_file,
        'camera_initialized': camera is not None,
        'camera_working': camera is not None and current_frame is not None,
        'model_loaded': model_interpreter is not None
    })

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
    
    # Load the existing file and add FoG predictions
    with open(json_path, 'r') as f:
        session_data = json.load(f)
    
    pose_data = session_data.get('pose_data', [])
    pred_lookup = {p['timestamp']: p['prediction'] for p in predictions}
    fog_count = 0
    
    for frame in pose_data:
        frame_ts = frame['timestamp']
        if frame_ts in pred_lookup:
            frame['FoG'] = pred_lookup[frame_ts]
        else:
            closest_pred = None
            min_diff = float('inf')
            for pred in predictions:
                diff = abs(pred['timestamp'] - frame_ts)
                if diff < min_diff and diff < 0.1:
                    min_diff = diff
                    closest_pred = pred
            frame['FoG'] = closest_pred['prediction'] if closest_pred else None
        
        if frame.get('FoG') == 1:
            fog_count += 1
    
    # Update session info
    session_data['session_info']['inference_complete'] = True
    session_data['session_info']['inference_timestamp'] = time.time()
    session_data['session_info']['fog_frames'] = fog_count
    session_data['session_info']['fog_percentage'] = round(fog_count / len(pose_data) * 100, 2) if pose_data else 0
    session_data['pose_data'] = pose_data
    
    # Save updated file
    with open(json_path, 'w') as f:
        json.dump(session_data, f, indent=2)
    
    print(f"✓ Inference complete! FoG detected in {fog_count}/{len(pose_data)} frames ({session_data['session_info']['fog_percentage']}%)")
    
    return jsonify({
        'status': 'success',
        'message': 'Inference complete, file updated with FoG predictions',
        'file': json_path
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
    print("Loading model...")
    if load_model():
        print("✓ Model loaded successfully")
    else:
        print("⚠ Model not loaded - inference will be disabled")
    
    print("Initializing camera...")
    if init_camera():
        print("✓ Camera initialized successfully")
        print("Starting web server on http://0.0.0.0:5000")
        Thread(target=video_capture_worker, daemon=True).start()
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
