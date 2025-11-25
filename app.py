from flask import Flask, render_template, Response, jsonify, request
import cv2
import mediapipe as mp
import numpy as np
import json
import os
from datetime import datetime
from threading import Thread, Lock
import time

app = Flask(__name__)

# MediaPipe setup
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose(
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
recording_thread = None

# Output directory
OUTPUT_DIR = 'output'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def init_camera():
    """Initialize the Raspberry Pi camera"""
    global camera
    try:
        # Try using picamera2 (modern API)
        from picamera2 import Picamera2
        print("Found picamera2, initializing camera...")
        camera = Picamera2()
        
        # Try configurations in order (like pi-gait)
        configs = [
            lambda: camera.create_video_configuration(
                main={"size": (640, 480), "format": "RGB888"},
                controls={"FrameRate": 30}
            ),
            lambda: camera.create_video_configuration(
                main={"size": (640, 480), "format": "XRGB8888"},
                controls={"FrameRate": 30}
            ),
            lambda: camera.create_video_configuration(
                main={"size": (640, 480)},
                controls={"FrameRate": 30}
            ),
            lambda: camera.create_video_configuration(),
        ]
        
        for config_func in configs:
            try:
                video_config = config_func()
                camera.configure(video_config)
                camera.start()
                # Wait a moment for camera to stabilize
                time.sleep(1.0)
                print("Camera initialized successfully")
                return True
            except Exception as e:
                print(f"Config failed: {e}")
                continue  # Try next config
        
        # All configs failed
        print("All camera configurations failed")
        camera = None
        return False
    except ImportError as e:
        # Fallback to OpenCV if picamera2 is not available
        print("=" * 50)
        print("WARNING: picamera2 not available!")
        print("=" * 50)
        print("picamera2 is required for Raspberry Pi camera module.")
        print("This usually means:")
        print("  1. You're not in the virtual environment (run: source venv/bin/activate)")
        print("  2. picamera2 isn't installed (run: pip install picamera2)")
        print("  3. You're not on a Raspberry Pi (picamera2 only works on Raspberry Pi)")
        print("")
        print("Falling back to OpenCV (USB cameras only)...")
        print("=" * 50)
        try:
            camera = cv2.VideoCapture(0)
            if not camera.isOpened():
                print("ERROR: Could not open camera with OpenCV either!")
                camera = None
                return False
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            time.sleep(1.0)  # Wait for camera to stabilize
            print("OpenCV camera opened successfully (USB camera)")
            return True
        except Exception as e2:
            print(f"Error initializing camera with OpenCV: {e2}")
            camera = None
            return False
    except Exception as e:
        print(f"Error initializing camera: {e}")
        import traceback
        traceback.print_exc()
        camera = None
        return False

def get_frame():
    """Capture a frame from the camera"""
    global camera
    try:
        with camera_lock:
            if camera is None:
                return None
            
            # Check if it's picamera2 (has capture_array method)
            if hasattr(camera, 'capture_array'):
                # picamera2
                frame = camera.capture_array()
                # Handle different frame formats
                if frame.shape[2] == 4:  # XRGB8888 format (4 channels)
                    frame = frame[:, :, :3]  # Take first 3 channels (RGB)
                elif len(frame.shape) != 3 or frame.shape[2] != 3:
                    if len(frame.shape) == 2:  # Grayscale
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
                # picamera2 returns RGB, MediaPipe expects RGB
                return frame
            else:
                # OpenCV
                ret, frame = camera.read()
                if ret:
                    # Convert BGR to RGB for MediaPipe
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    return frame
                return None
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
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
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
    
    while True:
        frame = get_frame()
        if frame is not None:
            timestamp = time.time()
            annotated_frame, results = process_frame(frame)
            
            with frame_lock:
                current_frame = annotated_frame
            
            # Save pose data if recording
            if is_recording and output_file and results.pose_landmarks:
                save_pose_data(results, timestamp)
        
        time.sleep(0.033)  # ~30 fps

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
        output_file = None
        return jsonify({
            'status': 'success',
            'message': 'Session stopped and saved',
            'output_file': saved_file,
            'frames_recorded': len(pose_data)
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
    global is_recording, output_file, camera, current_frame
    # Check if camera is working by checking if we're receiving frames
    camera_initialized = camera is not None
    camera_working = camera_initialized and current_frame is not None
    
    return jsonify({
        'is_recording': is_recording,
        'output_file': output_file,
        'frames_recorded': len(pose_data) if pose_data else 0,
        'camera_initialized': camera_initialized,
        'camera_working': camera_working
    })

if __name__ == '__main__':
    # Check if running in virtual environment
    import sys
    in_venv = (hasattr(sys, 'real_prefix') or 
              (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix))
    if not in_venv:
        print("=" * 60)
        print("WARNING: Not running in a virtual environment!")
        print("=" * 60)
        print("To activate the virtual environment, run:")
        print("  source venv/bin/activate")
        print("")
        print("Continuing anyway, but packages may not be found...")
        print("=" * 60)
        print("")
    
    # Try to import picamera2 to give early warning
    try:
        import picamera2
        print("✓ picamera2 module found")
    except ImportError:
        print("✗ picamera2 module not found")
        print("  Install with: pip install picamera2")
        print("  Or run: ./setup.sh")
        print("")
    
    print("Initializing camera...")
    if init_camera():
        if camera and hasattr(camera, 'capture_array'):
            print("✓ Camera initialized successfully (picamera2)")
        else:
            print("✓ Camera initialized successfully (OpenCV - USB camera)")
        print("Starting web server on http://0.0.0.0:5000")
        # Start a thread to continuously capture and process frames
        capture_thread = Thread(target=video_capture_worker, daemon=True)
        capture_thread.start()
        app.run(host='0.0.0.0', port=5000, threaded=True, debug=False)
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
