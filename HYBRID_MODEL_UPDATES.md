# Hybrid Model Updates - Pi Fog

## Summary
Updated `tfapp.py` to use a hybrid model (`fog_hybrid_model.h5`) that combines video pose data with IMU gyroscope data for improved Freezing of Gait (FoG) detection.

## Changes Made

### 1. Added IMU Support Files
- **Copied** `imu_handler.py` from `pi-gait` project
  - Provides `IMUDevice` class for Bluetooth Low Energy communication with WiT IMU devices
  - Handles data parsing for accelerometer, gyroscope, and angle data

### 2. Updated `tfapp.py`

#### Model Changes
- **Model Path**: Changed from `fog_video_model.h5` to `fog_hybrid_model.h5`
- **Input Features**: Now accepts 11 features per timestep:
  - 8 pose features (4 keypoints × 2 coordinates: hips and knees)
  - 3 gyroscope features (AsX, AsY, AsZ from IMU)
- **Window Size**: Still 300 frames (10 seconds at 30fps)

#### New Imports
```python
import asyncio
import bleak
from collections import deque
from imu_handler import IMUDevice
```

#### IMU Data Collection
- **Global Variables**:
  - `imu_device`: Connection to IMU device
  - `imu_data`: Latest IMU readings
  - `imu_history`: Rolling buffer of last 200 samples
  - `imu_recording_buffer`: Buffer for recording session data
  - `loop` and `loop_thread`: Asyncio event loop for Bluetooth operations

- **Key Functions**:
  - `imu_callback()`: Called when IMU data is received, stores in buffers
  - `run_async_loop()`: Manages asyncio event loop in background thread
  - `start_loop()`: Initializes asyncio loop
  - `is_imu_connected()`: Check IMU connection status

#### Recording Session Updates
- **`start_session()`**:
  - Now creates an additional IMU data file (`imu_session_TIMESTAMP.json`)
  - Clears IMU recording buffer at start
  - Reports IMU connection status

- **`stop_session()`**:
  - Saves IMU data buffer to separate JSON file
  - Passes IMU buffer to background processing thread

- **`process_video_background()`**:
  - Now accepts `imu_buf` parameter
  - Saves both pose and IMU data in session JSON
  - Reports number of IMU samples captured

#### Inference Updates
- **`process_pose_json_for_inference()`**:
  - Loads both `pose_data` and `imu_data` from session JSON
  - Synchronizes IMU and pose data by timestamp (tolerance: 0.1 seconds)
  - Applies smoothing to both pose and IMU features
  - Returns combined features: shape `(n_frames, 11)`

- **`run_inference_on_session()`**:
  - Updated to handle combined pose + IMU features
  - Input shape: `(1, 300, 11)` per window

#### New API Endpoints
- **`GET /api/imu-data`**: Get latest IMU readings and history
- **`GET /api/imu/scan`**: Scan for Bluetooth IMU devices (10 second timeout)
- **`POST /api/imu/connect`**: Connect to IMU device by MAC address
- **`POST /api/imu/disconnect`**: Disconnect from IMU device
- **`GET /api/imu/status`**: Get current IMU connection status

#### Status Endpoint Update
- **`GET /status`**: Now includes `imu_connected` field

#### Startup Changes
- **Main Block**:
  - Starts asyncio loop for IMU operations
  - Added cleanup for IMU device on shutdown
  - Updated messages to indicate "Hybrid model"

### 3. Updated `templates/index.html`

#### UI Changes
- **Header**: Changed to "Pi Fog - Hybrid Model"
- **Subtitle**: "Raspberry Pi Camera + IMU with MediaPipe Pose + FoG Detection"

#### New Controls
- **"Scan & Connect IMU" button**: Scans for and auto-connects to first WiT IMU device found
- **"Disconnect IMU" button**: Disconnects from current IMU device

#### Status Display
- Added **IMU Status** row showing connection state with ✓/✗ indicator
- Model status now shows "Loaded (Hybrid)"

#### JavaScript Functions
- **`scanAndConnect()`**: 
  - Calls `/api/imu/scan` to find devices
  - Auto-connects to first device found
  - Updates UI and shows notifications

- **`disconnectIMU()`**: 
  - Calls `/api/imu/disconnect`
  - Updates button states

- **`updateIMUStatus()`**: 
  - Polls `/api/imu/status`
  - Updates status display

- **`updateCameraStatus()`**: 
  - Enhanced to also update IMU status
  - Manages button enable/disable states

#### Instructions Updated
- Step 1: Connect to IMU device first
- Step 2: Start recording session
- Notes about hybrid model using pose + IMU data
- Updated output file descriptions

### 4. Updated `requirements.txt`
- Added `bleak==0.21.1` for Bluetooth Low Energy support
- Added comment explaining bleak usage

## Output Files Structure

### Session JSON (`pose_session_TIMESTAMP.json`)
```json
{
  "session_info": {
    "start_time": 1234567890.123,
    "end_time": 1234567900.456,
    "total_frames": 300,
    "imu_frames": 500,
    "inference_complete": true,
    "video_file": "output/pose_session_TIMESTAMP.mp4",
    "fog_frames": 45,
    "fog_percentage": 15.0
  },
  "pose_data": [
    {
      "timestamp": 1234567890.123,
      "landmarks": [...],
      "FoG": 0
    },
    ...
  ],
  "imu_data": [
    {
      "timestamp": 1234567890.123,
      "accel": {"x": 0.0, "y": 0.0, "z": 9.8},
      "gyro": {"x": 0.1, "y": -0.2, "z": 0.05}
    },
    ...
  ]
}
```

### IMU Data File (`imu_session_TIMESTAMP.json`)
Separate file with raw IMU data for backup/debugging.

## Usage Instructions

1. **Setup**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Application**:
   ```bash
   python3 tfapp.py
   ```

3. **Web Interface** (http://raspberry-pi-ip:5000):
   - Click "Scan & Connect IMU" to connect to WiT IMU device
   - Wait for "✓ Connected" status
   - Click "Start Session" to begin recording
   - Perform walking activity
   - Click "Stop Session" when done
   - Wait for processing to complete (pose extraction → hybrid inference)

4. **Model Requirements**:
   - Hybrid model expects 11 features: 8 pose + 3 gyroscope
   - If IMU not connected, gyroscope features will be zeros (model may still work but with reduced accuracy)

## Technical Notes

### IMU Device Compatibility
- Supports WiT Motion IMU devices (BWT901BLE5.0)
- Communicates via Bluetooth Low Energy (BLE)
- Gyroscope data in degrees/second
- Sample rate: varies (typically 50-100Hz)

### Data Synchronization
- Pose data: 30 fps (from camera)
- IMU data: variable rate (50-100Hz typical)
- Synchronization: nearest timestamp matching within 0.1 second tolerance

### Feature Processing
- **Pose**: MediaPipe normalized coords → ViTPose pixel coords → motion differences
- **IMU**: Raw gyroscope values → smoothing (window size 3)
- **Combined**: Concatenated to shape `(n_frames, 11)`

### Model Input Shape
- Batch size: 1
- Window size: 300 timesteps
- Features: 11 (8 pose + 3 gyro)
- Final shape: `(1, 300, 11)`

## Troubleshooting

### IMU Not Connecting
1. Ensure IMU device is powered on
2. Check Bluetooth is enabled on Raspberry Pi
3. Device may need to be within 10 meters
4. Try "Scan & Connect" button multiple times
5. Check device name contains "WT", "WIT", "BWT", or "WITMOTION"

### Recording Without IMU
- System will still record video and pose data
- IMU features will be zeros in inference
- Model accuracy may be reduced

### Hybrid Model Not Loading
- Ensure `fog_hybrid_model.h5` exists in project root
- Model must be compatible with TensorFlow 2.18.0 / Keras 3.x
- Check model expects 11 input features

## Files Modified
- ✅ `tfapp.py` - Main application with hybrid model and IMU support
- ✅ `templates/index.html` - UI with IMU controls
- ✅ `requirements.txt` - Added bleak dependency
- ✅ `imu_handler.py` - Copied from pi-gait (new file)

## Testing Checklist
- [ ] Scan for IMU devices
- [ ] Connect to IMU device
- [ ] View IMU data in real-time
- [ ] Record session with video + IMU
- [ ] Verify IMU data saved to file
- [ ] Verify hybrid model inference runs
- [ ] Check output JSON contains both pose and IMU data
- [ ] Disconnect IMU device

