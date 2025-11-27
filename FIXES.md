# Bug Fixes for Hybrid Model

## Issues Fixed

### 1. Threading Import Error
**Error:**
```
NameError: name 'threading' is not defined
```

**Fix:**
Added `import threading` to the imports section. The code was using `threading.Thread()` in `start_loop()` but only had `from threading import Thread, Lock` without importing the module itself.

**Changed in tfapp.py:**
```python
from threading import Thread, Lock
import threading  # Added this line
```

---

### 2. Model Input Shape Error
**Error:**
```
Warning: Model warmup failed: Layer "FoG_Hybrid_Model" expects 2 input(s), but it received 1 input tensors. 
Inputs received: [<tf.Tensor 'data:0' shape=(1, 300, 11) dtype=float32>]
```

**Root Cause:**
The hybrid model architecture (from `hybridmodel.cpp`) has **TWO separate inputs**, not one combined input:

```python
# From hybridmodel.cpp - Model Architecture
imu_input = Input(shape=(WINDOW_PTS, 3), name='imu_input')      # 3 gyroscope features
pose_input = Input(shape=(WINDOW_PTS, 8), name='pose_input')    # 8 pose features (4 keypoints × 2)
...
model = Model(inputs=[imu_input, pose_input], outputs=output, name='FoG_Hybrid_Model')
```

The model expects:
- **Input 1 (IMU)**: Shape `(batch, 300, 3)` - 3 gyroscope features (GYR_ML, GYR_AP, GYR_SI)
- **Input 2 (Pose)**: Shape `(batch, 300, 8)` - 8 pose motion features (4 keypoints × 2 coords)

**Fix:**

#### Updated Model Warmup (2 places)
Changed from passing one combined tensor to passing two separate tensors:

```python
# OLD (incorrect - combined input)
warmup_input = np.zeros((1, WINDOW_PTS, NUM_KEYPOINTS * 2 + NUM_IMU_FEATURES), dtype=np.float32)
_ = model.predict(warmup_input, verbose=0)

# NEW (correct - two separate inputs)
warmup_imu = np.zeros((1, WINDOW_PTS, NUM_IMU_FEATURES), dtype=np.float32)
warmup_pose = np.zeros((1, WINDOW_PTS, NUM_KEYPOINTS * 2), dtype=np.float32)
_ = model.predict([warmup_imu, warmup_pose], verbose=0)
```

#### Updated `process_pose_json_for_inference()`
Changed to return **separate** pose and IMU arrays instead of combining them:

```python
# OLD signature
def process_pose_json_for_inference(json_path):
    ...
    return combined_features, timestamps  # Combined (n_frames, 11)

# NEW signature
def process_pose_json_for_inference(json_path):
    ...
    return keypoints_motion, imu_processed, timestamps  # Separate arrays
```

Returns:
- `keypoints_motion`: Shape `(n_frames, 8)` - pose motion features
- `imu_processed`: Shape `(n_frames, 3)` - IMU gyroscope features
- `timestamps`: Shape `(n_frames,)` - frame timestamps

#### Updated `run_inference_on_session()`
Changed to pass two separate inputs to the model:

```python
# OLD (incorrect - combined input)
window_input = combined_features[start_idx:end_idx].reshape(1, WINDOW_PTS, 11).astype(np.float32)
prediction = model.predict(window_input, verbose=0)

# NEW (correct - two separate inputs)
imu_window = imu_features[start_idx:end_idx].reshape(1, WINDOW_PTS, 3).astype(np.float32)
pose_window = pose_features[start_idx:end_idx].reshape(1, WINDOW_PTS, 8).astype(np.float32)
prediction = model.predict([imu_window, pose_window], verbose=0)
```

---

## Model Architecture Summary

From `hybridmodel.cpp`, the hybrid model has:

### Two Branches:
1. **IMU Branch**:
   - Input: `(300, 3)` - 3 gyroscope features
   - Bidirectional LSTM layers (32 → 16 units)
   
2. **Pose Branch**:
   - Input: `(300, 8)` - 8 pose features (4 keypoints × 2 coords)
   - Bidirectional LSTM layers (32 → 16 units)

### Merged Processing:
- Concatenate both branches: `(300, 32)` from IMU + `(300, 32)` from pose = `(300, 64)`
- Dense layers for joint processing
- Output: `(300, 1)` - FoG probability per frame

### Key Point:
The model does **NOT** concatenate inputs before processing. Instead:
1. Each branch processes its own input separately through LSTM layers
2. The outputs of both LSTMs are concatenated
3. Then joint processing occurs

This is why the model expects `[imu_input, pose_input]` as a **list of two tensors**, not one combined tensor.

---

## Testing

All fixes verified:
- ✅ Python syntax check passed
- ✅ No linter errors
- ✅ Model input shapes now match architecture

Next steps for user:
1. Test model warmup on Raspberry Pi
2. Test scanning and connecting to IMU device
3. Test recording session with video + IMU data
4. Test inference with hybrid model

---

---

### **3. JSON Serialization Error with IMU Connection Status**
**Error:**
```
TypeError: Object of type _DeprecatedIsConnectedReturn is not JSON serializable
```

**Root Cause:**
The bleak library's `BleakClient.is_connected` property returns a `_DeprecatedIsConnectedReturn` object instead of a plain boolean. This object cannot be serialized to JSON by Flask's `jsonify()`.

The error occurred in two endpoints:
- `/status` (line 924): `'imu_connected': is_imu_connected()`
- `/api/imu/status` (line 1121): `'connected': is_imu_connected()`

**Solution:**
Updated `is_imu_connected()` to explicitly convert to boolean:

```python
# OLD (returns _DeprecatedIsConnectedReturn object)
def is_imu_connected():
    return imu_device is not None and imu_device.is_open and imu_device.is_connected

# NEW (returns plain boolean)
def is_imu_connected():
    if imu_device is None:
        return False
    # Convert to bool to avoid _DeprecatedIsConnectedReturn serialization issues
    return bool(imu_device.is_open and imu_device.is_connected)
```

The `bool()` conversion ensures we always return a JSON-serializable boolean value.

---

### **4. IMU Data Not Being Properly Downsampled**
**Problem:**
The original implementation used **nearest-neighbor matching** instead of proper downsampling. For each video frame (30Hz), it just picked the closest IMU sample by timestamp, discarding 70-75% of IMU data.

**Impact:**
- ❌ Wasted IMU data (sampling at 50-128Hz but only using 30 samples/sec)
- ❌ Noisy features (single sample doesn't represent time window)
- ❌ Doesn't match training methodology (model trained on averaged data)

**Root Cause:**
The training code (`hybridmodel.cpp`) properly downsamples IMU from 128Hz to 30Hz by **averaging all samples within each time window**, but the inference code was just picking the nearest sample.

**Solution:**
Added proper `downsample_imu_to_pose_rate()` function that:
1. Calculates time window for each video frame (e.g., 0.0167s to 0.0500s for frame at 0.0333s)
2. Collects ALL IMU samples within that window
3. Averages them to get one representative value per frame

```python
def downsample_imu_to_pose_rate(imu_data_list, pose_timestamps):
    """Downsample IMU data to match pose frame rate by averaging"""
    # For each pose timestamp
    for pose_ts in pose_timestamps:
        # Define time window (centered on pose timestamp)
        window_start = pose_ts - pose_dt / 2
        window_end = pose_ts + pose_dt / 2
        
        # Collect ALL IMU samples in this window
        window_samples = [sample for sample in imu_data if window_start <= sample.ts < window_end]
        
        # Average them (proper downsampling)
        avg_gyro = np.mean(window_samples, axis=0)
```

**Benefits:**
- ✅ Uses 100% of IMU data (was using ~25%)
- ✅ Reduces sensor noise through averaging
- ✅ Matches training methodology exactly
- ✅ More stable and robust features

**Example:**
- Old: IMU at 100Hz → Pick 30 samples/sec → Discard 70 samples/sec
- New: IMU at 100Hz → Average 3-4 samples per frame → Use all 100 samples/sec

---

## Files Modified
- `tfapp.py` - Fixed threading import, model input handling, IMU connection status serialization, and IMU downsampling

## References
- Model architecture: `hybridmodel.cpp` lines 208-238
- IMU features: `['GYR ML [deg/s]', 'GYR AP [deg/s]', 'GYR SI [deg/s]']`
- Pose features: Lower body keypoints [13, 14, 15, 16] (knees and ankles)
- Bleak library: `BleakClient.is_connected` returns deprecated object type

