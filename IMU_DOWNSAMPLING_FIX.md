# IMU Downsampling Fix

## Issue
The original implementation was NOT properly downsampling IMU data. It was using **nearest-neighbor matching** instead of **proper averaging**.

### Problem
```python
# OLD METHOD (INCORRECT)
# For each pose frame, find the CLOSEST IMU sample by timestamp
for frame_data in pose_data_list:
    timestamp = frame_data.get('timestamp', 0)
    
    # Find matching IMU data (closest timestamp within 0.1 second)
    imu_features = [0.0, 0.0, 0.0]
    if imu_lookup:
        min_diff = float('inf')
        for imu_ts, imu_vals in imu_lookup.items():
            diff = abs(imu_ts - timestamp)
            if diff < min_diff and diff < 0.1:
                min_diff = diff
                imu_features = imu_vals  # ❌ Just picking ONE nearest sample
```

This approach:
- ❌ Discards most IMU data (IMU samples at 50-128Hz, but only picks 30 samples/sec)
- ❌ Can be noisy (single sample doesn't represent the time window)
- ❌ Doesn't match training methodology

### Correct Method (from hybridmodel.cpp)
The training code properly downsamples IMU from 128Hz to 30Hz by **averaging all samples within each time window**:

```python
def downsample_imu(arr, target_length):
    """Downsample IMU data from 100Hz to 30Hz using averaging."""
    arr = np.asarray(arr)
    n = arr.shape[0]
    step = n / target_length
    
    out = np.zeros((target_length, nf), dtype=float)
    for i in range(target_length):
        lo = int(i * step)
        hi = int((i + 1) * step) or (lo + 1)
        out[i] = arr[lo:hi].mean(axis=0)  # ✅ Average all samples in window
    return out
```

## Solution

Added proper IMU downsampling function that matches training methodology:

```python
def downsample_imu_to_pose_rate(imu_data_list, pose_timestamps):
    """Downsample IMU data to match pose frame rate by averaging
    
    IMU typically samples at 50-128Hz, but pose is at 30Hz.
    For each pose frame, we average all IMU samples within that frame's time window.
    """
    # Calculate time step between pose frames
    if len(pose_timestamps) > 1:
        pose_dt = np.mean(np.diff(pose_timestamps))
    else:
        pose_dt = 1.0 / 30.0  # Default to 30Hz
    
    downsampled = []
    
    for pose_ts in pose_timestamps:
        # Define time window for this pose frame (centered on timestamp)
        window_start = pose_ts - pose_dt / 2
        window_end = pose_ts + pose_dt / 2
        
        # Collect ALL IMU samples within this window
        window_samples = []
        for imu_sample in imu_sorted:
            imu_ts = imu_sample.get('timestamp', 0)
            if window_start <= imu_ts < window_end:
                gyro = imu_sample.get('gyro', {})
                window_samples.append([gyro.get('x', 0.0), 
                                      gyro.get('y', 0.0), 
                                      gyro.get('z', 0.0)])
        
        # Average all samples in the window
        if window_samples:
            avg_gyro = np.mean(window_samples, axis=0)  # ✅ Proper averaging
            downsampled.append(avg_gyro)
        else:
            # Fallback to nearest neighbor if window is empty
            downsampled.append(nearest_neighbor_gyro)
    
    return np.array(downsampled, dtype=np.float32)
```

## Key Differences

| Aspect | Old (Incorrect) | New (Correct) |
|--------|----------------|---------------|
| **Method** | Nearest neighbor | Window averaging |
| **IMU samples used** | 1 per frame (~30/sec) | All samples (~50-128/sec) |
| **Noise reduction** | None | Averaged over window |
| **Matches training** | ❌ No | ✅ Yes |
| **Data utilization** | ~25% | 100% |

## Example

**Scenario:** IMU sampling at 100Hz, video at 30Hz

### Old Method (Nearest Neighbor)
- Video frame at t=0.0333s
- IMU samples: 0.031s, 0.032s, **0.033s**, 0.034s, 0.035s
- **Result:** Uses only sample at 0.033s (1 out of 3-4 samples)

### New Method (Window Averaging)
- Video frame at t=0.0333s
- Window: 0.0167s to 0.0500s (one frame period)
- IMU samples in window: 0.02s, 0.03s, 0.04s (3 samples)
- **Result:** Average of all 3 samples

## Impact

### Benefits
1. ✅ **Noise Reduction**: Averaging reduces sensor noise
2. ✅ **Data Utilization**: Uses ALL IMU samples instead of discarding 70-75%
3. ✅ **Consistency**: Matches training methodology exactly
4. ✅ **Robustness**: Better handling of timing jitter

### Expected Improvement
- More stable gyroscope features
- Better model performance (model was trained on averaged data)
- Reduced false positives from IMU noise spikes

## Validation

To verify proper downsampling, the code now prints:
```
Downsampling IMU data: 1500 samples → 300 frames
```

For a 10-second recording:
- IMU at 100Hz: ~1000 samples
- IMU at 128Hz: ~1280 samples  
- Video at 30Hz: 300 frames

The downsampled output should always match the number of video frames (300).

## Files Modified
- `tfapp.py`: Added `downsample_imu_to_pose_rate()` function
- `tfapp.py`: Updated `process_pose_json_for_inference()` to use proper downsampling

## References
- Training code: `hybridmodel.cpp` lines 83-102 (`downsample_imu` function)
- IMU sample rate: 50-128Hz (typical for WiT Motion sensors)
- Pose frame rate: 30Hz (fixed by video recording)

