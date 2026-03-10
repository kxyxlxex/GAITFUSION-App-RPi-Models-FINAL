# Hybrid Model Converter - Train on ALL subjects EXCEPT Subject 34
# Saves model as CoreML package (.mlpackage)

import subprocess, sys
subprocess.run([sys.executable, '-m', 'pip', 'install', 'coremltools', 'tf2onnx', 'onnx', '-q'], check=True)

import os, re, glob, json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import coremltools as ct
import tf2onnx
import onnx
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    precision_recall_curve, average_precision_score, accuracy_score, roc_curve
)

import tensorflow as tf
from tensorflow.keras.layers import Input, Bidirectional, LSTM, Dropout, Dense, Concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.metrics import Precision, Recall, AUC
from tensorflow.keras.optimizers import Adam

print(f"TensorFlow version: {tf.__version__}")
print(f"Keras version (tf.keras): {tf.keras.__version__}")

# ═══════════════════════════════════════════════════════════════════════════════
# REPRODUCIBILITY SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
RANDOM_SEED = 43

# Set Python hash seed (must be set before importing other modules)
os.environ['PYTHONHASHSEED'] = str(RANDOM_SEED)

# Set all random seeds
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)

# Enable deterministic operations in TensorFlow (for GPU reproducibility)
try:
    tf.config.experimental.enable_op_determinism()
except:
    # Fallback for older TensorFlow versions
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
# Paths
IMU_DIR = '/kaggle/input/fog-video-imu-data/IMU/IMU'
PRED_DIR = '/kaggle/input/fog-video-imu-data/CentralBBoxPersonOnlyViTPoseLandmarks/CentralBBoxPersonOnlyViTPoseLandmarks'
LABEL_COL = 'Freezing event [flag]'

# IMU Config
IMU_HZ = 128
IMU_FEATURES = ['GYR ML [deg/s]', 'GYR AP [deg/s]', 'GYR SI [deg/s]']

# Pose Config
LOWER_BODY_INDICES = [13, 14, 15, 16]  # left_knee, right_knee, left_ankle, right_ankle
NUM_KEYPOINTS = len(LOWER_BODY_INDICES)

# Window Config
WIN_SEC = 10
POSE_RATE = 30
WIN_SIZE_IMU = WIN_SEC * IMU_HZ        # 1280 samples at 128Hz
WIN_SIZE_POSE = WIN_SEC * POSE_RATE     # 300 samples at 30Hz
WINDOW_PTS = WIN_SEC * POSE_RATE        # 300 samples at 30Hz (downsampled)

# Model Config
DEFAULT_THRESHOLD = 0.5  # Default threshold, will be optimized per fold
USE_OPTIMAL_THRESHOLD_FOR_TRAINING = True  # Whether to use optimal threshold for training metrics
ENABLE_SMOOTHING = True
SMOOTHING_WINDOW = 3
PASS_CONFIDENCE_SCORES = False

# Training Config - TRAIN ON ALL SUBJECTS EXCEPT SUBJECT 34
TRAINING_BLACKLIST = []  # No subjects excluded from dataset
TEST_SUBJECT = 34  # Subject 34 is held out for testing
MODEL_OUTPUT_PATH = 'fog_hybrid_model.mlpackage'

print("═══ FoG Hybrid Model Converter ═══")
print(f"Training Strategy: ALL subjects EXCEPT Subject {TEST_SUBJECT}")
print(f"Using {len(IMU_FEATURES)} IMU features and {NUM_KEYPOINTS} pose keypoints")
print(f"Window size: {WINDOW_PTS} frames ({WIN_SEC}s @ {POSE_RATE}Hz)")
print(f"Smoothing: {'ENABLED' if ENABLE_SMOOTHING else 'DISABLED'}" + 
      (f" (window={SMOOTHING_WINDOW})" if ENABLE_SMOOTHING else ""))
print(f"Confidence scores: {'INCLUDED' if PASS_CONFIDENCE_SCORES else 'EXCLUDED'} in pose features")
print(f"CoreML package: {MODEL_OUTPUT_PATH}")

# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def downsample_imu(arr, target_length):
    """Downsample IMU data from 128Hz to 30Hz using averaging."""
    arr = np.asarray(arr)
    n = arr.shape[0]
    step = n / target_length
    
    if arr.ndim == 1:
        out = np.empty(target_length, dtype=int)
        for i in range(target_length):
            lo = int(i * step)
            hi = int((i + 1) * step) or (lo + 1)
            out[i] = int(arr[lo:hi].any())
    else:
        nf = arr.shape[1]
        out = np.zeros((target_length, nf), dtype=float)
        for i in range(target_length):
            lo = int(i * step)
            hi = int((i + 1) * step) or (lo + 1)
            out[i] = arr[lo:hi].mean(axis=0)
    return out

def valid_filename(filepath):
    """Check if filename matches expected pattern SUB##_#.txt"""
    return re.match(r"SUB\d+_\d+\.txt$", os.path.basename(filepath))

def normalize_keypoints_to_bbox(keypoints, bboxes):
    """Normalize keypoint coordinates relative to bounding box."""
    samples, timesteps, _ = keypoints.shape
    keypoints_reshaped = keypoints.reshape(samples, timesteps, NUM_KEYPOINTS, 3)
    coords = keypoints_reshaped[:, :, :, :2]
    confidence = keypoints_reshaped[:, :, :, 2:3]
    
    bbox_x = bboxes[:, :, 0:1, None]
    bbox_y = bboxes[:, :, 1:2, None]
    bbox_w = bboxes[:, :, 2:3, None]
    bbox_h = bboxes[:, :, 3:4, None]
    
    norm_x = (coords[:, :, :, 0:1] - bbox_x) / (bbox_w + 1e-6)
    norm_y = (coords[:, :, :, 1:2] - bbox_y) / (bbox_h + 1e-6)
    
    normalized_coords = np.concatenate([norm_x, norm_y], axis=-1)
    
    if PASS_CONFIDENCE_SCORES:
        normalized_kp = np.concatenate([normalized_coords, confidence], axis=-1)
    else:
        normalized_kp = normalized_coords
    
    return normalized_kp.reshape(samples, timesteps, -1)

def smooth_keypoints(keypoints, window_size=3):
    """Apply moving average smoothing to keypoints."""
    padded = np.pad(keypoints, ((0,0), (window_size//2, window_size//2), (0,0)), mode='edge')
    smoothed = np.zeros_like(keypoints)
    for i in range(keypoints.shape[1]):
        smoothed[:, i, :] = np.mean(padded[:, i:i+window_size, :], axis=1)
    return smoothed

def calculate_motion_features(keypoints):
    """Calculate frame-to-frame motion differences."""
    differences = keypoints[:, 1:, :] - keypoints[:, :-1, :]
    first_frame = np.zeros_like(keypoints[:, 0:1, :])
    return np.concatenate([first_frame, differences], axis=1)

def load_json_keypoints_with_bbox(json_path):
    """Load keypoints and extract bbox data from nested JSON format."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    frame_list = data["root"] if "root" in data else data if isinstance(data, list) else []
    keypoint_frames, bbox_frames = [], []
    
    for frame_data in frame_list:
        if "instances" in frame_data and len(frame_data["instances"]) > 0:
            instance = frame_data["instances"][0]
            keypoints, keypoint_scores, bbox = instance["keypoints"], instance["keypoint_scores"], instance["bbox"]
            
            try:
                bbox_values = bbox[0] if isinstance(bbox, list) and len(bbox) > 0 and isinstance(bbox[0], list) and len(bbox[0]) == 4 else (bbox if len(bbox) == 4 else [0, 0, 1, 1])
            except:
                bbox_values = [0, 0, 1, 1]
            
            frame_kp = []
            for idx in LOWER_BODY_INDICES:
                if idx < len(keypoints) and isinstance(keypoints[idx], list) and len(keypoints[idx]) >= 2:
                    x, y = keypoints[idx][0], keypoints[idx][1]
                    score = keypoint_scores[idx] if idx < len(keypoint_scores) else 0.0
                    frame_kp.extend([x, y, score])
                else:
                    frame_kp.extend([0, 0, 0])
            
            keypoint_frames.append(frame_kp)
            bbox_frames.append(bbox_values)
        else:
            keypoint_frames.append([0] * (NUM_KEYPOINTS * 3))
            bbox_frames.append([0, 0, 1, 1])
    
    return np.array(keypoint_frames), np.array(bbox_frames)

def find_optimal_threshold(y_true, y_pred_proba):
    """Find the threshold that maximizes F1 score on training data."""
    thresholds = np.arange(0.1, 0.9, 0.05)
    best_f1 = 0
    best_threshold = DEFAULT_THRESHOLD
    
    for threshold in thresholds:
        y_pred_binary = (y_pred_proba > threshold).astype(int)
        f1 = f1_score(y_true, y_pred_binary, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, best_f1

def build_hybrid_model():
    """Build hybrid model combining IMU and pose features (same as tfapp.py expects)."""
    # IMU branch
    imu_input = Input(shape=(WINDOW_PTS, len(IMU_FEATURES)), name='imu_input')
    imu_branch = Bidirectional(LSTM(32, return_sequences=True), name='imu_bilstm1')(imu_input)
    imu_branch = Dropout(0.2)(imu_branch)
    imu_branch = Bidirectional(LSTM(16, return_sequences=True), name='imu_bilstm2')(imu_branch)
    imu_branch = Dropout(0.2)(imu_branch)
    
    # Pose branch
    pose_input = Input(shape=(WINDOW_PTS, NUM_KEYPOINTS * (3 if PASS_CONFIDENCE_SCORES else 2)), name='pose_input')
    pose_branch = Bidirectional(LSTM(32, return_sequences=True), name='pose_bilstm1')(pose_input)
    pose_branch = Dropout(0.2)(pose_branch)
    pose_branch = Bidirectional(LSTM(16, return_sequences=True), name='pose_bilstm2')(pose_branch)
    pose_branch = Dropout(0.2)(pose_branch)
    
    # Concatenate branches
    merged = Concatenate(axis=-1)([imu_branch, pose_branch])
    
    # Joint processing
    x = Dense(32, activation='relu', name='joint_dense1')(merged)
    x = Dropout(0.2)(x)
    output = Dense(1, activation='sigmoid', name='fog_probability')(x)
    
    model = Model(inputs=[imu_input, pose_input], outputs=output, name='FoG_Hybrid_Model')
    model.compile(
        optimizer=Adam(learning_rate=5e-4),
        loss='binary_crossentropy',
        metrics=[Precision(name='precision'), Recall(name='recall'), AUC(name='auc')]
    )
    return model

# ═══════════════════════════════════════════════════════════════════════════════
# GYROSCOPE CALIBRATION - Load standing files to calculate offsets
# ═══════════════════════════════════════════════════════════════════════════════
print("\n═══ Gyroscope Calibration ═══")
print("Loading standing files to calculate patient-specific calibration offsets...")

calibration_offsets = {}  # {subject_id: [ML_offset, AP_offset, SI_offset]}
standing_files_found = 0
standing_files_loaded = 0

# Scan for all standing files
for fp in glob.glob(os.path.join(IMU_DIR, '*')):
    name = os.path.basename(fp)
    if 'standing' not in name.lower():
        continue
    
    standing_files_found += 1
    
    # Extract subject ID (e.g., SUB01 from SUB01_standing.txt)
    subject = name.split('_')[0]
    
    try:
        # Read as tab-separated (txt format only)
        df = pd.read_csv(fp, sep='\t', encoding='latin1')
        
        # Check if required gyroscope features exist
        missing_features = [f for f in IMU_FEATURES if f not in df.columns]
        if missing_features:
            print(f"  ⚠ {name}: Missing features {missing_features}, skipping")
            continue
        
        # Calculate mean gyroscope values (calibration offset) from standing data
        gyro_data = df[IMU_FEATURES].values
        calibration_offset = np.mean(gyro_data, axis=0)
        
        calibration_offsets[subject] = calibration_offset
        standing_files_loaded += 1
        
        print(f"  ✓ {subject}: Calibration offsets = [{calibration_offset[0]:.4f}, {calibration_offset[1]:.4f}, {calibration_offset[2]:.4f}] deg/s")
        
    except Exception as e:
        print(f"  ✗ {name}: Error loading - {e}")
        continue

print(f"\nCalibration summary:")
print(f"  Standing files found: {standing_files_found}")
print(f"  Successfully loaded: {standing_files_loaded}")
print(f"  Subjects with calibration: {sorted(calibration_offsets.keys())}")

if standing_files_loaded == 0:
    print("  ⚠ WARNING: No calibration data loaded! Proceeding with uncalibrated data.")
else:
    print(f"  ✓ Calibration will be applied to {standing_files_loaded} subjects")

# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING AND PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n═══ Loading Data ═══")

# Initialize containers for all data
all_imu_windows, all_pose_windows, all_labels, all_subjects = [], [], [], []
valid_files_processed = files_with_errors = 0
calibrated_files = uncalibrated_files = 0

# Process each IMU file
for imu_file in glob.glob(os.path.join(IMU_DIR, '*')):
    basename = os.path.basename(imu_file)
    if not valid_filename(imu_file) or 'standing' in basename.lower():
        continue
        
    subject, video_num = basename.split('_')[0], basename.split('_')[1].replace('.txt', '')
    subject_number = int(subject.replace('SUB', ''))
    
    # Skip subjects that are blacklisted from training
    if subject_number in TRAINING_BLACKLIST:
        continue
    
    try:
        # Load IMU data
        df = pd.read_csv(imu_file, sep='\t', encoding='latin1')
        if LABEL_COL not in df.columns:
            continue
        
        # Find matching pose file
        json_patterns = [
            f"PDFE{subject.replace('SUB', '')}_{video_num}.json",
            f"{subject}_{video_num}.json",
            f"PDFE{subject.replace('SUB', '')}_0{video_num}.json" if len(video_num) == 1 else None
        ]
        json_files = []
        for pattern in [p for p in json_patterns if p is not None]:
            matches = glob.glob(os.path.join(PRED_DIR, pattern))
            if matches:
                json_files.extend(matches)
                break
        
        if not json_files:
            continue
            
        # Load pose data
        pose_data, bbox_data = load_json_keypoints_with_bbox(json_files[0])
        if len(pose_data) < WIN_SIZE_POSE:
            continue
            
        # Process IMU data
        imu_raw = df[IMU_FEATURES].values
        labels_raw = df[LABEL_COL].values
        
        # Apply calibration if available for this subject
        if subject in calibration_offsets:
            imu_raw = imu_raw - calibration_offsets[subject]  # Subtract offset
            calibrated_files += 1
        else:
            uncalibrated_files += 1
        
        # Create sliding windows for IMU data
        n_samples = len(imu_raw)
        n_windows = (n_samples - WIN_SIZE_IMU) // WIN_SIZE_IMU + 1
        
        for w in range(n_windows):
            start = w * WIN_SIZE_IMU
            end = (w + 1) * WIN_SIZE_IMU
            
            if end > len(imu_raw):
                break
                
            # Process IMU window
            imu_window = imu_raw[start:end]      # 1280 samples at 128Hz
            imu_downsampled = downsample_imu(imu_window, WINDOW_PTS)  # 1280→300 samples
            
            # Process labels
            label_window = labels_raw[start:end]  # 1280 labels at 128Hz
            labels_downsampled = downsample_imu(label_window, WINDOW_PTS)  # 1280→300 labels
            
            # For pose data, align with the IMU window timing
            pose_start = int(start * POSE_RATE / IMU_HZ)  # Convert IMU frame to pose frame
            pose_end = int(end * POSE_RATE / IMU_HZ)
            
            if pose_end > len(pose_data):
                break
                
            # Get pose window and ensure it's the right length
            pose_window = pose_data[pose_start:pose_end]
            if len(pose_window) < WINDOW_PTS:
                # Pad with zeros if needed
                padding_needed = WINDOW_PTS - len(pose_window)
                pose_window = np.vstack([pose_window, np.zeros((padding_needed, pose_window.shape[1]))])
            elif len(pose_window) > WINDOW_PTS:
                # Truncate if too long
                pose_window = pose_window[:WINDOW_PTS]
            
            # Store data
            all_imu_windows.append(imu_downsampled)
            all_pose_windows.append(pose_window)
            all_labels.append(labels_downsampled)
            all_subjects.append(subject)
            
        valid_files_processed += 1
        
    except Exception as e:
        files_with_errors += 1
        continue

print(f"Valid files processed: {valid_files_processed}, Files with errors: {files_with_errors}")
print(f"Calibration applied: {calibrated_files} files, Uncalibrated: {uncalibrated_files} files")
print(f"Total windows created: {len(all_imu_windows)}")

if len(all_imu_windows) == 0:
    print("❌ ERROR: No data windows were created!")
    exit(1)

# Convert to numpy arrays
X_imu = np.stack(all_imu_windows)
X_pose = np.stack(all_pose_windows)
Y = np.stack(all_labels)
P = np.array(all_subjects)

# Process pose features
if ENABLE_SMOOTHING:
    X_pose_processed = smooth_keypoints(X_pose, window_size=SMOOTHING_WINDOW)
else:
    X_pose_processed = X_pose

# Remove confidence scores if not needed
if not PASS_CONFIDENCE_SCORES:
    # Reshape from (samples, timesteps, 12) to (samples, timesteps, 4, 3)
    # Then take only x, y coordinates (first 2 of each 3)
    samples, timesteps, _ = X_pose_processed.shape
    X_pose_reshaped = X_pose_processed.reshape(samples, timesteps, NUM_KEYPOINTS, 3)
    X_pose_processed = X_pose_reshaped[:, :, :, :2].reshape(samples, timesteps, NUM_KEYPOINTS * 2)

# Use pose data directly without bounding box normalization
X_pose_features = calculate_motion_features(X_pose_processed)

print(f"IMU features shape: {X_imu.shape}")
print(f"Pose features shape: {X_pose_features.shape}")
print(f"Labels shape: {Y.shape}")
print(f"Subjects: {sorted(np.unique(P))}")
print(f"Label distribution: {np.sum(Y)}/{Y.size} = {np.sum(Y)/Y.size:.1%} positive")

# ═══════════════════════════════════════════════════════════════════════════════
# SPLIT DATA - TRAIN ON ALL EXCEPT SUBJECT 34
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n═══ Train/Test Split: Hold Out Subject {TEST_SUBJECT} ═══")

# Get subject numbers
subject_numbers = np.array([int(s.replace('SUB', '')) for s in P])

# Split into train (all subjects except TEST_SUBJECT) and test (TEST_SUBJECT only)
train_mask = subject_numbers != TEST_SUBJECT
test_mask = subject_numbers == TEST_SUBJECT

X_imu_train, X_imu_test = X_imu[train_mask], X_imu[test_mask]
X_pose_train, X_pose_test = X_pose_features[train_mask], X_pose_features[test_mask]
Y_train, Y_test = Y[train_mask], Y[test_mask]
P_train, P_test = P[train_mask], P[test_mask]

train_subjects = sorted(np.unique(P_train))
test_subjects = sorted(np.unique(P_test))

print(f"Training subjects ({len(train_subjects)}): {train_subjects}")
print(f"Test subject: {test_subjects}")
print(f"Training windows: {len(X_imu_train)}")
print(f"Test windows: {len(X_imu_test)}")

# Check class balance
train_y_flat = Y_train.ravel().astype(int)
test_y_flat = Y_test.ravel().astype(int)

train_pos = np.sum(train_y_flat)
train_total = len(train_y_flat)
test_pos = np.sum(test_y_flat)
test_total = len(test_y_flat)

print(f"Training balance: {train_pos}/{train_total} = {train_pos/train_total:.3f} positive")
print(f"Test balance: {test_pos}/{test_total} = {test_pos/test_total:.3f} positive")

# Calculate sample weights for class balance (SAME AS HYBRIDMODEL.CPP)
pos_count, neg_count = train_pos, train_total - train_pos
total_count = train_total
weight_for_0 = total_count / (2.0 * neg_count)
weight_for_1 = total_count / (2.0 * pos_count)

sample_weights = np.ones_like(Y_train, dtype=float)
sample_weights[Y_train == 0] = weight_for_0
sample_weights[Y_train == 1] = weight_for_1

print(f"Class weights: 0={weight_for_0:.3f}, 1={weight_for_1:.3f}")

# ═══════════════════════════════════════════════════════════════════════════════
# BUILD AND TRAIN MODEL (SAME AS HYBRIDMODEL.CPP)
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n═══ Building and Training Hybrid Model ═══")

model = build_hybrid_model()
Y_train_model, Y_test_model = Y_train[..., None], Y_test[..., None]

# Train with SAME parameters as hybridmodel.cpp: 12 epochs, no validation, only ReduceLROnPlateau
history = model.fit(
    [X_imu_train, X_pose_train], Y_train_model,
    epochs=12,
    batch_size=16,
    sample_weight=sample_weights,
    shuffle=False,  # Disable shuffling for reproducibility (LOSO already handles train/test split)
    callbacks=[ReduceLROnPlateau('loss', patience=2, factor=0.5, verbose=0)],
    verbose=0
)

print(f"✓ Training complete! Trained for {len(history.history['loss'])} epochs")

# ═══════════════════════════════════════════════════════════════════════════════
# EVALUATE MODEL (SAME AS HYBRIDMODEL.CPP)
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n═══ Evaluating Model ═══")

# Training metrics and threshold optimization
train_predictions_prob = model.predict([X_imu_train, X_pose_train], verbose=0).ravel()
train_y_true = train_y_flat

# Find optimal threshold on training data
optimal_threshold, optimal_train_f1 = find_optimal_threshold(train_y_true, train_predictions_prob)

# Use optimal or default threshold for training metrics based on config
training_threshold = optimal_threshold if USE_OPTIMAL_THRESHOLD_FOR_TRAINING else DEFAULT_THRESHOLD
train_predictions_binary = (train_predictions_prob > training_threshold).astype(int)

train_tn = np.sum((train_y_true == 0) & (train_predictions_binary == 0))
train_fp = np.sum((train_y_true == 0) & (train_predictions_binary == 1))
train_specificity = train_tn / (train_tn + train_fp) if (train_tn + train_fp) > 0 else 1.0

train_f1 = f1_score(train_y_true, train_predictions_binary, zero_division=0)
train_precision = precision_score(train_y_true, train_predictions_binary, zero_division=0)
train_recall = recall_score(train_y_true, train_predictions_binary, zero_division=0)
train_auroc = roc_auc_score(train_y_true, train_predictions_prob)

print(f"Training Metrics:")
print(f"  F1={train_f1:.3f}, Prec={train_precision:.3f}, Rec={train_recall:.3f}, Spec={train_specificity:.3f}, AUC={train_auroc:.3f}")
print(f"  Optimal threshold: {optimal_threshold:.3f} (F1={optimal_train_f1:.3f})")
if not USE_OPTIMAL_THRESHOLD_FOR_TRAINING:
    print(f"  Note: Training metrics used DEFAULT threshold ({DEFAULT_THRESHOLD}), not optimal")

# Test predictions using optimal threshold from training
predictions_prob = model.predict([X_imu_test, X_pose_test], verbose=0).ravel()
y_true = test_y_flat
predictions_binary = (predictions_prob > optimal_threshold).astype(int)

# Calculate metrics
test_f1 = f1_score(y_true, predictions_binary, zero_division=0)
test_precision = precision_score(y_true, predictions_binary, zero_division=0)
test_recall = recall_score(y_true, predictions_binary, zero_division=0)

tn = np.sum((y_true == 0) & (predictions_binary == 0))
fp = np.sum((y_true == 0) & (predictions_binary == 1))
test_specificity = tn / (tn + fp) if (tn + fp) > 0 else 1.0

test_auroc = roc_auc_score(y_true, predictions_prob)
test_ap = average_precision_score(y_true, predictions_prob)
test_accuracy = accuracy_score(y_true, predictions_binary)

print(f"Test Metrics (Subject {TEST_SUBJECT}):")
print(f"  F1={test_f1:.3f}, Prec={test_precision:.3f}, Rec={test_recall:.3f}, Spec={test_specificity:.3f}")
print(f"  AUROC={test_auroc:.3f}, AP={test_ap:.3f}, Acc={test_accuracy:.3f}")

# ═══════════════════════════════════════════════════════════════════════════════
# SAVE MODEL AS COREML PACKAGE
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n═══ Converting and Saving CoreML Model ═══")

# Save as h5 first to strip optimizer state, then reload clean for CoreML conversion
H5_PATH = 'fog_hybrid_temp.h5'
model.save(H5_PATH, save_format='h5')
print(f"✓ Keras model saved to {H5_PATH}")

clean_model = tf.keras.models.load_model(H5_PATH, compile=False)
print(f"✓ Clean model reloaded (no optimizer state)")

pose_feat_dim = NUM_KEYPOINTS * (3 if PASS_CONFIDENCE_SCORES else 2)
input_spec = (
    tf.TensorSpec(shape=(1, WINDOW_PTS, len(IMU_FEATURES)), dtype=tf.float32, name='imu_input'),
    tf.TensorSpec(shape=(1, WINDOW_PTS, pose_feat_dim),     dtype=tf.float32, name='pose_input'),
)

ONNX_PATH = 'fog_hybrid.onnx'
onnx_model, _ = tf2onnx.convert.from_keras(clean_model, input_signature=input_spec, opset=13)
onnx.save(onnx_model, ONNX_PATH)
print(f"✓ ONNX model saved to {ONNX_PATH}")

mlmodel = ct.convert(
    ONNX_PATH,
    inputs=[
        ct.TensorType(name='imu_input',  shape=(1, WINDOW_PTS, len(IMU_FEATURES))),
        ct.TensorType(name='pose_input', shape=(1, WINDOW_PTS, pose_feat_dim)),
    ],
    outputs=[ct.TensorType(name='fog_probability')],
    minimum_deployment_target=ct.target.iOS16,
)

mlmodel.save(MODEL_OUTPUT_PATH)
print(f"✓ CoreML model saved to {MODEL_OUTPUT_PATH}")

# Test inference with CoreML model (only works on macOS/Apple Silicon)
try:
    test_out = mlmodel.predict({
        'imu_input':  X_imu_test[:1].astype(np.float32),
        'pose_input': X_pose_test[:1].astype(np.float32),
    })
    print(f"✓ CoreML inference test passed! Output: {test_out}")
except Exception as e:
    print(f"⚠ CoreML inference skipped (requires macOS): {e}")

print("\n" + "="*70)
print("MODEL CONVERSION COMPLETE!")
print("="*70)
print(f"Model saved to: {MODEL_OUTPUT_PATH}")
print(f"Training subjects: {len(train_subjects)} (all except Subject {TEST_SUBJECT})")
print(f"Test subject: {TEST_SUBJECT}")
print(f"Optimal threshold: {optimal_threshold:.3f}")
print(f"\nTraining Metrics:")
print(f"  F1={train_f1:.3f}, Precision={train_precision:.3f}, Recall={train_recall:.3f}")
print(f"  Specificity={train_specificity:.3f}, AUC={train_auroc:.3f}")
print(f"\nTest Metrics (Subject {TEST_SUBJECT}):")
print(f"  F1={test_f1:.3f}, Precision={test_precision:.3f}, Recall={test_recall:.3f}")
print(f"  Specificity={test_specificity:.3f}, AUC={test_auroc:.3f}")
print("="*70)

