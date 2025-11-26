# Video-only FoG Detection Model - Train on first LOSO fold and save model

import os, re, glob, json
import random
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    average_precision_score, accuracy_score
)
import tensorflow as tf
from tensorflow.keras.layers import Input, Bidirectional, LSTM, Dropout, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.metrics import Precision, Recall, AUC
from tensorflow.keras.optimizers import Adam

# ═══════════════════════════════════════════════════════════════════════════════
# REPRODUCIBILITY SETTINGS
# ═══════════════════════════════════════════════════════════════════════════════
RANDOM_SEED = 42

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

# Disable CUDNN for LSTM to force standard ops (required for TFLite conversion)
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
# Force LSTM to use standard implementation instead of CUDNN
os.environ['TF_ENABLE_CUDNN_RNN'] = '0'

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
# Paths
IMU_DIR = '/kaggle/input/fog-video-imu-data/IMU/IMU'
PRED_DIR = '/kaggle/input/fog-video-imu-data/CentralBBoxPersonOnlyViTPoseLandmarks/CentralBBoxPersonOnlyViTPoseLandmarks'
LABEL_COL = 'Freezing event [flag]'

# IMU Config (for timing alignment)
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

# Blacklists
TRAINING_BLACKLIST = []  # Subjects completely excluded from dataset
LOSO_BLACKLIST = []  # Subjects skipped during LOSO

# LOSO Configuration
TEST_SUBJECT_NUMBER = 34  # Subject number to use as test set (all others will be training)
# Set to None to use the first valid subject

print("═══ FoG Detection with Video-only (Pose) Model ═══")
print(f"Using {NUM_KEYPOINTS} pose keypoints")
print(f"Window size: {WINDOW_PTS} frames ({WIN_SEC}s @ {POSE_RATE}Hz)")
print(f"Smoothing: {'ENABLED' if ENABLE_SMOOTHING else 'DISABLED'}" +
      (f" (window={SMOOTHING_WINDOW})" if ENABLE_SMOOTHING else ""))
print(f"Confidence scores: {'INCLUDED' if PASS_CONFIDENCE_SCORES else 'EXCLUDED'} in pose features")
print(f"Training blacklist: {TRAINING_BLACKLIST}")
print(f"LOSO blacklist: {LOSO_BLACKLIST}")
print(f"Test subject: SUB{TEST_SUBJECT_NUMBER:02d}" if TEST_SUBJECT_NUMBER else "Test subject: First valid subject")
print(f"Threshold optimization: ENABLED (find optimal threshold per fold)")
print(f"Training metrics threshold: {'OPTIMAL' if USE_OPTIMAL_THRESHOLD_FOR_TRAINING else 'DEFAULT'}")

# ═══════════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════════
def downsample_imu(arr, target_length):
    """Downsample IMU data using averaging."""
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
                # Extract bbox: format is [x_min, y_min, x_max, y_max]
                if isinstance(bbox, list) and len(bbox) > 0:
                    if isinstance(bbox[0], list) and len(bbox[0]) == 4:
                        # bbox is [[x_min, y_min, x_max, y_max]]
                        x_min, y_min, x_max, y_max = bbox[0]
                    elif len(bbox) == 4:
                        # bbox is [x_min, y_min, x_max, y_max]
                        x_min, y_min, x_max, y_max = bbox
                    else:
                        x_min, y_min, x_max, y_max = 0, 0, 1, 1
                else:
                    x_min, y_min, x_max, y_max = 0, 0, 1, 1
                
                # Convert to [x, y, width, height] format for normalization
                bbox_values = [x_min, y_min, x_max - x_min, y_max - y_min]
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

def build_video_model():
    """Build video-only model using pose features."""
    # Use unroll=True to force standard LSTM ops (compatible with TFLite)
    # This prevents CUDNN ops that can't be converted to TFLite
    pose_input = Input(shape=(WINDOW_PTS, NUM_KEYPOINTS * (3 if PASS_CONFIDENCE_SCORES else 2)), name='pose_input')
    pose_branch = Bidirectional(LSTM(32, return_sequences=True, unroll=True), name='pose_bilstm1')(pose_input)
    pose_branch = Dropout(0.2)(pose_branch)
    pose_branch = Bidirectional(LSTM(16, return_sequences=True, unroll=True), name='pose_bilstm2')(pose_branch)
    pose_branch = Dropout(0.2)(pose_branch)
    
    x = Dense(32, activation='relu', name='dense1')(pose_branch)
    x = Dropout(0.2)(x)
    output = Dense(1, activation='sigmoid', name='fog_probability')(x)
    
    model = Model(inputs=pose_input, outputs=output, name='FoG_Video_Model')
    model.compile(
        optimizer=Adam(learning_rate=5e-4),
        loss='binary_crossentropy',
        metrics=[Precision(name='precision'), Recall(name='recall'), AUC(name='auc')]
    )
    return model

# ═══════════════════════════════════════════════════════════════════════════════
# DATA LOADING AND PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n═══ Loading and Processing Data ═══")

# Initialize containers for all data
all_pose_windows, all_labels, all_subjects = [], [], []
valid_files_processed = files_with_errors = 0

# Process each IMU file (for labels and timing)
for imu_file in glob.glob(os.path.join(IMU_DIR, '*')):
    basename = os.path.basename(imu_file)
    if not valid_filename(imu_file) or 'standing' in basename.lower():
        continue
        
    subject, video_num = basename.split('_')[0], basename.split('_')[1].replace('.txt', '')
    
    # Skip subjects that are blacklisted from training
    if int(subject.replace('SUB', '')) in TRAINING_BLACKLIST:
        continue
    
    try:
        # Load IMU data (for labels and timing)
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
            
        # Process IMU data for timing and labels
        imu_raw = df[IMU_FEATURES].values
        labels_raw = df[LABEL_COL].values
        
        # Create sliding windows for IMU data (same as hybrid model)
        n_samples = len(imu_raw)
        n_windows = (n_samples - WIN_SIZE_IMU) // WIN_SIZE_IMU + 1
        
        for w in range(n_windows):
            start = w * WIN_SIZE_IMU
            end = (w + 1) * WIN_SIZE_IMU
            
            if end > len(imu_raw):
                break
                
            # Process labels (same as hybrid model)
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
            all_pose_windows.append(pose_window)
            all_labels.append(labels_downsampled)
            all_subjects.append(subject)
            
        valid_files_processed += 1
        
    except Exception as e:
        files_with_errors += 1
        continue

print(f"Valid files processed: {valid_files_processed}, Files with errors: {files_with_errors}")
print(f"Total windows created: {len(all_pose_windows)}")

if len(all_pose_windows) == 0:
    print("❌ ERROR: No data windows were created!")
    exit(1)

# Convert to numpy arrays
X_pose = np.stack(all_pose_windows)
Y = np.stack(all_labels)
P = np.array(all_subjects)

# Process pose features (same as hybrid model)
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

print(f"Pose features shape: {X_pose_features.shape}")
print(f"Labels shape: {Y.shape}")
print(f"Subjects: {sorted(np.unique(P))}")
print(f"Label distribution: {np.sum(Y)}/{Y.size} = {np.sum(Y)/Y.size:.1%} positive")

# ═══════════════════════════════════════════════════════════════════════════════
# LEAVE-ONE-SUBJECT-OUT CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n═══ Leave-One-Subject-Out Cross-Validation ═══")

logo = LeaveOneGroupOut()
metrics = {'f1': [], 'precision': [], 'recall': [], 'specificity': [], 'auroc': [], 'ap': [], 'accuracy': []}

total_folds = skipped_folds = processed_folds = 0
final_model = None  # Store the final trained model

# Find and process the specified test subject (or first valid one)
target_subject = f"SUB{TEST_SUBJECT_NUMBER:02d}" if TEST_SUBJECT_NUMBER else None
found_target = False

for fold, (train_idx, test_idx) in enumerate(logo.split(X_pose_features, Y, groups=P), 1):
    total_folds += 1
    test_subject = P[test_idx][0]
    subject_number = int(test_subject.replace('SUB', ''))
    
    # Skip blacklisted subjects
    if subject_number in LOSO_BLACKLIST:
        skipped_folds += 1
        continue
    
    # If target subject is specified, skip until we find it
    if target_subject and test_subject != target_subject:
        continue
    
    # Found the target subject (or first valid one if no target specified)
    found_target = True
    processed_folds += 1
    
    # Split data
    X_pose_train, X_pose_test = X_pose_features[train_idx], X_pose_features[test_idx]
    Y_train, Y_test = Y[train_idx], Y[test_idx]
    
    print(f"\n── Fold {subject_number:02d}: Testing on {test_subject} ──")
    
    # Calculate sample weights for class balance
    train_y_flat = Y_train.ravel().astype(int)
    pos_count, neg_count = np.sum(train_y_flat), len(train_y_flat) - np.sum(train_y_flat)
    weight_for_0, weight_for_1 = len(train_y_flat) / (2.0 * neg_count), len(train_y_flat) / (2.0 * pos_count)
    sample_weights = np.where(Y_train == 0, weight_for_0, weight_for_1)
    
    print(f"  → Training on {len(np.unique(P[train_idx]))} subjects, testing on 1 subject")
    print(f"  → Training balance: {pos_count}/{len(train_y_flat)} = {pos_count/len(train_y_flat):.3f} positive")
    
    test_y_flat = Y_test.ravel().astype(int)
    print(f"  → Test balance: {np.sum(test_y_flat)}/{len(test_y_flat)} = {np.sum(test_y_flat)/len(test_y_flat):.3f} positive")
    
    # Build and train model
    model = build_video_model()
    Y_train_model, Y_test_model = Y_train[..., None], Y_test[..., None]
    
    history = model.fit(
        X_pose_train, Y_train_model,
        epochs=10,
        batch_size=16,
        sample_weight=sample_weights,
        shuffle=False,  # Disable shuffling for reproducibility (LOSO already handles train/test split)
        callbacks=[ReduceLROnPlateau('loss', patience=2, factor=0.5, verbose=0)],
        verbose=0
    )
    
    # Store the model after training the first fold
    final_model = model
    
    print(f"  → Trained for {len(history.history['loss'])} epochs")
    
    # Training metrics and threshold optimization
    train_predictions_prob = model.predict(X_pose_train, verbose=0).ravel()
    train_y_true = Y_train.ravel().astype(int)
    
    # Find optimal threshold on training data
    optimal_threshold, optimal_train_f1 = find_optimal_threshold(train_y_true, train_predictions_prob)
    
    training_threshold = optimal_threshold if USE_OPTIMAL_THRESHOLD_FOR_TRAINING else DEFAULT_THRESHOLD
    train_predictions_binary = (train_predictions_prob > training_threshold).astype(int)
    train_tn = np.sum((train_y_true == 0) & (train_predictions_binary == 0))
    train_fp = np.sum((train_y_true == 0) & (train_predictions_binary == 1))
    train_specificity = train_tn / (train_tn + train_fp) if (train_tn + train_fp) > 0 else 1.0
    
    train_f1 = f1_score(train_y_true, train_predictions_binary, zero_division=0)
    train_precision = precision_score(train_y_true, train_predictions_binary, zero_division=0)
    train_recall = recall_score(train_y_true, train_predictions_binary, zero_division=0)
    train_auroc = roc_auc_score(train_y_true, train_predictions_prob)
    
    print(f"  → Training: F1={train_f1:.3f}, Prec={train_precision:.3f}, Rec={train_recall:.3f}, Spec={train_specificity:.3f}, AUC={train_auroc:.3f}")
    print(f"  → Optimal threshold: {optimal_threshold:.3f} (F1={optimal_train_f1:.3f})")
    
    # Test predictions using optimal threshold from training
    predictions_prob = model.predict(X_pose_test, verbose=0).ravel()
    y_true = Y_test.ravel().astype(int)
    predictions_binary = (predictions_prob > optimal_threshold).astype(int)
    
    # Calculate metrics
    f1 = f1_score(y_true, predictions_binary, zero_division=0)
    precision = precision_score(y_true, predictions_binary, zero_division=0)
    recall = recall_score(y_true, predictions_binary, zero_division=0)
    
    tn, fp = np.sum((y_true == 0) & (predictions_binary == 0)), np.sum((y_true == 0) & (predictions_binary == 1))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 1.0
    
    # Calculate AUC and AP only if both classes are present
    unique_classes = len(np.unique(y_true))
    if unique_classes == 2:
        auroc = roc_auc_score(y_true, predictions_prob)
        ap = average_precision_score(y_true, predictions_prob)
    else:
        auroc = np.nan
        ap = np.nan
        print(f"  → Warning: Only one class in test set, skipping AUC/AP calculation")
    
    accuracy = accuracy_score(y_true, predictions_binary)
    
    print(f"  → Results: F1={f1:.3f}, Prec={precision:.3f}, Rec={recall:.3f}, Spec={specificity:.3f}")
    if not np.isnan(auroc):
        print(f"            AUROC={auroc:.3f}, AP={ap:.3f}, Acc={accuracy:.3f}")
    else:
        print(f"            AUROC=N/A, AP=N/A, Acc={accuracy:.3f}")
    
    # Store metrics
    for metric_name, value in zip(['f1', 'precision', 'recall', 'specificity', 'auroc', 'ap', 'accuracy'],
                                  [f1, precision, recall, specificity, auroc, ap, accuracy]):
        metrics[metric_name].append(value)
    
    # Process only the target fold, then break
    break

if not found_target and TEST_SUBJECT_NUMBER:
    print(f"\n❌ ERROR: Test subject SUB{TEST_SUBJECT_NUMBER:02d} not found or is blacklisted!")
    print(f"Available subjects: {sorted([int(s.replace('SUB', '')) for s in np.unique(P) if int(s.replace('SUB', '')) not in LOSO_BLACKLIST])}")
    exit(1)

# ═══════════════════════════════════════════════════════════════════════════════
# SAVE MODEL (FIXED VERSION)
# ═══════════════════════════════════════════════════════════════════════════════
if final_model is not None:
    print(f"\n═══ Saving Model ═══")
    # Save as standard Keras .h5 format (for general use)
    model_path = '/kaggle/working/fog_video_model.h5'
    final_model.save(model_path)
    print(f"✓ Model saved to: {model_path}")
    
    # Try to convert to TensorFlow Lite for Raspberry Pi (compatible with tflite-runtime 2.14.0)
    print("\nAttempting TensorFlow Lite conversion...")
    tflite_path = '/kaggle/working/fog_video_model.tflite'
    
    with tf.device('/CPU:0'):
        try:
            # Method: Use concrete function (most reliable for Bidirectional LSTM)
            print("  → Creating concrete function for conversion...")
            
            # Define concrete function with explicit input signature
            @tf.function(input_signature=[tf.TensorSpec(shape=[1, WINDOW_PTS, NUM_KEYPOINTS * 2], dtype=tf.float32)])
            def serving_fn(x):
                return final_model(x, training=False)
            
            # Get concrete function
            concrete_func = serving_fn.get_concrete_function()
            
            print("  → Converting to TensorFlow Lite...")
            converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete_func], final_model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            # Use only TFLITE_BUILTINS for compatibility with tflite-runtime 2.14.0
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
            
            tflite_model = converter.convert()
            with open(tflite_path, 'wb') as f:
                f.write(tflite_model)
            print(f"✓ TensorFlow Lite model saved to: {tflite_path}")
            
        except Exception as e1:
            print(f"⚠ Concrete function method failed: {e1}")
            print("\n  → Trying alternative: rebuild model and convert...")
            
            try:
                # Alternative: Save to .keras format, reload, then convert
                keras_path = '/kaggle/working/temp_model.keras'
                print("  → Saving model to .keras format...")
                final_model.save(keras_path)
                
                print("  → Reloading model...")
                reloaded_model = tf.keras.models.load_model(keras_path)
                
                # Warm up the model
                dummy_input = np.zeros((1, WINDOW_PTS, NUM_KEYPOINTS * 2), dtype=np.float32)
                _ = reloaded_model(dummy_input, training=False)
                
                print("  → Converting reloaded model...")
                converter = tf.lite.TFLiteConverter.from_keras_model(reloaded_model)
                converter.optimizations = [tf.lite.Optimize.DEFAULT]
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
                
                tflite_model = converter.convert()
                with open(tflite_path, 'wb') as f:
                    f.write(tflite_model)
                print(f"✓ TensorFlow Lite model saved to: {tflite_path}")
                
                # Cleanup
                import os
                if os.path.exists(keras_path):
                    os.remove(keras_path)
                    
            except Exception as e2:
                print(f"⚠ Alternative method also failed: {e2}")
                import traceback
                traceback.print_exc()
                print(f"\n  → Use .h5 model with full TensorFlow on Raspberry Pi")
    
    print(f"\n✓ Model can now be used for inference on mp_test files")
else:
    print("❌ No model was trained!")