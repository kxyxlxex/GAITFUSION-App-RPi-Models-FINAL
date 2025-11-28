# IMU =================== plots the previous hybrid roc onto its own for comparison
# Reproducability settings!
# stored ROC in IMUROCDATA
import glob, os, re, json
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score,
    precision_recall_curve, average_precision_score, accuracy_score, roc_curve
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

# ═══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
IMU_DIR    = '/kaggle/input/fog-video-imu-data/IMU/IMU'
PRED_DIR   = '/kaggle/input/fog-video-imu-data/CentralBBoxPersonOnlyViTPoseLandmarks/CentralBBoxPersonOnlyViTPoseLandmarks'
LABEL_COL  = 'Freezing event [flag]'
WIN_SEC    = 10
IMU_HZ     = 128  # IMU sampling rate (same as hybrid/video-only)
POSE_RATE  = 30   # Target downsampled rate to match pose model
WIN_SIZE_IMU = WIN_SEC * IMU_HZ        # 1280 samples at 128Hz
WIN_SIZE_POSE = WIN_SEC * POSE_RATE  # 300 samples at 30Hz
WINDOW_PTS = WIN_SEC * POSE_RATE     # 300 samples at 30Hz (downsampled)
FEATS_IMU  = ['GYR ML [deg/s]', 'GYR AP [deg/s]', 'GYR SI [deg/s]']

# Model Config
DEFAULT_THRESHOLD = 0.5  # Default threshold, will be optimized per fold
USE_OPTIMAL_THRESHOLD_FOR_TRAINING = True  # Whether to use optimal threshold for training metrics

# Blacklists
TRAINING_BLACKLIST = []  # Subjects completely excluded from dataset
LOSO_BLACKLIST = [22, 26, 28, 17, 35, 13, 10, 12, 25, 34, 24, 29, 4, 5]  # Subjects skipped during LOSO

print("═══ FoG Detection with IMU Gyroscope Features ═══")
print(f"Using {len(FEATS_IMU)} IMU features: {FEATS_IMU}")
print(f"Window size: {WINDOW_PTS} frames ({WIN_SEC}s @ {POSE_RATE}Hz downsampled from {IMU_HZ}Hz)")
print(f"IMU window size: {WIN_SIZE_IMU} samples ({WIN_SEC}s @ {IMU_HZ}Hz)")
print(f"Training blacklist: {TRAINING_BLACKLIST}")
print(f"LOSO blacklist: {LOSO_BLACKLIST}")
print(f"Threshold optimization: ENABLED (find optimal threshold per fold)")
print(f"Training metrics threshold: {'OPTIMAL' if USE_OPTIMAL_THRESHOLD_FOR_TRAINING else 'DEFAULT'}")

# ─── UTILITIES ───────────────────────────────────────────────────────────────────
def load_json_keypoints_with_bbox(json_path):
    """Load keypoints and extract bbox data from nested JSON format (same as hybrid/video-only)."""
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    frame_list = data["root"] if "root" in data else data if isinstance(data, list) else []
    keypoint_frames, bbox_frames = [], []
    
    # Use same keypoint indices as video-only (for consistency)
    LOWER_BODY_INDICES = [13, 14, 15, 16]  # left_knee, right_knee, left_ankle, right_ankle
    NUM_KEYPOINTS = len(LOWER_BODY_INDICES)
    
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

def downsample_imu(arr, target_length):
    """Downsample IMU data from 100Hz to 30Hz using averaging."""
    arr = np.asarray(arr)
    n = arr.shape[0]
    step = n / target_length
    
    if arr.ndim == 1:
        # For labels - use OR operation (any positive in window = positive)
        out = np.empty(target_length, dtype=int)
        for i in range(target_length):
            lo = int(i * step)
            hi = int((i + 1) * step) or (lo + 1)
            out[i] = int(arr[lo:hi].any())
    else:
        # For features - use mean averaging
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

# ─── MODEL BUILDER ───────────────────────────────────────────────────────────────
def build_fog_model():
    """Build FoG model with same architecture as pose model."""
    imu_input = Input(shape=(WINDOW_PTS, len(FEATS_IMU)), name='imu_features')
    x = Bidirectional(LSTM(64, return_sequences=True), name='bilstm_1')(imu_input)
    x = Dropout(0.2)(x)
    x = Bidirectional(LSTM(32, return_sequences=True), name='bilstm_2')(x)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu', name='dense_1')(x)
    x = Dropout(0.2)(x)
    output = Dense(1, activation='sigmoid', name='fog_probability')(x)
    
    model = Model(inputs=imu_input, outputs=output, name='FoG_IMU_Analysis')
    model.compile(
        optimizer=Adam(learning_rate=5e-4),  # Same as pose model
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
        missing_features = [f for f in FEATS_IMU if f not in df.columns]
        if missing_features:
            print(f"  ⚠ {name}: Missing features {missing_features}, skipping")
            continue
        
        # Calculate mean gyroscope values (calibration offset) from standing data
        gyro_data = df[FEATS_IMU].values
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
# DATA LOADING
# ═══════════════════════════════════════════════════════════════════════════════
print("\n═══ Loading Data ═══")
windows, labels, pats = [], [], []
valid_files_processed = files_with_errors = 0
skipped_no_pose = skipped_short_pose = skipped_no_features = 0
calibrated_files = uncalibrated_files = 0

for fp in glob.glob(os.path.join(IMU_DIR, '*')):
    name = os.path.basename(fp)
    if not valid_filename(fp) or 'standing' in name.lower():
        continue

    # Skip subjects that are blacklisted from training
    subject = name.split('_')[0]
    if int(subject.replace('SUB', '')) in TRAINING_BLACKLIST:
        continue

    try:
        df = pd.read_csv(fp, sep='\t', encoding='latin1')
        if LABEL_COL not in df.columns:
            continue
        
        # Check for matching pose file (to ensure comparability with video-only)
        subject = name.split('_')[0]
        video_num = name.split('_')[1].replace('.txt', '')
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
        
        # Skip IMU files that don't have matching pose data (for comparability)
        if not json_files:
            skipped_no_pose += 1
            continue
        
        # Load pose data (same as hybrid/video-only for consistency)
        try:
            pose_data, bbox_data = load_json_keypoints_with_bbox(json_files[0])
        except Exception as pose_error:
            # If pose file can't be loaded, skip this IMU file (don't count as error)
            continue
        
        # Skip if pose data is too short (same check as video-only)
        if len(pose_data) < WIN_SIZE_POSE:
            skipped_short_pose += 1
            continue
        
        # Check if required IMU features exist
        missing_features = [f for f in FEATS_IMU if f not in df.columns]
        if missing_features:
            skipped_no_features += 1
            continue
        
        imu_raw = df[FEATS_IMU].values  # Raw gyroscope data (128Hz)
        lbl_raw = df[LABEL_COL].values  # Labels (128Hz)
        subj = name.split('_')[0]
        
        # Apply calibration if available for this subject
        if subj in calibration_offsets:
            imu_raw = imu_raw - calibration_offsets[subj]  # Subtract offset
            calibrated_files += 1
        else:
            uncalibrated_files += 1

        # Create sliding windows (same as video-only approach)
        n_samples = len(imu_raw)
        n_windows = (n_samples - WIN_SIZE_IMU) // WIN_SIZE_IMU + 1
        
        for w in range(n_windows):
            start = w * WIN_SIZE_IMU
            end = (w + 1) * WIN_SIZE_IMU
            
            if end > len(imu_raw):
                break
                
            # Check if corresponding pose data exists for this window (same as video-only)
            pose_start = int(start * POSE_RATE / IMU_HZ)  # Convert IMU frame to pose frame
            pose_end = int(end * POSE_RATE / IMU_HZ)
            
            if pose_end > len(pose_data):
                break  # Skip this window if pose data is too short (same as video-only)
            
            win_raw = imu_raw[start:end]      # 1280 samples at 128Hz
            lbl_win = lbl_raw[start:end]      # 1280 labels at 128Hz
                
            # Downsample from 128Hz to 30Hz to match pose model temporal resolution
            windows.append(downsample_imu(win_raw, WINDOW_PTS))  # 1280→300 samples
            labels.append(downsample_imu(lbl_win, WINDOW_PTS))   # 1280→300 labels
            pats.append(subj)
            
        valid_files_processed += 1
        
    except Exception as e:
        files_with_errors += 1
        continue

print(f"Valid files processed: {valid_files_processed}, Files with errors: {files_with_errors}")
print(f"Skipped - no pose file: {skipped_no_pose}, Skipped - short pose: {skipped_short_pose}, Skipped - missing features: {skipped_no_features}")
print(f"Calibration applied: {calibrated_files} files, Uncalibrated: {uncalibrated_files} files")
print(f"Total windows created: {len(windows)}")

if len(windows) == 0:
    print("❌ ERROR: No data windows were created!")
    exit(1)

X = np.stack(windows)            # (N, 300, 3) - downsampled gyroscope data
Y = np.stack(labels)             # (N, 300) - downsampled labels
P = np.array(pats)               # (N,) - subject IDs

print(f"IMU features: {X.shape}, Labels: {Y.shape}")
print(f"Subjects: {sorted(np.unique(P))}")
print(f"Label distribution: {np.sum(Y)}/{Y.size} = {np.sum(Y)/Y.size:.1%} positive")

# ─── SCALE FEATURES ─────────────────────────────────────────────────────────────
print("\n═══ Preprocessing Data ═══")
ns, nt, nf = X.shape
scaler = StandardScaler()
X = scaler.fit_transform(X.reshape(-1, nf)).reshape(ns, nt, nf)

# Calculate gyroscope magnitude statistics
gyro_magnitude = np.sqrt(np.sum(X**2, axis=-1))
print(f"Gyroscope magnitude: Mean={np.mean(gyro_magnitude):.4f}, Std={np.std(gyro_magnitude):.4f}")

fog_frames = Y.astype(bool)
if np.sum(fog_frames) > 0 and np.sum(~fog_frames) > 0:
    fog_gyro, non_fog_gyro = gyro_magnitude[fog_frames], gyro_magnitude[~fog_frames]
    print(f"FoG gyroscope: {np.mean(fog_gyro):.4f}±{np.std(fog_gyro):.4f}")
    print(f"Non-FoG gyroscope: {np.mean(non_fog_gyro):.4f}±{np.std(non_fog_gyro):.4f}")
    print(f"FoG/Non-FoG ratio: {np.mean(fog_gyro)/np.mean(non_fog_gyro):.2f}")

# ═══════════════════════════════════════════════════════════════════════════════
# LEAVE-ONE-SUBJECT-OUT CROSS-VALIDATION
# ═══════════════════════════════════════════════════════════════════════════════
print("\n═══ Leave-One-Subject-Out Cross-Validation ═══")

logo = LeaveOneGroupOut()
metrics = {'f1': [], 'precision': [], 'recall': [], 'specificity': [], 'auroc': [], 'ap': [], 'accuracy': []}
plt.figure(figsize=(12, 8))

# Store all ROC curves for averaging
all_fpr_curves = []
all_tpr_curves = []

total_folds = skipped_folds = processed_folds = 0

for fold, (train_idx, test_idx) in enumerate(logo.split(X, Y, groups=P), 1):
    total_folds += 1
    test_subject = P[test_idx][0]
    
    # Split data - train on ALL other subjects, test on one
    X_train, X_test = X[train_idx], X[test_idx]
    Y_train, Y_test = Y[train_idx], Y[test_idx]
    
    # Skip specific subjects that have issues (LOSO blacklist - skip entirely)
    subject_number = int(test_subject.replace('SUB', ''))
    if subject_number in LOSO_BLACKLIST:
        skipped_folds += 1
        print(f"\n── Fold {subject_number:02d}: Testing on {test_subject} [SKIPPED] ──")
        print(f"  → Reason: Subject {subject_number} is in LOSO blacklist")
        continue
    
    # Check class balance
    train_y_flat, test_y_flat = Y_train.ravel().astype(int), Y_test.ravel().astype(int)
    train_has_both = len(np.unique(train_y_flat)) > 1
    test_has_both = len(np.unique(test_y_flat)) > 1
    
    if not train_has_both or not test_has_both:
        skipped_folds += 1
        print(f"\n── Fold {fold:02d}: Testing on {test_subject} [SKIPPED] ──")
        print(f"  → Reason: {'Training' if not train_has_both else 'Test'} set has only one class")
        continue
    
    processed_folds += 1
    print(f"\n── Fold {subject_number:02d}: Testing on {test_subject} ──")
    
    # Calculate sample weights for class balance (same as pose model)
    pos_count, neg_count = np.sum(train_y_flat), len(train_y_flat) - np.sum(train_y_flat)
    total_count = len(train_y_flat)
    weight_for_0, weight_for_1 = total_count / (2.0 * neg_count), total_count / (2.0 * pos_count)
    
    sample_weights = np.ones_like(Y_train, dtype=float)
    sample_weights[Y_train == 0] = weight_for_0
    sample_weights[Y_train == 1] = weight_for_1
    
    print(f"  → Training on {len(np.unique(P[train_idx]))} subjects, testing on 1 subject")
    print(f"  → Training balance: {pos_count}/{total_count} = {pos_count/total_count:.3f} positive")
    print(f"  → Test balance: {np.sum(test_y_flat)}/{len(test_y_flat)} = {np.sum(test_y_flat)/len(test_y_flat):.3f} positive")
    
    # Build and train model
    model = build_fog_model()
    Y_train_model, Y_test_model = Y_train[..., None], Y_test[..., None]

    # Train with same parameters as pose model
    history = model.fit(
        X_train, Y_train_model,
        epochs=10,  # Same as pose model
        batch_size=16,  # Same as pose model
        sample_weight=sample_weights,
        shuffle=False,  # Disable shuffling for reproducibility (LOSO already handles train/test split)
        callbacks=[
            ReduceLROnPlateau('loss', patience=2, factor=0.5, verbose=0)  # Same as pose model
        ],
        verbose=0
    )
    
    print(f"  → Trained for {len(history.history['loss'])} epochs")
    
    # Training metrics and threshold optimization
    train_predictions_prob = model.predict(X_train, verbose=0).ravel()
    train_y_true = Y_train.ravel().astype(int)
    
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
    
    print(f"  → Training: F1={train_f1:.3f}, Prec={train_precision:.3f}, Rec={train_recall:.3f}, Spec={train_specificity:.3f}, AUC={train_auroc:.3f}")
    print(f"  → Optimal threshold: {optimal_threshold:.3f} (F1={optimal_train_f1:.3f})")
    if not USE_OPTIMAL_THRESHOLD_FOR_TRAINING:
        print(f"  → Note: Training metrics used DEFAULT threshold ({DEFAULT_THRESHOLD}), not optimal")
    
    # Test predictions using optimal threshold from training
    predictions_prob = model.predict(X_test, verbose=0).ravel()
    y_true = Y_test.ravel().astype(int)
    predictions_binary = (predictions_prob > optimal_threshold).astype(int)
    
    # Calculate metrics (same as pose model)
    f1 = f1_score(y_true, predictions_binary, zero_division=0)
    precision = precision_score(y_true, predictions_binary, zero_division=0)
    recall = recall_score(y_true, predictions_binary, zero_division=0)
    
    tn = np.sum((y_true == 0) & (predictions_binary == 0))
    fp = np.sum((y_true == 0) & (predictions_binary == 1))
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 1.0
    
    auroc = roc_auc_score(y_true, predictions_prob)
    ap = average_precision_score(y_true, predictions_prob)
    accuracy = accuracy_score(y_true, predictions_binary)
    
    # Store ROC curve for averaging
    fpr, tpr, _ = roc_curve(y_true, predictions_prob)
    all_fpr_curves.append(fpr)
    all_tpr_curves.append(tpr)
    
    print(f"  → Results: F1={f1:.3f}, Prec={precision:.3f}, Rec={recall:.3f}, Spec={specificity:.3f}")
    print(f"            AUROC={auroc:.3f}, AP={ap:.3f}, Acc={accuracy:.3f}")
    
    # Store metrics
    for metric_name, value in zip(['f1', 'precision', 'recall', 'specificity', 'auroc', 'ap', 'accuracy'],
                                  [f1, precision, recall, specificity, auroc, ap, accuracy]):
        metrics[metric_name].append(value)

# ═══════════════════════════════════════════════════════════════════════════════
# RESULTS
# ═══════════════════════════════════════════════════════════════════════════════
print(f"\n═══ Cross-Validation Summary ═══")
print(f"Total folds: {total_folds}, Processed: {processed_folds}, Skipped: {skipped_folds}")
print(f"Threshold optimization: ENABLED (optimal threshold per fold)")
print(f"Training metrics threshold: {'OPTIMAL' if USE_OPTIMAL_THRESHOLD_FOR_TRAINING else 'DEFAULT'}")

if processed_folds > 0:
    # Create detailed results table
    print(f"\n{'='*120}")
    print(f"{'Fold':<4} {'Subject':<8} {'Pos%':<6} {'F1':<6} {'Prec':<6} {'Rec':<6} {'Spec':<6} {'AUC':<6} {'AP':<6} {'Acc':<6} {'Thresh':<7}")
    print(f"{'='*120}")
    
    # Store results for custom averaging
    fold_results = []
    fold_idx = 0  # Track the actual fold index in metrics
    
    for fold, (train_idx, test_idx) in enumerate(logo.split(X, Y, groups=P), 1):
        test_subject = P[test_idx][0]
        subject_number = int(test_subject.replace('SUB', ''))
        
        if subject_number in LOSO_BLACKLIST:
            continue
            
        # Get test data for this fold
        Y_test = Y[test_idx]
        test_y_flat = Y_test.ravel().astype(int)
        pos_percentage = (np.sum(test_y_flat) / len(test_y_flat)) * 100
        
        # Get corresponding metrics
        fold_metrics = {
            'f1': metrics['f1'][fold_idx] if fold_idx < len(metrics['f1']) else 0,
            'precision': metrics['precision'][fold_idx] if fold_idx < len(metrics['precision']) else 0,
            'recall': metrics['recall'][fold_idx] if fold_idx < len(metrics['recall']) else 0,
            'specificity': metrics['specificity'][fold_idx] if fold_idx < len(metrics['specificity']) else 0,
            'auroc': metrics['auroc'][fold_idx] if fold_idx < len(metrics['auroc']) else 0,
            'ap': metrics['ap'][fold_idx] if fold_idx < len(metrics['ap']) else 0,
            'accuracy': metrics['accuracy'][fold_idx] if fold_idx < len(metrics['accuracy']) else 0
        }
        
        # Store results for averaging
        fold_results.append({
            'subject': subject_number,
            'pos_percentage': pos_percentage,
            'metrics': fold_metrics
        })
        
        # Print row
        print(f"{fold:3d}  {test_subject:<8} {pos_percentage:5.1f}% {fold_metrics['f1']:5.3f} {fold_metrics['precision']:5.3f} "
              f"{fold_metrics['recall']:5.3f} {fold_metrics['specificity']:5.3f} {fold_metrics['auroc']:5.3f} "
              f"{fold_metrics['ap']:5.3f} {fold_metrics['accuracy']:5.3f}")
        
        fold_idx += 1
    
    print(f"{'='*120}")
    
    # Custom averaging logic
    print(f"\n═══ Custom Averaging Results ═══")
    print(f"Excluding F1, Precision, Recall for subjects with <5% FoG")
    
    # Separate subjects by FoG percentage
    low_fog_subjects = [r for r in fold_results if r['pos_percentage'] < 5.0]
    normal_fog_subjects = [r for r in fold_results if r['pos_percentage'] >= 5.0]
    
    print(f"Subjects with <5% FoG: {len(low_fog_subjects)}")
    print(f"Subjects with ≥5% FoG: {len(normal_fog_subjects)}")
    
    if low_fog_subjects:
        print(f"Low FoG subjects: {[r['subject'] for r in low_fog_subjects]}")
    
    # Calculate averages
    all_subjects = fold_results
    normal_subjects = normal_fog_subjects
    
    # Metrics that should be averaged across ALL subjects
    all_metrics = ['specificity', 'auroc', 'ap', 'accuracy']
    all_avg = {}
    for metric in all_metrics:
        values = [r['metrics'][metric] for r in all_subjects]
        all_avg[metric] = np.mean(values)
        all_avg[f'{metric}_std'] = np.std(values)
    
    # Metrics that should only be averaged across subjects with ≥5% FoG
    pos_metrics = ['f1', 'precision', 'recall']
    pos_avg = {}
    if normal_subjects:
        for metric in pos_metrics:
            values = [r['metrics'][metric] for r in normal_subjects]
            pos_avg[metric] = np.mean(values)
            pos_avg[f'{metric}_std'] = np.std(values)
    else:
        for metric in pos_metrics:
            pos_avg[metric] = 0.0
            pos_avg[f'{metric}_std'] = 0.0
    
    # Print results
    print(f"\n{'Metric':<12} {'Mean':<8} {'Std':<8} {'Notes':<20}")
    print(f"{'-'*50}")
    
    # Positive class metrics (only from normal subjects)
    for metric in pos_metrics:
        mean_val = pos_avg[metric]
        std_val = pos_avg[f'{metric}_std']
        notes = f"n={len(normal_subjects)}" if normal_subjects else "no valid subjects"
        print(f"{metric.upper():<12} {mean_val:7.3f} {std_val:7.3f} {notes:<20}")
    
    # All subjects metrics
    for metric in all_metrics:
        mean_val = all_avg[metric]
        std_val = all_avg[f'{metric}_std']
        notes = f"n={len(all_subjects)}"
        print(f"{metric.upper():<12} {mean_val:7.3f} {std_val:7.3f} {notes:<20}")
    
    # Overall summary
    print(f"\n{'='*50}")
    print(f"SUMMARY:")
    print(f"  Total subjects: {len(all_subjects)}")
    print(f"  Subjects with <5% FoG: {len(low_fog_subjects)}")
    print(f"  Subjects with ≥5% FoG: {len(normal_subjects)}")
    print(f"  F1/Prec/Rec calculated from: {len(normal_subjects)} subjects")
    print(f"  Other metrics calculated from: {len(all_subjects)} subjects")

    # Compute average ROC curve
    if len(all_fpr_curves) > 0:
        # Common FPR values for interpolation (0 to 1)
        mean_fpr = np.linspace(0, 1, 100)
        mean_tprs = []
        
        for fpr, tpr in zip(all_fpr_curves, all_tpr_curves):
            # Interpolate TPR at common FPR values
            mean_tprs.append(np.interp(mean_fpr, fpr, tpr))
        
        # Average TPR across all curves
        mean_tpr = np.mean(mean_tprs, axis=0)
        mean_auroc = np.mean(metrics['auroc']) if len(metrics['auroc']) > 0 else 0.0
        
        # Store ROC data for comparison with other models (e.g., video-only)
        IMUROCDATA = {
            'fpr': mean_fpr,
            'tpr': mean_tpr,
            'auroc': mean_auroc,
            'label': 'IMU-only'
        }
        
        # Plot IMU-only average ROC curve
        plt.plot(mean_fpr, mean_tpr, label=f'IMU-only (AUC={mean_auroc:.3f})', 
                 linewidth=2.5, color='red')
    
    # Plot hybrid model ROC curve if available from previous cell
    if 'HYBRIDROCDATA' in globals():
        hybrid_data = HYBRIDROCDATA
        plt.plot(hybrid_data['fpr'], hybrid_data['tpr'], 
                label=f"Hybrid (AUC={hybrid_data['auroc']:.3f})", 
                linewidth=2.5, color='blue')
    
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Average ROC Curves: Hybrid vs IMU-only Models (LOSO CV)', fontsize=14, fontweight='bold')
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', alpha=0.5, linewidth=1)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.xlim([0, 1])
    plt.ylim([0, 1])
    plt.tight_layout()
    plt.show()
else:
    print("❌ No valid folds processed!")