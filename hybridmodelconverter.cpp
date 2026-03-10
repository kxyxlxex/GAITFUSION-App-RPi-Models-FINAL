# ============================================================
# Install dependencies
# ============================================================

!pip install coremltools tf_keras -q

# ============================================================
# Imports
# ============================================================

import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

import tensorflow as tf
import tf_keras
import coremltools as ct
import numpy as np

print("TensorFlow version:", tf.__version__)
print("CoreMLTools version:", ct.__version__)

# ============================================================
# Path to your uploaded H5 model
# ============================================================

H5_PATH = "/kaggle/input/datasets/kandapanda/app-test-files/fog_hybrid_temp.h5"

# ============================================================
# Load the trained Keras model
# ============================================================

print("\nLoading model...")

model = tf_keras.models.load_model(H5_PATH, compile=False)

model.summary()

# ============================================================
# Model input dimensions
# (based on your hybrid architecture)
# ============================================================

WINDOW_PTS = 300
IMU_FEATURES = 3
POSE_FEATURES = 8

# ============================================================
# Convert Keras → CoreML
# ============================================================

print("\nSaving as TF SavedModel via tf_keras...")

SAVEDMODEL_PATH = "/kaggle/working/fog_hybrid_savedmodel"
model.save(SAVEDMODEL_PATH)
print(f"✓ SavedModel written to {SAVEDMODEL_PATH}")

print("\nConverting SavedModel → CoreML...")

mlmodel = ct.convert(
    SAVEDMODEL_PATH,
    source="tensorflow",
    inputs=[
        ct.TensorType(name="imu_input",  shape=(1, WINDOW_PTS, IMU_FEATURES)),
        ct.TensorType(name="pose_input", shape=(1, WINDOW_PTS, POSE_FEATURES)),
    ],
    minimum_deployment_target=ct.target.iOS16,
)

# ============================================================
# Save CoreML model
# ============================================================

OUTPUT_PATH = "/kaggle/working/fog_hybrid_model.mlpackage"

mlmodel.save(OUTPUT_PATH)

print("\n✅ CoreML model saved to:")
print(OUTPUT_PATH)

# ============================================================
# Optional: show model specification
# ============================================================

print("\nCoreML model inputs:")
for i in mlmodel.input_description:
    print("-", i)

print("\nCoreML model outputs (use these names in Swift):")
for o in mlmodel.output_description:
    print("-", o)

# ============================================================
# Optional test inference (only works on macOS usually)
# ============================================================

try:
    imu_test = np.random.rand(1,300,3).astype(np.float32)
    pose_test = np.random.rand(1,300,8).astype(np.float32)

    out = mlmodel.predict({
        "imu_input": imu_test,
        "pose_input": pose_test
    })

    print("\nInference test successful")
    print(out)

except Exception as e:
    print("\nCoreML inference skipped (normal on Kaggle)")
    print(e)