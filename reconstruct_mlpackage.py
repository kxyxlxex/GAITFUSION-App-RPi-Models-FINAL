"""
Reconstructs fog_hybrid_model.mlpackage from individually downloaded files.

Expected files in the same directory as this script:
  - model.mlmodel
  - weight.bin
  - Manifest.json
"""

import os
import shutil

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
PKG_NAME   = "fog_hybrid_model.mlpackage"
PKG_DIR    = os.path.join(BASE_DIR, PKG_NAME)

# Internal layout required by CoreML
DATA_DIR    = os.path.join(PKG_DIR, "Data", "com.apple.CoreML")
WEIGHTS_DIR = os.path.join(DATA_DIR, "weights")

def build():
    if os.path.exists(PKG_DIR):
        print(f"Removing existing {PKG_NAME}...")
        shutil.rmtree(PKG_DIR)

    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    print(f"Created directory structure under {PKG_NAME}/")

    files = {
        "model.mlmodel": os.path.join(DATA_DIR,    "model.mlmodel"),
        "weight.bin":    os.path.join(WEIGHTS_DIR, "weight.bin"),
        "Manifest.json": os.path.join(PKG_DIR,     "Manifest.json"),
    }

    for src_name, dst_path in files.items():
        src_path = os.path.join(BASE_DIR, src_name)
        if not os.path.exists(src_path):
            print(f"  ✗ Missing: {src_name}  (expected at {src_path})")
            continue
        shutil.copy2(src_path, dst_path)
        size_kb = os.path.getsize(dst_path) / 1024
        print(f"  ✓ {src_name} → {os.path.relpath(dst_path, BASE_DIR)}  ({size_kb:.1f} KB)")

    print(f"\n✅ Package ready: {PKG_DIR}")
    print("   Drag fog_hybrid_model.mlpackage into your Xcode project to use it.")

if __name__ == "__main__":
    build()
