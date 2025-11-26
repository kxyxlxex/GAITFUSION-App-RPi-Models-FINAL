#!/bin/bash

# Pi Fog Setup Script
# This script installs only the minimal required dependencies for the Raspberry Pi

set -e  # Exit on error

echo "=========================================="
echo "Pi Fog - Minimal Setup Script"
echo "=========================================="
echo ""

# Check if running on Raspberry Pi
if [ ! -f /proc/device-tree/model ] || ! grep -q "Raspberry Pi" /proc/device-tree/model 2>/dev/null; then
    echo "Warning: This script is designed for Raspberry Pi. Continuing anyway..."
    echo ""
fi

# Update package list
echo "Step 1: Updating package list..."
sudo apt-get update

# Install system dependencies (only what's not in base OS)
echo ""
echo "Step 2: Installing system dependencies..."
echo "  - python3-pip and python3-venv"
sudo apt-get install -y python3-pip python3-venv
echo "  - libcamera (system-level dependency required for picamera2)"
echo "  - python3-dev and libcap-dev (build dependencies for compatibility)"
sudo apt-get install -y python3-libcamera python3-kms++ python3-dev libcap-dev

# Check if picamera2 is available via apt (recommended on newer Raspberry Pi OS)
if apt-cache show python3-picamera2 &>/dev/null; then
    echo "  - python3-picamera2 (via apt)"
    sudo apt-get install -y python3-picamera2
else
    echo "  - Note: picamera2 will be installed via pip (requires libcamera from above)"
fi

# Upgrade system packages to ensure latest versions (fixes camera compatibility issues)
echo ""
echo "Step 2b: Upgrading camera-related system packages..."
echo "  - Upgrading python3-libcamera and python3-picamera2 (if installed via apt)"
sudo apt-get upgrade -y python3-libcamera python3-kms++ || true
if apt-cache show python3-picamera2 &>/dev/null; then
    sudo apt-get upgrade -y python3-picamera2 || true
fi

# Create virtual environment
echo ""
echo "Step 3: Creating virtual environment..."
if [ -d "venv" ]; then
    echo "  - Virtual environment already exists, removing old one..."
    rm -rf venv
fi
echo "  - Creating venv with --system-site-packages (required for libcamera access)"
python3 -m venv --system-site-packages venv

# Activate virtual environment
echo ""
echo "Step 4: Activating virtual environment and installing Python packages..."
source venv/bin/activate

# Install Python dependencies from requirements.txt
echo "  - Installing Python packages from requirements.txt"
pip install --upgrade pip
pip install -r requirements.txt

# Upgrade picamera2 to latest version (fixes camera compatibility issues)
echo "  - Upgrading picamera2 to latest version"
pip install --upgrade picamera2

# Note: Both tflite-runtime and tensorflow are installed:
#   - tflite-runtime: optimized for Raspberry Pi ARM, used by app.py
#   - tensorflow: full framework with Keras support, used by tfapp.py
# TensorFlow installation may take several minutes on Raspberry Pi

# Note: picamera2 from pip will use the system-installed libcamera
# If picamera2 was installed via apt above, pip upgrade will update it anyway

# Deactivate virtual environment (for script completion)
deactivate

# Create output directory
echo ""
echo "Step 5: Creating output directory..."
mkdir -p output
chmod 755 output

echo ""
echo "=========================================="
echo "Setup completed successfully!"
echo "=========================================="
echo ""
echo "To run the application:"
echo "  source venv/bin/activate"
echo "  python3 app.py      # For TFLite model (.tflite)"
echo "  python3 tfapp.py    # For TensorFlow Keras model (.h5)"
echo ""
echo "The web interface will be available at:"
echo "  http://localhost:5000"
echo "  or"
echo "  http://<your-pi-ip>:5000"
echo ""

