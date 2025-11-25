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
echo "  - python3-pip (if not already installed)"
sudo apt-get install -y python3-pip

# Check if picamera2 is available via apt (recommended on newer Raspberry Pi OS)
if apt-cache show python3-picamera2 &>/dev/null; then
    echo "  - python3-picamera2 (via apt)"
    sudo apt-get install -y python3-picamera2
else
    echo "  - Note: picamera2 will be installed via pip"
fi

# Install Python dependencies
echo ""
echo "Step 3: Installing Python packages..."
echo "  - Flask (web framework)"
pip3 install --user Flask==3.0.0

echo "  - opencv-python (computer vision)"
pip3 install --user opencv-python==4.8.1.78

echo "  - numpy (numerical computing)"
pip3 install --user numpy==1.24.3

echo "  - mediapipe (pose estimation)"
pip3 install --user mediapipe==0.10.8

# Install picamera2 via pip if not installed via apt
if ! python3 -c "import picamera2" 2>/dev/null; then
    echo "  - picamera2 (camera interface)"
    pip3 install --user picamera2==0.3.12
fi

# Create output directory
echo ""
echo "Step 4: Creating output directory..."
mkdir -p output
chmod 755 output

echo ""
echo "=========================================="
echo "Setup completed successfully!"
echo "=========================================="
echo ""
echo "To run the application:"
echo "  python3 app.py"
echo ""
echo "The web interface will be available at:"
echo "  http://localhost:5000"
echo "  or"
echo "  http://<your-pi-ip>:5000"
echo ""

