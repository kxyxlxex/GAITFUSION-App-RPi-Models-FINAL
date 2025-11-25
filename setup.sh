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
sudo apt-get install -y python3-pip python3-venv

# Create virtual environment
echo ""
echo "Step 3: Creating virtual environment..."
if [ -d "venv" ]; then
    echo "  - Virtual environment already exists, removing old one..."
    rm -rf venv
fi
python3 -m venv venv

# Activate virtual environment
echo ""
echo "Step 4: Activating virtual environment and installing Python packages..."
source venv/bin/activate

# Install Python dependencies from requirements.txt
pip install --upgrade pip
pip install -r requirements.txt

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
echo "  python3 app.py"
echo ""
echo "Or use the start_server.sh script:"
echo "  ./start_server.sh"
echo ""
echo "The web interface will be available at:"
echo "  http://localhost:5000"
echo "  or"
echo "  http://<your-pi-ip>:5000"
echo ""

