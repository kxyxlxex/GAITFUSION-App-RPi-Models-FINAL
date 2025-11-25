# Setup Instructions

## Quick Setup

Run the automated setup script:

```bash
chmod +x setup.sh
./setup.sh
```

The script will:
- Update your package list
- Install system dependencies (pip, picamera2 if available)
- Install only the minimal Python packages needed
- Create the output directory

## Manual Setup

If you prefer to set up manually:

### 1. System Dependencies

```bash
sudo apt-get update
sudo apt-get install -y python3-pip python3-picamera2
```

### 2. Python Dependencies

```bash
pip3 install --user Flask==3.0.0 opencv-python==4.8.1.78 numpy==1.24.3 mediapipe==0.10.8
```

If `picamera2` wasn't installed via apt:
```bash
pip3 install --user picamera2==0.3.12
```

### 3. Create Output Directory

```bash
mkdir -p output
```

## Running the Application

```bash
python3 app.py
```

Access the web interface at `http://localhost:5000` or `http://<your-pi-ip>:5000`

## Troubleshooting

### If MediaPipe fails to install on ARM:
```bash
pip3 install --user mediapipe --no-deps
pip3 install --user opencv-python-headless numpy absl-py attrs protobuf
```

### If camera is not detected:
```bash
sudo raspi-config
# Interface Options > Camera > Enable
```

