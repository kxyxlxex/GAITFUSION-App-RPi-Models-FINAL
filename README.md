# Pi Fog - Raspberry Pi Camera with MediaPipe Pose Estimation

A web-based application for the Raspberry Pi that uses the Pi's camera module to capture video and perform real-time pose estimation using MediaPipe. The pose estimation data is saved to JSON files for later analysis.

## Features

- 🎥 Real-time video streaming from Raspberry Pi camera
- 🧍 Real-time pose estimation using MediaPipe
- 💾 Automatic saving of pose landmarks to JSON files
- 🌐 Web-based interface accessible from any device on the network
- 📊 Session management with start/stop controls
- 📈 Frame-by-frame pose landmark tracking

## Prerequisites

- Raspberry Pi (any model with camera support)
- Raspberry Pi Camera Module (v1, v2, or HQ)
- Python 3.7 or higher
- Raspbian OS (or compatible Linux distribution)

## Installation

### Quick Setup (Automated)

1. **Enable the camera on your Raspberry Pi:**
   ```bash
   sudo raspi-config
   # Navigate to Interface Options > Camera > Enable
   ```

2. **Run the automated setup script:**
   ```bash
   cd ~/pi-fog
   chmod +x setup.sh
   ./setup.sh
   ```

   This script installs only the minimal required dependencies that aren't already in Raspberry Pi OS.

### Manual Setup

See [SETUP.md](SETUP.md) for detailed manual installation instructions.

### Connecting to GitHub

- **To connect from your computer:** See [GITHUB_SETUP.md](GITHUB_SETUP.md) for step-by-step instructions.
- **To connect your Raspberry Pi to GitHub:** See [PI_GITHUB_SETUP.md](PI_GITHUB_SETUP.md) for detailed Pi-specific instructions.

## Usage

### Running the Web Server

The app runs as a local web server on your Raspberry Pi. You can start it in several ways:

**Simple start:**
```bash
python3 app.py
```

**Using the startup script:**
```bash
./start_server.sh
```

### Accessing the Web Interface

Once running, the server will be available at:
- **On the Pi itself:** `http://localhost:5000`
- **From other devices:** `http://<raspberry-pi-ip>:5000`
  - Find your Pi's IP with: `hostname -I`

### Using the Interface

- The video stream automatically shows the camera feed with pose landmarks overlay
- Click "Start Session" to begin recording pose estimation data
- Click "Stop Session" to save the recorded data to a JSON file
- Output files are saved in the `output/` directory

### Running as a Service (Auto-start on Boot)

To automatically start Pi Fog when your Raspberry Pi boots, see [RUNNING.md](RUNNING.md) for detailed instructions on setting up a systemd service.

## Output Format

The pose estimation data is saved as JSON files with the following structure:

```json
{
  "session_info": {
    "start_time": 1234567890.123,
    "end_time": 1234567895.456,
    "total_frames": 150
  },
  "pose_data": [
    {
      "timestamp": 1234567890.123,
      "landmarks": [
        {
          "x": 0.5,
          "y": 0.3,
          "z": -0.1,
          "visibility": 0.99
        },
        ...
      ]
    },
    ...
  ]
}
```

Each landmark entry contains:
- `x`, `y`, `z`: Normalized coordinates (0-1) relative to image dimensions
- `visibility`: Confidence score (0-1) for the landmark detection

MediaPipe provides 33 pose landmarks representing different body parts (nose, eyes, shoulders, elbows, wrists, hips, knees, ankles, etc.).

## File Structure

```
pi-fog/
├── app.py              # Main Flask application
├── templates/
│   └── index.html      # Web interface
├── output/             # Saved pose estimation data (created automatically)
├── setup.sh            # Automated setup script (minimal dependencies)
├── start_server.sh     # Convenience startup script
├── pi-fog.service      # Systemd service file (for auto-start)
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── SETUP.md            # Detailed setup instructions
├── RUNNING.md          # Detailed running instructions
└── GITHUB_SETUP.md     # GitHub connection guide
```

## Troubleshooting

### Camera not detected
- Ensure the camera is properly connected to the CSI port
- Verify camera is enabled in `raspi-config`
- Check camera with: `libcamera-hello` or `raspistill -t 1000 -o test.jpg`

### MediaPipe installation issues
- MediaPipe can be challenging to install on ARM. Try:
  ```bash
  pip install --upgrade pip
  pip install mediapipe --no-deps
  pip install opencv-python-headless numpy absl-py attrs protobuf
  ```

### Performance issues
- Lower the frame resolution in `app.py` (line 42)
- Adjust the frame rate delay in `video_capture_worker()` (line 139)
- Ensure adequate power supply to the Raspberry Pi

### Port already in use
- Change the port in `app.py` (line 253) from 5000 to another port
- Or stop the process using port 5000: `sudo lsof -ti:5000 | xargs kill`

## License

This project is provided as-is for educational and research purposes.

## References

- [MediaPipe Pose](https://google.github.io/mediapipe/solutions/pose)
- [Raspberry Pi Camera Documentation](https://www.raspberrypi.com/documentation/computers/camera_software.html)
- [Picamera2 Documentation](https://datasheets.raspberrypi.com/camera/picamera2-manual.pdf)
