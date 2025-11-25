# Running Pi Fog as a Web Server

The Pi Fog app is a Flask web server that runs locally on your Raspberry Pi. Here are several ways to run it.

## Quick Start

### Option 1: Run directly
```bash
cd ~/pi-fog
python3 app.py
```

### Option 2: Use the startup script
```bash
cd ~/pi-fog
./start_server.sh
```

## Accessing the Web Interface

Once the server is running, you'll see:
```
Starting web server on http://0.0.0.0:5000
```

### On the Raspberry Pi:
- Open your browser and go to: `http://localhost:5000`

### From another device on your network:
1. Find your Pi's IP address:
   ```bash
   hostname -I
   ```
2. Open a browser on any device and go to: `http://<pi-ip-address>:5000`
   - Example: `http://192.168.1.100:5000`

## Running as a System Service (Auto-start on Boot)

To make Pi Fog start automatically when your Raspberry Pi boots:

### 1. Install the systemd service

First, edit `pi-fog.service` and update the paths if needed:
- `User=pi` - change to your username if different
- `WorkingDirectory=/home/pi/pi-fog` - update if your project is elsewhere
- `ExecStart=/usr/bin/python3 /home/pi/pi-fog/app.py` - update paths if needed

### 2. Copy and enable the service

```bash
# Copy the service file
sudo cp pi-fog.service /etc/systemd/system/

# Reload systemd
sudo systemctl daemon-reload

# Enable the service to start on boot
sudo systemctl enable pi-fog.service

# Start the service now (without rebooting)
sudo systemctl start pi-fog.service
```

### 3. Check service status

```bash
# Check if it's running
sudo systemctl status pi-fog.service

# View logs
sudo journalctl -u pi-fog.service -f

# Stop the service
sudo systemctl stop pi-fog.service

# Disable auto-start on boot
sudo systemctl disable pi-fog.service
```

## Stopping the Server

If running directly:
- Press `Ctrl+C` in the terminal

If running as a service:
```bash
sudo systemctl stop pi-fog.service
```

## Troubleshooting

### Port already in use
If port 5000 is already in use:
```bash
# Find what's using the port
sudo lsof -i :5000

# Kill the process (replace PID with actual process ID)
kill <PID>
```

Or change the port in `app.py` (line 249):
```python
app.run(host='0.0.0.0', port=8080, threaded=True, debug=False)  # Changed to port 8080
```

### Service won't start
Check the logs:
```bash
sudo journalctl -u pi-fog.service -n 50
```

Common issues:
- Paths in service file are incorrect
- Camera not enabled (run `sudo raspi-config`)
- Dependencies not installed (run `./setup.sh`)

### Can't access from another device
1. Check firewall: `sudo ufw status`
2. Make sure you're using the correct IP address
3. Ensure both devices are on the same network
4. Try accessing from the Pi itself first: `http://localhost:5000`

