# Broken Pipe Connection Fixes for tfapp.py

## Problem
The "broken pipe" error was occurring during MediaPipe processing operations, causing the connection between your computer and the Raspberry Pi to fail during long-running operations.

## Root Causes

1. **Long-running MediaPipe operations**: Processing video frames with MediaPipe can take several minutes, and without proper timeout handling, connections would close
2. **Streaming video feed**: The `/video_feed` endpoint streams JPEG frames continuously, and client disconnects weren't handled gracefully
3. **Default Flask timeouts**: Flask's default request timeout (30 seconds) was too short for processing operations
4. **No error handling**: BrokenPipeError, ConnectionResetError, and ConnectionAbortedError weren't caught
5. **Infrequent status updates**: Status updates weren't sent frequently enough during long operations, causing the connection to appear idle and timeout
6. **No heartbeat mechanism**: No active keep-alive signals were sent to prevent connection timeouts

## Fixes Applied

### 1. Extended Timeouts and Flask Configuration
- Set `WSGIRequestHandler.timeout = 300` (5 minutes) for long operations
- Added `MAX_CONTENT_LENGTH = 500MB` to handle large file transfers
- Disabled auto-reloader to prevent double initialization issues

### 2. Video Streaming Error Handling
- Added try-except blocks in `generate_frames()` to catch connection errors
- Added JPEG quality parameter (85%) to reduce bandwidth
- Added proper error handling in `/video_feed` route
- Added HTTP headers: `Cache-Control`, `Connection: close` to prevent hanging connections

### 3. Status Endpoint Protection
- Added error handling to `/status` endpoint
- Added error handling to `/api/imu-data` endpoint
- Returns 499 status code (Client Closed Request) for broken connections

### 4. MediaPipe Processing Improvements
- Added periodic status updates (every 2 seconds) during video processing
- Added KeyboardInterrupt handling for graceful shutdown
- Improved error handling with try-finally blocks
- Added proper cleanup of MediaPipe resources

### 5. Global Error Handlers
- Added Flask error handlers for:
  - `BrokenPipeError`
  - `ConnectionResetError`
  - `ConnectionAbortedError`
- All return 499 status code and log the error

### 6. Graceful Shutdown
- Added signal handlers for SIGINT and SIGTERM
- Proper cleanup of camera and IMU resources on shutdown
- KeyboardInterrupt handling in main loop

### 7. **Frequent Status Updates (NEW - CRITICAL FIX!)**
- **MediaPipe processing**: Status now updates every 0.5 seconds (instead of every 30 frames)
- **Inference processing**: Status updates every 0.5 seconds with ETA calculation
- **Timestamp tracking**: All status responses include timestamp for heartbeat verification
- This ensures the client's 1-second polling ALWAYS gets fresh data, keeping the connection alive

### 8. **Active Heartbeat Mechanism (NEW - CRITICAL FIX!)**
- Added dedicated `/heartbeat` endpoint for lightweight keep-alive pings
- Client sends heartbeat every 2 seconds during recording/processing
- Heartbeat includes connection monitoring and warning system
- Server sends `Keep-Alive` headers: `timeout=300, max=1000`
- This actively prevents connection timeouts by sending continuous signals

### 9. **Keep-Alive Headers (NEW)**
- All frequently-accessed endpoints now include HTTP keep-alive headers:
  - `/status`: Keep-alive with 300s timeout
  - `/api/imu-data`: Keep-alive with 300s timeout  
  - `/heartbeat`: Lightweight keep-alive endpoint
- Headers: `Connection: keep-alive`, `Keep-Alive: timeout=300, max=1000`
- Cache control headers prevent stale data

## Testing the Fixes

1. **Start the server on Pi:**
   ```bash
   cd ~/pi-fog
   source venv/bin/activate
   python tfapp.py
   ```

2. **Test from your computer:**
   - Open browser to `http://pi.local:5000`
   - Open browser console (F12) to monitor heartbeat activity
   - Start a recording session
   - Let it record for 30+ seconds
   - Stop the recording
   - **Monitor the Pi console** - you should see:
     - "Extracting poses: X/Y frames (XX%) @ YY.Y fps" - updates every 5 seconds
     - "Running FoG inference (X/Y windows, ETA: Zs)" - updates during inference
     - No broken pipe errors!
   - **Monitor browser console** - you should see:
     - Heartbeat pings every 2 seconds during recording/processing
     - Status polling every 1 second with fresh timestamps
     - No connection errors

3. **Test video feed:**
   - Refresh the page multiple times while video is streaming
   - Should see: "Client disconnected from video feed" in console (not an error!)

4. **Test heartbeat mechanism:**
   - Start a recording session
   - Open browser Network tab (F12 → Network)
   - Filter by "heartbeat"
   - You should see `/heartbeat` requests every 2 seconds
   - Each response should have `Connection: keep-alive` header

## Expected Behavior Now

### Normal Operation:
- Long-running MediaPipe operations complete without connection errors
- **Status updates every 0.5 seconds** during processing (visible in browser)
- **Heartbeat pings every 2 seconds** keep connection alive
- Client disconnects are logged but don't crash the server
- Processing updates show real-time progress with FPS and ETA

### When Client Disconnects:
- Console shows: "Client disconnected from video feed: [error details]"
- Or: "Broken pipe error caught: [error details]"
- Server continues running normally
- Other clients unaffected

### Connection Monitoring:
- Browser console shows heartbeat activity every 2 seconds
- If heartbeat fails for >10 seconds, browser shows warning (connection unstable)
- Status endpoint returns fresh timestamp with every response
- Network tab shows keep-alive headers on all status endpoints

## Additional Recommendations

### 1. Use Production WSGI Server (Optional)
For more robust production deployment, consider using Gunicorn instead of Flask's development server:

```bash
pip install gunicorn
gunicorn --bind 0.0.0.0:5000 --workers 4 --timeout 600 tfapp:app
```

### 2. Add Nginx Reverse Proxy (Optional)
For better connection handling and timeout management:

```nginx
# /etc/nginx/sites-available/pi-fog
server {
    listen 80;
    server_name pi.local;
    
    client_max_body_size 500M;
    proxy_read_timeout 600s;
    proxy_connect_timeout 600s;
    proxy_send_timeout 600s;
    
    location / {
        proxy_pass http://127.0.0.1:5000;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_cache_bypass $http_upgrade;
    }
    
    location /video_feed {
        proxy_pass http://127.0.0.1:5000/video_feed;
        proxy_buffering off;
        proxy_cache off;
    }
}
```

### 3. Monitor Network Connection
If issues persist, check network stability:

```bash
# On your computer
ping -c 100 pi.local

# Check for packet loss - should be 0%
```

### 4. Reduce MediaPipe Processing Load
If processing is too slow, you can:
- Lower camera resolution (already at 640x480)
- Skip frames during processing (process every 2nd frame)
- Use model_complexity=0 instead of 1 (faster but less accurate)

Example to process every 2nd frame:

```python
frame_idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    frame_idx += 1
    if frame_idx % 2 != 0:  # Skip odd frames
        continue
    
    # Process frame...
```

## Troubleshooting

### Still Getting Broken Pipe?
1. Check Pi's system load: `htop` (should not be maxed out)
2. Check available memory: `free -h` (should have >100MB free)
3. Check network: `ping pi.local` (should have <10ms latency, 0% packet loss)
4. Check Pi logs: `sudo journalctl -u pi-fog.service -f`

### MediaPipe Too Slow?
- Try model_complexity=0 (in `get_pose_estimator()`)
- Process fewer frames (skip every other frame)
- Lower video resolution to 320x240

### Video Feed Laggy?
- Current setting: 15 FPS with JPEG quality 85%
- Can increase sleep time in `generate_frames()` for lower FPS
- Can reduce JPEG quality (currently 85, can go to 70-80)

## How It Works - Connection Keep-Alive Flow

```
Client (Browser)                    Server (Pi)
     |                                   |
     |--- /start_session ------->        |
     |<-- 200 OK -------------------     |
     |                                   |
     |--- /heartbeat (every 2s) --->     |  [Recording video]
     |<-- keep-alive: 300s ----------    |
     |--- /status (every 1s) ------->    |
     |<-- processing_status ---------    |
     |                                   |
     |--- /stop_session ----------->     |
     |<-- 200 OK -------------------     |
     |                                   |
     |--- /heartbeat (every 2s) --->     |  [Processing MediaPipe]
     |<-- keep-alive: 300s ----------    |  Status updates every 0.5s
     |--- /status (every 1s) ------->    |
     |<-- "Extracting poses: 245/800"    |
     |                                   |
     |--- /heartbeat (every 2s) --->     |  [Running Inference]
     |<-- keep-alive: 300s ----------    |  Status updates every 0.5s
     |--- /status (every 1s) ------->    |
     |<-- "Running FoG (3/8, ETA:15s)"   |
     |                                   |
     |--- /status ------------------>    |
     |<-- "Complete!" ---------------    |
     | [Stop heartbeat - idle]           |
```

**Key Points:**
- Client sends **heartbeat every 2 seconds** during active operations
- Status updates **every 0.5 seconds** on the server side
- Client polls status **every 1 second** to display progress
- Connection stays alive with HTTP keep-alive headers
- If connection drops, heartbeat detection warns user within 10 seconds

## Files Modified
- `tfapp.py` - Main Flask application with heartbeat, keep-alive, and frequent status updates
- `templates/index.html` - Added heartbeat mechanism and connection monitoring

## Summary
The broken pipe errors should now be resolved through:
1. ✅ Extended timeouts for long operations
2. ✅ Graceful error handling for connection issues
3. ✅ **Frequent status updates (every 0.5s)** during MediaPipe and inference
4. ✅ **Active heartbeat mechanism (every 2s)** to keep connection alive
5. ✅ **HTTP keep-alive headers** on all status endpoints
6. ✅ Global error handlers for network issues
7. ✅ Better cleanup and shutdown handling
8. ✅ Connection monitoring and warnings in browser

**The key improvement**: Instead of just waiting for long operations to complete, we now actively send signals (status updates + heartbeats) to prevent the connection from timing out. This is the proper solution!

