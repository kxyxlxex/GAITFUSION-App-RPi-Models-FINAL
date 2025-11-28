# Quick Start - Testing the Heartbeat Fix

## Deploy to Pi

```bash
# On your Mac
scp tfapp.py kx@pi.local:~/pi-fog/
scp templates/index.html kx@pi.local:~/pi-fog/templates/

# SSH to Pi
ssh kx@pi.local

# Restart the service
cd ~/pi-fog
sudo systemctl restart pi-fog.service

# Or run manually for testing
source venv/bin/activate
python tfapp.py
```

## Test the Fix

### 1. Basic Test (1 minute)
```bash
# On your computer
# 1. Open browser to http://pi.local:5000
# 2. Press F12 to open DevTools
# 3. Click "Start Session"
# 4. Wait 10 seconds
# 5. Click "Stop Session"
# 6. Watch the processing status update in real-time
```

**Expected Results:**
- Browser console shows heartbeat pings every 2 seconds
- Status updates show progress with FPS
- No connection errors
- Processing completes successfully

### 2. Network Tab Test (2 minutes)
```bash
# 1. Open DevTools → Network tab
# 2. Start a session
# 3. Filter by "heartbeat"
# 4. You should see requests every 2 seconds
# 5. Click on a heartbeat request
# 6. Check Response Headers for:
#    - Connection: keep-alive
#    - Keep-Alive: timeout=300, max=1000
```

### 3. Long Operation Test (5-10 minutes)
```bash
# 1. Start a 60+ second recording session
# 2. Stop recording
# 3. Watch MediaPipe processing (takes 3-5 minutes)
# 4. Monitor browser console for:
#    - Continuous heartbeat pings
#    - No timeout warnings
#    - Status updates showing progress
# 5. Verify processing completes without errors
```

## What to Look For

### ✅ Good Signs
- Heartbeat requests every 2 seconds in Network tab
- Status updates show: "Extracting poses: X/Y (Z%) - A.B fps"
- Inference shows: "Running FoG inference (X/Y windows, ETA: Zs)"
- No broken pipe errors in Pi console
- No timeout errors in browser console

### ❌ Bad Signs (shouldn't happen now!)
- Heartbeat stops unexpectedly
- Status shows same value for >5 seconds
- Console shows "Connection may be unstable"
- Pi console shows "Broken pipe error"
- Request times out after 30 seconds

## Monitoring Commands

### On Pi (SSH)
```bash
# Watch the application logs
sudo journalctl -u pi-fog.service -f

# Or if running manually
cd ~/pi-fog
source venv/bin/activate
python tfapp.py
# Watch for status updates in console
```

### In Browser Console (F12)
```javascript
// Check heartbeat status
console.log('Heartbeat active:', heartbeatInterval !== null);

// Check last heartbeat time
console.log('Last beat:', new Date(lastHeartbeatTime));

// Seconds since last heartbeat
console.log('Since last beat:', (Date.now() - lastHeartbeatTime) / 1000, 'seconds');
```

## Troubleshooting

### If connection still breaks:
1. Check network: `ping -c 100 pi.local` (should be 0% packet loss)
2. Check Pi load: `htop` (should not be maxed)
3. Check Pi memory: `free -h` (should have >100MB free)
4. Verify keep-alive headers in Network tab
5. Check Pi console for actual errors

### If heartbeat not starting:
```javascript
// In browser console, manually start it
startHeartbeat();
```

### If status not updating:
- Check Pi console - status should update every 5 seconds there
- Verify `/status` endpoint returns different timestamps
- Check Network tab - should see status requests every 1s

## Performance Notes

- **Heartbeat overhead**: ~0.6 KB/minute (negligible)
- **Status updates**: Internal only, no network overhead
- **Keep-alive**: Standard HTTP feature, no overhead
- **Total impact**: <0.1% CPU, <1 KB/min bandwidth

## Success Criteria

After implementing these fixes, you should be able to:
1. ✅ Run 5+ minute MediaPipe operations without connection drops
2. ✅ See real-time progress updates (fps, percentage, ETA)
3. ✅ Refresh page during processing and resume monitoring
4. ✅ Get warnings if connection becomes unstable
5. ✅ Complete full recording → processing → inference pipeline reliably

## Before vs After

### Before
```
Start recording → Stop → [Black box processing for 5 minutes] → Done (or timeout!)
```

### After
```
Start recording → Stop → 
  "Extracting poses: 45/800 (6%) - 2.5 fps" → 
  "Extracting poses: 150/800 (19%) - 2.8 fps" →
  "Running FoG inference (2/8 windows, ETA: 45s)" →
  "Complete!" ✅
```

With **continuous heartbeat** keeping connection alive! 🎉

