"""
IMU Handler for BWT901BLE5.0 using bleak directly
Handles Bluetooth Low Energy communication with WitMotion IMU devices
"""
import asyncio
import struct
import bleak
from typing import Optional, Callable, Dict, Any


class IMUDevice:
    """Handle BLE communication with BWT901BLE5.0 IMU device"""
    
    # BLE UUIDs for WitMotion devices
    SERVICE_UUID = "0000ffe5-0000-1000-8000-00805f9a34fb"
    READ_CHAR_UUID = "0000ffe4-0000-1000-8000-00805f9a34fb"
    WRITE_CHAR_UUID = "0000ffe9-0000-1000-8000-00805f9a34fb"
    
    def __init__(self, device_name: str, ble_device: bleak.BleakClient, callback: Callable[['IMUDevice'], None]):
        """
        Initialize IMU device handler
        
        Args:
            device_name: Custom name for the device
            ble_device: BleakClient or BleakScanner device
            callback: Callback function called when data is received
        """
        self.device_name = device_name
        self.ble_device = ble_device
        self.client: Optional[bleak.BleakClient] = None
        self.callback = callback
        self.is_open = False
        self.is_connected = False
        
        # Data storage
        self.device_data: Dict[str, Any] = {}
        self.temp_bytes = []
        
        # Characteristic handles
        self.read_characteristic = None
        self.write_characteristic = None
        
        # Background tasks
        self.read_task = None
        self._connection_task = None
        
    def get(self, key: str):
        """Get device data value by key"""
        return self.device_data.get(key)
    
    def set(self, key: str, value: Any):
        """Set device data value"""
        self.device_data[key] = value
    
    async def connect(self, max_retries=3):
        """Connect to the BLE device and start receiving data with retry logic"""
        device_address = getattr(self.ble_device, 'address', 'unknown')
        
        for attempt in range(max_retries):
            try:
                print(f"\n{'='*60}")
                print(f"Connection attempt {attempt + 1}/{max_retries} to {device_address}")
                print(f"{'='*60}")
                
                # Create client from device object with longer timeout
                self.client = bleak.BleakClient(self.ble_device, timeout=20.0)
                
                print("  → Initiating BLE connection...")
                await self.client.connect()
                
                if not self.client.is_connected:
                    raise ConnectionError("Client reports not connected after connect() call")
                
                self.is_connected = True
                print(f"  ✓ BLE connection established to {device_address}")
                
                # Discover services and characteristics
                print("  → Discovering GATT services and characteristics...")
                await self._discover_characteristics()
                print("  ✓ GATT characteristics discovered")
                
                # Start notifications
                if self.read_characteristic:
                    print("  → Starting BLE notifications...")
                    await self.client.start_notify(
                        self.read_characteristic.uuid,
                        self._on_data_received
                    )
                    print("  ✓ Notifications started")
                
                # Start periodic register reads
                self.is_open = True
                if self.write_characteristic:
                    print("  → Starting periodic register reads...")
                    self.read_task = asyncio.create_task(self._read_registers_periodically())
                    print("  ✓ Register read task started")
                
                # Keep connection alive
                self._connection_task = asyncio.create_task(self._keep_connected())
                
                print(f"{'='*60}")
                print(f"✓ Successfully connected to {self.device_name}")
                print(f"{'='*60}\n")
                return  # Success!
                
            except asyncio.TimeoutError as e:
                print(f"  ✗ Connection timeout (attempt {attempt + 1}/{max_retries})")
                print(f"     Error: {e}")
                await self._cleanup_failed_connection()
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                    print(f"  → Waiting {wait_time}s before retry...")
                    await asyncio.sleep(wait_time)
                else:
                    raise ConnectionError(f"Connection timeout after {max_retries} attempts. Device may be out of range or already connected to another device.")
                    
            except bleak.exc.BleakError as e:
                print(f"  ✗ BLE error (attempt {attempt + 1}/{max_retries})")
                print(f"     Error: {e}")
                await self._cleanup_failed_connection()
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"  → Waiting {wait_time}s before retry...")
                    await asyncio.sleep(wait_time)
                else:
                    raise ConnectionError(f"BLE connection failed after {max_retries} attempts: {e}")
                    
            except Exception as e:
                print(f"  ✗ Unexpected error (attempt {attempt + 1}/{max_retries})")
                print(f"     Error type: {type(e).__name__}")
                print(f"     Error: {e}")
                await self._cleanup_failed_connection()
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    print(f"  → Waiting {wait_time}s before retry...")
                    await asyncio.sleep(wait_time)
                else:
                    raise
    
    async def _cleanup_failed_connection(self):
        """Clean up after a failed connection attempt"""
        try:
            if self.client and self.client.is_connected:
                await self.client.disconnect()
        except:
            pass
        self.client = None
        self.is_connected = False
        self.is_open = False
    
    async def _discover_characteristics(self):
        """Discover BLE characteristics"""
        services = await self.client.get_services()
        
        for service in services:
            if service.uuid.lower() == self.SERVICE_UUID.lower():
                print(f"Found service: {service.uuid}")
                for char in service.characteristics:
                    if char.uuid.lower() == self.READ_CHAR_UUID.lower():
                        self.read_characteristic = char
                        print(f"Found read characteristic: {char.uuid}")
                    elif char.uuid.lower() == self.WRITE_CHAR_UUID.lower():
                        self.write_characteristic = char
                        print(f"Found write characteristic: {char.uuid}")
                
                if self.read_characteristic and self.write_characteristic:
                    break
        
        if not self.read_characteristic:
            raise ValueError("Read characteristic not found")
        if not self.write_characteristic:
            raise ValueError("Write characteristic not found")
    
    async def disconnect(self):
        """Disconnect from the device"""
        self.is_open = False
        
        if self._connection_task:
            self._connection_task.cancel()
            try:
                await self._connection_task
            except asyncio.CancelledError:
                pass
        
        if self.read_task:
            self.read_task.cancel()
            try:
                await self.read_task
            except asyncio.CancelledError:
                pass
        
        if self.client and self.is_connected:
            if self.read_characteristic:
                try:
                    await self.client.stop_notify(self.read_characteristic.uuid)
                except Exception as e:
                    print(f"Error stopping notifications: {e}")
            
            try:
                await self.client.disconnect()
            except Exception as e:
                print(f"Error disconnecting: {e}")
            
            self.is_connected = False
            print("Disconnected from device")
    
    async def _keep_connected(self):
        """Keep the connection alive and monitor status"""
        try:
            while self.is_open:
                if self.client:
                    self.is_connected = self.client.is_connected
                    if not self.is_connected:
                        print("Connection lost")
                        break
                await asyncio.sleep(1)
        except asyncio.CancelledError:
            pass
    
    def _on_data_received(self, sender, data: bytearray):
        """Handle incoming BLE notification data"""
        # Process raw bytes
        for byte in data:
            self.temp_bytes.append(byte)
            
            # Check for packet header (0x55)
            if len(self.temp_bytes) == 1 and self.temp_bytes[0] != 0x55:
                self.temp_bytes.pop(0)
                continue
            
            # Check for valid packet type (0x61 for accel/gyro, 0x71 for other)
            if len(self.temp_bytes) == 2 and self.temp_bytes[1] not in (0x61, 0x71):
                self.temp_bytes.pop(0)
                continue
            
            # Process complete packet (20 bytes)
            if len(self.temp_bytes) == 20:
                self._process_packet(self.temp_bytes)
                self.temp_bytes.clear()
    
    def _process_packet(self, packet: list):
        """Process a complete data packet"""
        if packet[1] == 0x61:
            # Accelerometer and Gyroscope data
            ax = self._get_signed_int16((packet[3] << 8) | packet[2]) / 32768.0 * 16.0
            ay = self._get_signed_int16((packet[5] << 8) | packet[4]) / 32768.0 * 16.0
            az = self._get_signed_int16((packet[7] << 8) | packet[6]) / 32768.0 * 16.0
            gx = self._get_signed_int16((packet[9] << 8) | packet[8]) / 32768.0 * 2000.0
            gy = self._get_signed_int16((packet[11] << 8) | packet[10]) / 32768.0 * 2000.0
            gz = self._get_signed_int16((packet[13] << 8) | packet[12]) / 32768.0 * 2000.0
            ang_x = self._get_signed_int16((packet[15] << 8) | packet[14]) / 32768.0 * 180.0
            ang_y = self._get_signed_int16((packet[17] << 8) | packet[16]) / 32768.0 * 180.0
            ang_z = self._get_signed_int16((packet[19] << 8) | packet[18]) / 32768.0 * 180.0
            
            self.set("AccX", round(ax, 3))
            self.set("AccY", round(ay, 3))
            self.set("AccZ", round(az, 3))
            self.set("AsX", round(gx, 3))
            self.set("AsY", round(gy, 3))
            self.set("AsZ", round(gz, 3))
            self.set("AngX", round(ang_x, 3))
            self.set("AngY", round(ang_y, 3))
            self.set("AngZ", round(ang_z, 3))
            
            # Call callback with this device instance
            self.callback(self)
        
        elif packet[1] == 0x71:
            # Magnetic field or quaternion data
            if packet[2] == 0x3A:
                # Magnetic field
                hx = self._get_signed_int16((packet[5] << 8) | packet[4]) / 120.0
                hy = self._get_signed_int16((packet[7] << 8) | packet[6]) / 120.0
                hz = self._get_signed_int16((packet[9] << 8) | packet[8]) / 120.0
                self.set("HX", round(hx, 3))
                self.set("HY", round(hy, 3))
                self.set("HZ", round(hz, 3))
            elif packet[2] == 0x51:
                # Quaternion
                q0 = self._get_signed_int16((packet[5] << 8) | packet[4]) / 32768.0
                q1 = self._get_signed_int16((packet[7] << 8) | packet[6]) / 32768.0
                q2 = self._get_signed_int16((packet[9] << 8) | packet[8]) / 32768.0
                q3 = self._get_signed_int16((packet[11] << 8) | packet[10]) / 32768.0
                self.set("Q0", round(q0, 5))
                self.set("Q1", round(q1, 5))
                self.set("Q2", round(q2, 5))
                self.set("Q3", round(q3, 5))
    
    @staticmethod
    def _get_signed_int16(num: int) -> int:
        """Convert unsigned int16 to signed int16"""
        if num >= 2**15:
            num -= 2**16
        return num
    
    async def _read_registers_periodically(self):
        """Periodically read registers to trigger data updates"""
        await asyncio.sleep(3)  # Wait for connection to stabilize
        
        while self.is_open and self.is_connected:
            try:
                # Read magnetic field register (0x3A)
                await self._read_register(0x3A)
                await asyncio.sleep(0.1)
                
                # Read quaternion register (0x51)
                await self._read_register(0x51)
                await asyncio.sleep(0.1)
            except asyncio.CancelledError:
                break
            except Exception as e:
                if self.is_open:
                    print(f"Error reading registers: {e}")
                break
    
    async def _read_register(self, reg_addr: int):
        """Read a register from the device"""
        if not self.client or not self.is_connected:
            return
        
        # Format: 0xFF, 0xAA, 0x27, reg_addr, 0x00
        cmd = bytes([0xFF, 0xAA, 0x27, reg_addr, 0x00])
        
        try:
            await self.client.write_gatt_char(self.write_characteristic.uuid, cmd)
        except Exception as e:
            if self.is_open:
                print(f"Error writing to device: {e}")
    
    async def write_register(self, reg_addr: int, value: int):
        """Write to a register (requires unlock first)"""
        if not self.client or not self.is_connected:
            return
        
        # Format: 0xFF, 0xAA, reg_addr, value_low, value_high
        cmd = bytes([0xFF, 0xAA, reg_addr, value & 0xFF, (value >> 8) & 0xFF])
        
        try:
            await self.client.write_gatt_char(self.write_characteristic.uuid, cmd)
        except Exception as e:
            print(f"Error writing register: {e}")
    
    async def set_output_rate(self, rate_hz: int = 100):
        """Set IMU output rate (requires unlock first)
        
        Args:
            rate_hz: Desired output rate in Hz
                     Common rates: 0.2Hz, 0.5Hz, 1Hz, 2Hz, 5Hz, 10Hz, 20Hz, 50Hz, 100Hz, 200Hz
        
        Note: 100Hz is closest practical rate to 128Hz training data
              Model was trained on 128Hz, but 100Hz is only 22% off (acceptable)
              Higher rates drain battery faster but provide better data for FoG detection
        """
        if not self.client or not self.is_connected:
            print("⚠️  Cannot set rate: not connected")
            return False
        
        # Map Hz to register value (based on WitMotion protocol)
        rate_map = {
            1: 3, 2: 4, 5: 5, 10: 6, 20: 7, 
            50: 8, 100: 9, 200: 11
        }
        
        rate_value = rate_map.get(rate_hz)
        if rate_value is None:
            print(f"⚠️  Invalid rate {rate_hz}Hz. Valid rates: {list(rate_map.keys())}")
            return False
        
        try:
            print(f"📡 Configuring IMU to {rate_hz}Hz...")
            
            # Unlock configuration (required before writing)
            print("  1. Unlocking configuration...")
            unlock_cmd = bytes([0xFF, 0xAA, 0x69, 0x88, 0xB5])
            await self.client.write_gatt_char(self.write_characteristic.uuid, unlock_cmd)
            await asyncio.sleep(0.2)
            
            # Set output rate (register 0x03)
            print(f"  2. Setting rate to {rate_hz}Hz (value={rate_value})...")
            rate_cmd = bytes([0xFF, 0xAA, 0x03, rate_value, 0x00])
            await self.client.write_gatt_char(self.write_characteristic.uuid, rate_cmd)
            await asyncio.sleep(0.2)
            
            # Save configuration
            print("  3. Saving configuration...")
            save_cmd = bytes([0xFF, 0xAA, 0x00, 0x00, 0x00])
            await self.client.write_gatt_char(self.write_characteristic.uuid, save_cmd)
            await asyncio.sleep(0.5)  # Give it time to save and apply
            
            print(f"✅ IMU configured to {rate_hz}Hz")
            print(f"⚠️  NOTE: You may need to DISCONNECT and RECONNECT for changes to take full effect")
            return True
            
        except Exception as e:
            print(f"❌ Error setting output rate: {e}")
            import traceback
            traceback.print_exc()
            return False

