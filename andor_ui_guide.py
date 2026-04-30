"""
Andor iXon Ultra 888 Camera UI

A PyQt5/pyqtgraph-based interface for the Andor EMCCD camera.

Features:
- Live view with auto-stretch
- Zoom window tracking brightest star
- Crosshair and bullseye overlays
- Temperature monitoring
- EM gain control
- Exposure control
- FITS file capture

Usage:
    python andor_ui.py -exp 0.1 -gain 100
"""

import numpy as np
import time
from datetime import datetime
import argparse
import sys
import json
import configparser

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    from scipy.ndimage import zoom

# PyQt5 must be imported and QApplication created BEFORE pyqtgraph
from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtWidgets import QMenu, QMenuBar, QAction, QMainWindow, QStatusBar
from PyQt5.QtCore import QObject, QThread, pyqtSignal, QTimer, QPoint
from PyQt5.QtGui import QImage, QPixmap

# Create QApplication early (required before pyqtgraph import)
_app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)

import pyqtgraph as pg

from andor import (
    get_camera, AndorCamera, SimulatedCamera,
    AcquisitionMode, ReadMode, TriggerMode,
    SpuriousNoiseFilterMode, ErrorCode,
    ShutterMode, ShutterType
)
from session import SessionManager
import json
from pathlib import Path

CONFIG_FILE = Path.home() / ".andor_ui_config.json"
CALIBRATION_FILE = Path(__file__).parent / "calibration.json"

try:
    from astropy.io import fits
    HAS_ASTROPY = True
except ImportError:
    HAS_ASTROPY = False


def load_calibration_config():
    """Load calibration file paths from config."""
    config = {"dark_bias": "", "flat_field": "", "flat_bias": ""}
    try:
        if CALIBRATION_FILE.exists():
            with open(CALIBRATION_FILE, 'r') as f:
                config.update(json.load(f))
    except Exception as e:
        print(f"Could not load calibration config: {e}")
    return config


def load_calibration_frame(filepath):
    """Load a FITS calibration frame, returns None if not available."""
    if not filepath or not HAS_ASTROPY:
        return None
    try:
        path = Path(filepath)
        if path.exists():
            data = fits.getdata(filepath)
            print(f"Loaded calibration frame: {filepath} ({data.shape})")
            return data.astype(np.float32)
    except Exception as e:
        print(f"Could not load calibration frame {filepath}: {e}")
    return None

from util import (
    HighValueFinder,
    fit_gauss_circular,
    compute_hfd,
    filter_outliers_simple
)
from ser import SerWriter
from skyx import sky6RASCOMTele, SkyxConnectionError
from scipy.ndimage import gaussian_filter

# ============================================================================
# Camera Worker Thread
# ============================================================================

HS = 1 

class CameraWorker(QObject):
    """Worker object that handles camera operations in a separate thread.

    SINGLE-THREAD VERSION: ALL camera SDK calls happen in this worker thread.
    The main/UI thread NEVER calls the camera SDK directly.
    """

    new_frame_ready = pyqtSignal(object)
    exposure_started = pyqtSignal(float)
    temperature_updated = pyqtSignal(float, float, float, float, str)  # sensor, target, ambient, volts, status

    def __init__(self, camera):
        super().__init__()
        self.camera = camera
        self.running = False
        self.exposure_time = 0.01
        self.em_gain = 100
        self.video_mode = True
        self.restart_needed = False
        self.shutter_pending = False
        self.pending_shutter_open = True
        self.cooler_pending = False
        self.pending_cooler_on = False
        self.pending_cooler_temp = -60
        self.temp_pending = False        # set_temperature from UI
        self.pending_temp = -60
        self.advanced_pending = False    # set_em_advanced from UI
        self.pending_advanced = True
        self.denoise_pending = False     # set_filter_mode from UI
        self.pending_denoise = False
        self.shutdown_step_pending = False  # cooler shutdown step
        self.shutdown_step_result = None   # (current_temp, done) or None
        self.ratio = 1.0  # Center crop ratio (1.0 = full frame)
        self.fast = False  # Use maximum readout speed
        self.vs_amp = None  # Vertical clock amplitude index (None = default)
        # Cooler init parameters (set by main thread before worker starts)
        self.init_cooler_temp = -80
        self.init_cooler_on = True
        # EM gain init parameters (set by main thread before worker starts)
        self.init_em_gain = 100

    def start_capture(self):
        """Start the continuous frame capture loop.

        ALL camera SDK calls happen here in the worker thread.
        """
        self.running = True
        self._last_frame_time = 0

        if self.video_mode:
            D = 0.05  # I2C settle delay between SDK calls

            # Video mode: continuous acquisition
            self.camera.setup_video_mode()


            # Apply fast readout if requested (HS index 0 = 30 MHz, VS index 0 = fastest)
            if self.fast:
                self.camera.set_hs_speed(0, 0)  # index 0 = 30 MHz, EM amp
                time.sleep(D)
                # VS speed and amplitude left at defaults (set by setup_video_mode)
                print("[Worker] Fast mode: 30 MHz HS only")

            # Apply custom VS amplitude if specified (overrides fast mode)
            if self.vs_amp is not None:
                try:
                    self.camera.set_vs_amplitude(self.vs_amp)
                    print(f"[Worker] VS amplitude: index {self.vs_amp}")
                except Exception as e:
                    print(f"[Worker] VS amplitude {self.vs_amp} failed: {e}")

            # Apply center crop if ratio < 1.0
            if self.ratio < 1.0:
                full_w = self.camera.width
                full_h = self.camera.height
                crop_w = int(full_w * self.ratio)
                crop_h = int(full_h * self.ratio)
                hstart = (full_w - crop_w) // 2 + 1  # 1-based
                vstart = (full_h - crop_h) // 2 + 1
                hend = hstart + crop_w - 1
                vend = vstart + crop_h - 1
                self.camera.set_image(1, 1, hstart, hend, vstart, vend)
                print(f"[Worker] ROI: {crop_w}x{crop_h} (ratio={self.ratio})")

            self.camera.set_exposure_time(self.exposure_time)

            # === EM gain init (after setup_video_mode sets modes) ===
            try:
                low, high = self.camera.get_em_gain_range()
                print(f"[Worker] EM Gain Range: {low}-{high}")
                gain = min(self.init_em_gain, high)
                self.camera.set_emccd_gain(gain)
                print(f"[Worker] EM Gain: {gain}", flush=True)
            except Exception as e:
                print(f"[Worker] EM gain init error: {e}", flush=True)

            self.camera.prepare_acquisition()  # Allocate buffers after settings change

            # === Cooler init with retry ===
            for attempt in range(5):
                try:
                    self.camera.set_temperature(self.init_cooler_temp)
                    time.sleep(0.1)
                    self.camera.cooler_on()
                    time.sleep(0.1)
                    self.camera.set_temperature(self.init_cooler_temp)
                    print(f"[Worker] Cooler ON, target {self.init_cooler_temp}°C (attempt {attempt+1})", flush=True)
                    break
                except Exception as e:
                    print(f"[Worker] Cooler attempt {attempt+1}/5: {e}", flush=True)
                    time.sleep(1.0)
            else:
                print("[Worker] Cooler failed after 5 attempts, continuing without cooling", flush=True)

            self.camera.start_acquisition()
            time.sleep(0.1)  # Delay for acquisition to start

            print(f"[Worker] Camera status: {self.camera.status}, is_acquiring: {self.camera.is_acquiring}")
            last_index = 0
            frame_count = 0
            while self.running:
                # Check for pending restart/shutter BEFORE any SDK calls
                if self.shutter_pending or self.restart_needed:
                  try:
                    shutter_only = self.shutter_pending and not self.restart_needed
                    self.shutter_pending = False
                    self.restart_needed = False
                    self.camera.abort_acquisition()

                    if self.pending_shutter_open is not None:
                        if self.pending_shutter_open:
                            self.camera.set_shutter(ShutterType.TTL_HIGH, ShutterMode.OPEN, 0, 0)
                            print("[Worker] Shutter OPEN")
                        else:
                            self.camera.set_shutter(ShutterType.TTL_HIGH, ShutterMode.CLOSE, 0, 0)
                            print("[Worker] Shutter CLOSED")
                        time.sleep(0.1)

                    if not shutter_only:
                        print(f"Restarting acquisition: exp={self.exposure_time:.4f}s, gain={self.em_gain}")
                        D = 0.1
                        self.camera.set_exposure_time(self.exposure_time)
                        time.sleep(D)
                        self.camera.set_output_amplifier(0)
                        time.sleep(D)
                        if self.fast:
                            self.camera.set_hs_speed(0, 0)
                            time.sleep(D)
                            self.camera.set_vs_speed(0)
                            time.sleep(D)
                            self.camera.set_vs_amplitude(2)
                            time.sleep(D)
                        else:
                            self.camera.set_hs_speed(HS, 0)
                            time.sleep(D)
                            self.camera.set_vs_speed(1)
                            time.sleep(D)

                        if self.vs_amp is not None:
                            self.camera.set_vs_amplitude(self.vs_amp)
                            time.sleep(D)

                        self.camera.set_em_advanced(True)
                        time.sleep(D)
                        self.camera.set_em_gain_mode(1)
                        time.sleep(D)
                        low, high = self.camera.get_em_gain_range()
                        gain = max(low, min(high, self.em_gain))
                        if gain != self.em_gain:
                            print(f"Clamped gain {self.em_gain} to {gain} (range {low}-{high})")
                        for attempt in range(3):
                            try:
                                self.camera.set_emccd_gain(gain)
                                time.sleep(D)
                                break
                            except Exception as e:
                                if attempt < 2:
                                    print(f"[Worker] EM gain retry {attempt+1}: {e}")
                                    time.sleep(0.5)
                                else:
                                    print(f"[Worker] EM gain failed after 3 attempts: {e}")
                        self.camera.set_preamp_gain(1)
                        time.sleep(D)

                    if self.ratio < 1.0:
                        full_w = self.camera.width
                        full_h = self.camera.height
                        crop_w = int(full_w * self.ratio)
                        crop_h = int(full_h * self.ratio)
                        hstart = (full_w - crop_w) // 2 + 1
                        vstart = (full_h - crop_h) // 2 + 1
                        hend = hstart + crop_w - 1
                        vend = vstart + crop_h - 1
                        self.camera.set_image(1, 1, hstart, hend, vstart, vend)
                        time.sleep(0.1)

                    self.camera.prepare_acquisition()
                    time.sleep(0.1)
                    self.camera.start_acquisition()
                    time.sleep(0.1)
                    last_index = 0
                    print(f"[Worker] Acquisition restarted (frame_count={frame_count})", flush=True)
                  except Exception as e:
                    print(f"[Worker] Restart error: {e}", flush=True)

                # Check if there's a new frame in the buffer
                try:
                    first, last = self.camera.get_number_new_images()
                except Exception as e:
                    print(f"[Worker] get_number_new_images error: {e}", flush=True)
                    time.sleep(0.1)
                    continue

                # Only fetch if new frame available (or buffer wrapped)
                if last > last_index or (last > 0 and last < last_index - 100):
                    try:
                        frame = self.camera.get_latest_frame()
                    except Exception as e:
                        print(f"[Worker] get_latest_frame error: {e}", flush=True)
                        time.sleep(0.1)
                        continue

                    if frame is not None:
                        frame_count += 1
                        if frame_count == 1 or frame_count % 500 == 0:
                            print(f"[Worker] Frame {frame_count} (buf={last})", flush=True)
                        self.new_frame_ready.emit(frame)
                        last_index = last
                    time.sleep(0.001)
                else:
                    time.sleep(0.005)

                # Update temperature periodically
                if hasattr(self, '_temp_counter'):
                    self._temp_counter += 1
                else:
                    self._temp_counter = 0

                if self._temp_counter % 50 == 0:
                    try:
                        sensor, target, ambient, volts, status = self.camera.get_temperature_status()
                        status_map = {
                            ErrorCode.DRV_TEMPERATURE_OFF: "Off",
                            ErrorCode.DRV_TEMPERATURE_STABILIZED: "Stabilized",
                            ErrorCode.DRV_TEMPERATURE_NOT_STABILIZED: "Cooling...",
                            ErrorCode.DRV_TEMPERATURE_NOT_REACHED: "Cooling...",
                            ErrorCode.DRV_TEMPERATURE_DRIFT: "Drift",
                        }
                        self.temperature_updated.emit(sensor, target, ambient, volts, status_map.get(status, "Unknown"))
                    except Exception as e:
                        print(f"[Worker] Temperature read error: {e}", flush=True)

                if self.cooler_pending:
                    self.cooler_pending = False
                    try:
                        if self.pending_cooler_on:
                            self.camera.set_temperature(self.pending_cooler_temp)
                            self.camera.cooler_on()
                            self.camera.set_temperature(self.pending_cooler_temp)
                            print(f"[Worker] Cooler ON, target {self.pending_cooler_temp}°C", flush=True)
                        else:
                            self.camera.cooler_off()
                            print("[Worker] Cooler OFF", flush=True)
                    except Exception as e:
                        print(f"[Worker] Cooler error: {e}", flush=True)

                if self.temp_pending:
                    self.temp_pending = False
                    try:
                        self.camera.set_temperature(self.pending_temp)
                        print(f"[Worker] Temperature set to {self.pending_temp}°C", flush=True)
                    except Exception as e:
                        print(f"[Worker] Temperature set error: {e}", flush=True)

                if self.advanced_pending:
                    self.advanced_pending = False
                    try:
                        self.camera.set_em_advanced(self.pending_advanced)
                        low, high = self.camera.get_em_gain_range()
                        print(f"[Worker] EM Advanced: {self.pending_advanced}, range {low}-{high}")
                    except Exception as e:
                        print(f"[Worker] EM advanced error: {e}")

                if self.denoise_pending:
                    self.denoise_pending = False
                    try:
                        from andor import SpuriousNoiseFilterMode as SNFM
                        if self.pending_denoise:
                            self.camera.set_filter_mode(SNFM.MEDIAN)
                        else:
                            self.camera.set_filter_mode(SNFM.OFF)
                        print(f"[Worker] Denoise: {'ON' if self.pending_denoise else 'OFF'}")
                    except Exception as e:
                        print(f"[Worker] Denoise error: {e}")

                if self.shutdown_step_pending:
                    self.shutdown_step_pending = False
                    try:
                        current_temp, _ = self.camera.get_temperature()
                        new_target = current_temp + 10
                        if new_target >= 20:
                            self.camera.cooler_off()
                            self.shutdown_step_result = (current_temp, True)
                        else:
                            self.camera.set_temperature(int(new_target))
                            self.shutdown_step_result = (current_temp, False)
                            print(f"[Worker] Shutdown: {current_temp:.1f}°C → {new_target:.0f}°C target")
                    except Exception as e:
                        print(f"[Worker] Shutdown step error: {e}")
                        self.shutdown_step_result = (20.0, True)  # Fail safe: mark done


            self.camera.abort_acquisition()
        else:
            # Single frame mode
            while self.running:
                self.exposure_started.emit(self.exposure_time)
                self.camera.setup_single_scan()
                self.camera.set_exposure_time(self.exposure_time)
                self.camera.start_acquisition()
                self.camera.wait_for_acquisition()

                if self.running:
                    frame = self.camera.get_acquired_data(dtype="uint16")
                    self.new_frame_ready.emit(frame)

                    # Update temperature
                    sensor, target, ambient, volts, status = self.camera.get_temperature_status()
                    status_map = {
                        ErrorCode.DRV_TEMPERATURE_OFF: "Off",
                        ErrorCode.DRV_TEMPERATURE_STABILIZED: "Stabilized",
                        ErrorCode.DRV_TEMPERATURE_NOT_STABILIZED: "Cooling...",
                        ErrorCode.DRV_TEMPERATURE_NOT_REACHED: "Cooling...",
                        ErrorCode.DRV_TEMPERATURE_DRIFT: "Drift",
                    }
                    self.temperature_updated.emit(sensor, target, ambient, volts, status_map.get(status, "Unknown"))

    def stop_capture(self):
        """Stop the frame capture loop."""
        self.running = False


# ============================================================================
# Custom Widgets
# ============================================================================

class ExposureProgressBar(QtWidgets.QProgressBar):
    """Progress bar that shows exposure time."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.video_mode = False
        self.setRange(0, 100)
        self.setValue(0)

    def text(self):
        if self.video_mode:
            return "Video mode"
        if self.maximum() == 0:
            return "Ready"
        current_sec = self.value() / 10.0
        max_sec = self.maximum() / 10.0
        return f"Exposure: {current_sec:.1f} / {max_sec:.1f} sec"


# ============================================================================
# Main Window
# ============================================================================

class AndorWindow(QMainWindow):
    """Main window for the Andor camera UI."""

    def __init__(self, ui_controller, camera_name="Andor iXon", parent=None):
        super().__init__(parent)
        self.ui_controller = ui_controller
        self.quit = False
        self._create_menu_bar()
        self.setWindowTitle(camera_name)

    def _create_menu_bar(self):
        menu_bar = QMenuBar(self)
        self.setMenuBar(menu_bar)

        # Action menu
        action_menu = menu_bar.addMenu('Action')

        auto_level_action = QAction('Auto-Level', self)
        auto_level_action.setShortcut('Ctrl+A')
        auto_level_action.triggered.connect(self.on_auto_level)
        action_menu.addAction(auto_level_action)

        denoise_action = QAction('Toggle CIC Filter', self)
        denoise_action.setShortcut('Ctrl+N')
        denoise_action.triggered.connect(self.on_denoise)
        action_menu.addAction(denoise_action)

        crosshair_action = QAction('Toggle Crosshair', self)
        crosshair_action.setShortcut('Ctrl+C')
        crosshair_action.triggered.connect(self.on_toggle_crosshair)
        action_menu.addAction(crosshair_action)

        bullseye_action = QAction('Toggle Bullseye', self)
        bullseye_action.setShortcut('Ctrl+B')
        bullseye_action.triggered.connect(self.on_toggle_bullseye)
        action_menu.addAction(bullseye_action)

        hotpixel_action = QAction('Toggle Hot Pixel Filter', self)
        hotpixel_action.setShortcut('Ctrl+H')
        hotpixel_action.triggered.connect(self.on_toggle_hotpixel)
        action_menu.addAction(hotpixel_action)

        average_action = QAction('Toggle Average View (20 frames)', self)
        average_action.setShortcut('Ctrl+G')
        average_action.triggered.connect(self.on_toggle_average)
        action_menu.addAction(average_action)

        action_menu.addSeparator()

        dark_action = QAction('Toggle Dark Subtract', self)
        dark_action.setShortcut('D')
        dark_action.triggered.connect(self.on_toggle_dark)
        action_menu.addAction(dark_action)

        flat_action = QAction('Toggle Flat Divide', self)
        flat_action.setShortcut('F')
        flat_action.triggered.connect(self.on_toggle_flat)
        action_menu.addAction(flat_action)

        action_menu.addSeparator()

        capture_action = QAction('Start/Stop Capture', self)
        capture_action.setShortcut('Space')
        capture_action.triggered.connect(self.on_capture)
        action_menu.addAction(capture_action)

        # Camera menu
        camera_menu = menu_bar.addMenu('Camera')

        cooler_action = QAction('Toggle Cooler', self)
        cooler_action.setShortcut('Ctrl+T')
        cooler_action.triggered.connect(self.on_toggle_cooler)
        camera_menu.addAction(cooler_action)

        cooler_shutdown_action = QAction('Cooler Shutdown (gradual)', self)
        cooler_shutdown_action.setShortcut('Ctrl+Shift+T')
        cooler_shutdown_action.triggered.connect(self.on_cooler_shutdown)
        camera_menu.addAction(cooler_shutdown_action)

    def on_auto_level(self):
        self.ui_controller.auto_level = True

    def on_denoise(self):
        self.ui_controller.toggle_denoise()

    def on_toggle_crosshair(self):
        self.ui_controller.toggle_crosshair()

    def on_toggle_bullseye(self):
        self.ui_controller.toggle_bullseye()

    def on_toggle_cooler(self):
        self.ui_controller.toggle_cooler()

    def on_cooler_shutdown(self):
        self.ui_controller.start_cooler_shutdown()

    def on_toggle_hotpixel(self):
        self.ui_controller.toggle_hotpixel()

    def on_toggle_average(self):
        self.ui_controller.toggle_average()

    def on_toggle_dark(self):
        self.ui_controller.toggle_dark()

    def on_toggle_flat(self):
        self.ui_controller.toggle_flat()

    def on_capture(self):
        self.ui_controller.toggle_capture()

    def closeEvent(self, event):
        self.quit = True
        self.ui_controller._cleanup()
        super().closeEvent(event)


# ============================================================================
# Main UI Controller
# ============================================================================

class AndorUI:
    """Main UI controller for the Andor camera."""

    def __init__(self, camera, args):
        self.camera = camera
        self.args = args

        # Image dimensions (apply ratio for center crop)
        ratio = getattr(args, 'ratio', 1.0)
        self.sx = int(camera.width * ratio)
        self.sy = int(camera.height * ratio)
        if ratio < 1.0:
            print(f"[UI] Center crop: {self.sx}x{self.sy} (ratio={ratio})")

        # State
        self.idx = 0
        self.cnt = 0
        self.capture_state = False
        self.auto_level = False
        self.denoise = False
        self.show_crosshair = False
        self.show_bullseye = False
        self.pos = QPoint(self.sx // 2, self.sy // 2)
        self.array = np.zeros((self.sy, self.sx), dtype=np.uint16)
        self.frame_per_file = args.count
        self.EDGE = 64
        self._pending_frame = None
        self._display_scheduled = False
        self._first_frame = True
        self._display_count = 0
        self.filter_hot_pixels = False
        self.save_as_ser = False  # False = FITS, True = SER
        self.ser_writer = None
        self.shutdown_in_progress = False
        self.shutdown_timer = None
        self.cooler_shutdown_complete = False  # Track if we did gradual shutdown

        # Batch capture mode
        self.batch_capture_target = args.capture if hasattr(args, 'capture') else 0
        self.batch_frames_captured = 0
        self.batch_auto_start = args.auto_start if hasattr(args, 'auto_start') else False
        self.batch_wait_temp = args.wait_temp if hasattr(args, 'wait_temp') else False
        self.batch_temp_ready = False

        # Session management
        data_dir = getattr(args, 'data_dir', '.')
        self.session = SessionManager(data_dir)
        self.session_active = False

        # Frame averaging
        self.show_average = False  # Toggle between live and averaged view
        self.avg_frame_count = 240  # Number of frames to average
        self._frame_buffer = []  # Circular buffer for averaging

        # Telescope/mount control via TheSkyX
        try:
            self.scope = sky6RASCOMTele()
            self.scope.Connect()
            print("Scope: connected to mount")
        except SkyxConnectionError as e:
            self.scope = None
            print(f"Scope: Failed to connect to TheSkyX: {e}")
        except Exception as e:
            self.scope = None
            print("Scope: not available")

        # === Guiding state ===
        # Calibration matrix: [[dx_ra, dx_dec], [dy_ra, dy_dec]] (pixels per arcsec of mount move)
        self.guide_calibration = None  # 2x2 numpy array or None
        self.guide_ref_pos = None      # (y, x) reference position in pixels
        self.guide_active = False      # is guiding currently running?
        self.guide_calibrating = False # is calibration in progress?
        self.guide_cal_step = 0        # internal step counter during calibration
        self.guide_stack_count = 20    # number of frames to stack for guide measurement
        self.guide_jog_arcsec = 5.0    # jog distance for calibration moves (arcsec)
        self.guide_settle_frames = 60  # frames to wait after a jog before measuring
        self.guide_min_correction = 0.5  # arcsec: ignore corrections smaller than this
        self.guide_max_correction = 30.0 # arcsec: clamp corrections larger than this
        self.guide_interval_sec = 30.0  # min seconds between corrections
        self.guide_min_snr = 5.0         # reject centroid if peak/noise below this
        self.guide_last_correction_time = 0
        self._guide_stack = None       # accumulator for frame stacking
        self._guide_stack_n = 0
        self._guide_settle_n = 0       # frames remaining in settle window
        self._guide_cal_data = {}      # holds measurements during calibration
        GUIDE_CAL_FILE = Path.home() / ".andor_guide_calibration.json"
        self.guide_cal_file = GUIDE_CAL_FILE
        self._load_guide_calibration()

        # Drizzle: periodically nudge target position to spread hot pixels / improve sampling
        self.drizzle_enabled = False
        self.drizzle_radius_px = 15
        self.drizzle_interval_sec = 60.0
        self.drizzle_origin_pos = None    # original ref before drizzling started
        self.drizzle_last_time = 0

        # Load calibration frames (dark/bias, flat, flat bias)
        # Command line overrides config file
        cal_config = load_calibration_config()
        dark_file = args.dark_file if hasattr(args, 'dark_file') and args.dark_file else cal_config.get("dark_bias")
        flat_file = args.flat_file if hasattr(args, 'flat_file') and args.flat_file else cal_config.get("flat_field")
        self.cal_dark = load_calibration_frame(dark_file)
        self.cal_flat = load_calibration_frame(flat_file)
        self.cal_flat_bias = load_calibration_frame(cal_config.get("flat_bias"))

        # Prepare normalized flat if available
        if self.cal_flat is not None:
            flat = self.cal_flat.copy()
            if self.cal_flat_bias is not None:
                flat = flat - self.cal_flat_bias
            flat_mean = np.mean(flat)
            if flat_mean > 0:
                self.cal_flat_norm = flat / flat_mean
            else:
                self.cal_flat_norm = None
        else:
            self.cal_flat_norm = None

        # Calibration apply flags (command line can override defaults)
        # Default: enable if calibration frame is available
        self.apply_dark = self.cal_dark is not None
        self.apply_flat = self.cal_flat_norm is not None
        # Command line overrides
        if hasattr(args, 'dark') and args.dark:
            self.apply_dark = True
        if hasattr(args, 'no_dark') and args.no_dark:
            self.apply_dark = False
        if hasattr(args, 'flat') and args.flat:
            self.apply_flat = True
        if hasattr(args, 'no_flat') and args.no_flat:
            self.apply_flat = False

        # Load saved config (target temp, cooler state)
        self._load_config()

        # Star finder with tracking (avoids full-image scan each frame)
        self.star_finder = HighValueFinder(search_box_size=64, blur_size=5)

        # Stats
        self.fwhm = 0.0
        self.hfd = 0.0
        self.rms = 0.0
        self.min_val = 0
        self.max_val = 0
        self.fps = 0.0
        self.temperature = 20.0
        self.temp_status = "Off"

        # Create main window
        self.win = AndorWindow(self, camera.head_model)
        # Size window for 1:1 image display + dock area
        self.win.resize(self.sx + 100, self.sy + 280)

        # Create image view
        self.imv = pg.ImageView()
        self.imv.setImage(self.array)
        self.imv.getImageItem().setAutoDownsample(active=True)
        # Lock aspect ratio for 1:1 pixel display
        self.imv.getView().setAspectLocked(True, ratio=1.0)
        self.imv.getView().setRange(xRange=(0, self.sx), yRange=(0, self.sy), padding=0)
        # Set histogram range for 16-bit data
        self.imv.setHistogramRange(0, 65535)
        self.imv.setLevels(0, 65535)

        # Setup overlays
        self._setup_overlays()

        self.win.setCentralWidget(self.imv)

        # Create status bar with controls
        self._setup_status_bar()

        # Setup click handler
        self.imv.getImageItem().mouseClickEvent = self.on_click

        # Setup worker thread (ALL camera SDK calls happen in the worker thread)
        self._setup_worker()

        # Timing
        self.t0 = time.perf_counter()

        # Apply command line display options
        self._apply_startup_options()

        self.win.show()

    def _setup_overlays(self):
        """Setup crosshair and bullseye overlays."""
        vb = self.imv.getView()

        # Crosshair
        self.crosshair_v = pg.InfiniteLine(angle=90, movable=False, pen='g')
        self.crosshair_h = pg.InfiniteLine(angle=0, movable=False, pen='g')
        self.crosshair_v.setPos(self.sx / 2)
        self.crosshair_h.setPos(self.sy / 2)
        self.crosshair_v.setVisible(False)
        self.crosshair_h.setVisible(False)
        vb.addItem(self.crosshair_v)
        vb.addItem(self.crosshair_h)

        # Bullseye circles (red)
        self.bullseye_items = []
        radii = [20, 40, 60, 80, 100]
        red_pen = pg.mkPen('r', width=1)
        for r in radii:
            circle = QtWidgets.QGraphicsEllipseItem(-r, -r, r * 2, r * 2)
            circle.setPen(red_pen)
            circle.setPos(self.sx / 2, self.sy / 2)
            circle.setVisible(False)
            self.bullseye_items.append(circle)
            vb.addItem(circle)

        # Bullseye cross (red)
        cross_size = 100
        cx, cy = self.sx / 2, self.sy / 2
        self.bullseye_cross_v = pg.InfiniteLine(angle=90, movable=False, pen=red_pen)
        self.bullseye_cross_h = pg.InfiniteLine(angle=0, movable=False, pen=red_pen)
        self.bullseye_cross_v.setPos(cx)
        self.bullseye_cross_h.setPos(cy)
        self.bullseye_cross_v.setVisible(False)
        self.bullseye_cross_h.setVisible(False)
        vb.addItem(self.bullseye_cross_v)
        vb.addItem(self.bullseye_cross_h)

    def _setup_status_bar(self):
        """Setup status bar with controls."""
        self.statusBar = QStatusBar()

        # Left side: Zoom view
        left_widget = QtWidgets.QWidget()
        left_widget.setLayout(QtWidgets.QHBoxLayout())
        left_widget.setFixedSize(300, 200)

        self.zoom_view = QtWidgets.QLabel()
        self.zoom_view.setFixedSize(256, 256)
        left_widget.layout().addWidget(self.zoom_view)

        self.statusBar.addPermanentWidget(left_widget, 0)

        # Middle: Camera controls
        mid_widget = QtWidgets.QWidget()
        mid_widget.setLayout(QtWidgets.QFormLayout())
        mid_widget.setFixedSize(250, 200)

        # Exposure control
        self.exp_spinbox = QtWidgets.QDoubleSpinBox()
        self.exp_spinbox.setRange(0.0001, 300.0)
        self.exp_spinbox.setValue(self.args.exp)
        self.exp_spinbox.setSuffix(" sec")
        self.exp_spinbox.setDecimals(4)
        self.exp_spinbox.setSingleStep(0.001)
        self.exp_spinbox.valueChanged.connect(self.on_exposure_changed)
        mid_widget.layout().addRow("Exposure:", self.exp_spinbox)

        # EM Gain control
        gain_widget = QtWidgets.QWidget()
        gain_layout = QtWidgets.QHBoxLayout(gain_widget)
        gain_layout.setContentsMargins(0, 0, 0, 0)

        self.gain_spinbox = QtWidgets.QSpinBox()
        self.gain_spinbox.setRange(0, 4095)  # Mode 1: 12-bit DAC
        self.gain_spinbox.setValue(self.args.gain)
        self.gain_spinbox.valueChanged.connect(self.on_gain_changed)
        gain_layout.addWidget(self.gain_spinbox)

        self.advanced_checkbox = QtWidgets.QCheckBox("Adv")
        self.advanced_checkbox.setToolTip("Enable advanced mode (EM gain up to 1000)")
        self.advanced_checkbox.setChecked(True)  # Enable advanced by default
        self.advanced_checkbox.toggled.connect(self.on_advanced_toggled)
        gain_layout.addWidget(self.advanced_checkbox)

        mid_widget.layout().addRow("EM Gain:", gain_widget)

        # Temperature display
        self.temp_label = QtWidgets.QLabel("-- °C")
        mid_widget.layout().addRow("Temp:", self.temp_label)

        # Cooler button - will be updated by worker thread's temperature signal
        self.cooler_is_on = True  # Assume ON (worker will set cooler on startup)
        self.cooler_button = QtWidgets.QPushButton("Cooler ON")
        self.cooler_button.clicked.connect(self.toggle_cooler)
        mid_widget.layout().addRow("", self.cooler_button)

        # Shutter button
        self.shutter_is_open = True  # Assume open by default (set in setup_video_mode)
        self.shutter_button = QtWidgets.QPushButton("Shutter OPEN")
        self.shutter_button.clicked.connect(self.toggle_shutter)
        mid_widget.layout().addRow("", self.shutter_button)

        # Target temperature (safe defaults, no SDK call)
        self.target_temp_spinbox = QtWidgets.QSpinBox()
        self.target_temp_spinbox.setRange(-100, 20)
        self.target_temp_spinbox.setValue(-60)
        self.target_temp_spinbox.setSuffix(" °C")
        self.target_temp_spinbox.valueChanged.connect(self.on_target_temp_changed)
        mid_widget.layout().addRow("Target:", self.target_temp_spinbox)

        self.statusBar.addPermanentWidget(mid_widget, 0)

        # Right side: Capture controls and stats
        right_widget = QtWidgets.QWidget()
        right_widget.setLayout(QtWidgets.QVBoxLayout())
        right_widget.setFixedSize(400, 220)

        # Target and Filter row
        target_row = QtWidgets.QWidget()
        target_layout = QtWidgets.QHBoxLayout(target_row)
        target_layout.setContentsMargins(0, 0, 0, 0)
        target_layout.addWidget(QtWidgets.QLabel("Target:"))
        self.target_edit = QtWidgets.QLineEdit(getattr(self.args, 'target', 'noname_target'))
        self.target_edit.setPlaceholderText("e.g., M42")
        self.target_edit.setFixedWidth(100)
        target_layout.addWidget(self.target_edit)
        target_layout.addWidget(QtWidgets.QLabel("Filter:"))
        self.filter_edit = QtWidgets.QLineEdit(getattr(self.args, 'filter', ''))
        self.filter_edit.setPlaceholderText("e.g., Ha")
        self.filter_edit.setFixedWidth(60)
        target_layout.addWidget(self.filter_edit)
        target_layout.addStretch()
        right_widget.layout().addWidget(target_row)

        # Data directory with disk space
        data_row = QtWidgets.QWidget()
        data_layout = QtWidgets.QHBoxLayout(data_row)
        data_layout.setContentsMargins(0, 0, 0, 0)
        data_layout.addWidget(QtWidgets.QLabel("Data:"))
        self.data_dir_edit = QtWidgets.QLineEdit(getattr(self.args, 'data_dir', '.'))
        self.data_dir_edit.setFixedWidth(150)
        data_layout.addWidget(self.data_dir_edit)
        data_layout.addStretch()
        right_widget.layout().addWidget(data_row)

        # Format selection
        format_widget = QtWidgets.QWidget()
        format_layout = QtWidgets.QHBoxLayout(format_widget)
        format_layout.setContentsMargins(0, 0, 0, 0)
        self.format_combo = QtWidgets.QComboBox()
        self.format_combo.addItems(["FITS (individual)", "SER (video)"])
        self.format_combo.currentIndexChanged.connect(self.on_format_changed)
        format_layout.addWidget(QtWidgets.QLabel("Format:"))
        format_layout.addWidget(self.format_combo)
        right_widget.layout().addWidget(format_widget)

        # Exposure progress bar
        self.exposure_progress = ExposureProgressBar()
        self.exposure_progress.setTextVisible(True)
        right_widget.layout().addWidget(self.exposure_progress)

        # Capture button
        self.capture_button = QtWidgets.QPushButton("Start Capture")
        self.capture_button.clicked.connect(self.toggle_capture)
        right_widget.layout().addWidget(self.capture_button)

        # Stats labels
        self.stats_label1 = QtWidgets.QLabel("FWHM: -- HFD: -- Min: -- Max: --")
        right_widget.layout().addWidget(self.stats_label1)

        self.stats_label2 = QtWidgets.QLabel("RMS: -- FPS: -- Frame: 0")
        right_widget.layout().addWidget(self.stats_label2)

        self.scope_label = QtWidgets.QLabel("Scope: --")
        right_widget.layout().addWidget(self.scope_label)

        # Guiding controls
        guide_widget = QtWidgets.QWidget()
        guide_layout = QtWidgets.QHBoxLayout(guide_widget)
        guide_layout.setContentsMargins(0, 0, 0, 0)
        self.calibrate_button = QtWidgets.QPushButton("Calibrate")
        self.calibrate_button.clicked.connect(self.start_guide_calibration)
        guide_layout.addWidget(self.calibrate_button)
        self.guide_button = QtWidgets.QPushButton("Start Guiding")
        self.guide_button.clicked.connect(self.toggle_guiding)
        guide_layout.addWidget(self.guide_button)
        self.drizzle_button = QtWidgets.QPushButton("Drizzle OFF")
        self.drizzle_button.clicked.connect(self.toggle_drizzle)
        guide_layout.addWidget(self.drizzle_button)
        right_widget.layout().addWidget(guide_widget)

        self.guide_label = QtWidgets.QLabel("Guide: --")
        right_widget.layout().addWidget(self.guide_label)

        self.statusBar.addPermanentWidget(right_widget, 1)

        # Timer for scope updates (every 2 seconds)
        self._scope_update_counter = 0

        self.win.setStatusBar(self.statusBar)

    def _setup_worker(self):
        """Setup camera worker thread."""
        self.thread = QThread()
        self.worker = CameraWorker(self.camera)
        self.worker.exposure_time = self.args.exp
        self.worker.em_gain = self.args.gain
        self.worker.video_mode = self.args.exp < 1.0  # Video mode for short exposures
        self.worker.ratio = getattr(self.args, 'ratio', 1.0)  # Center crop ratio
        self.worker.fast = getattr(self.args, 'fast', False)  # Maximum readout speed
        self.worker.vs_amp = getattr(self.args, 'vs_amp', None)  # Vertical clock amplitude
        self.exposure_progress.video_mode = self.worker.video_mode
        self.worker.moveToThread(self.thread)

        self.worker.new_frame_ready.connect(self.handle_new_frame)
        self.worker.exposure_started.connect(self.start_exposure_timer)
        self.worker.temperature_updated.connect(self.update_temperature)
        self.thread.started.connect(self.worker.start_capture)

        # Exposure timer for progress bar
        self.exposure_timer = QTimer()
        self.exposure_timer.timeout.connect(self.update_exposure_progress)

        # Debounce timer for gain/exposure changes (avoids rapid restarts while typing)
        self._restart_debounce = QTimer()
        self._restart_debounce.setSingleShot(True)
        self._restart_debounce.setInterval(500)  # 500ms after last change
        self._restart_debounce.timeout.connect(self._apply_restart)

        # EM gain and cooler init happen in the worker thread (single-thread SDK access)
        self.worker.init_em_gain = self.gain_spinbox.value()
        self.worker.init_cooler_temp = self.args.temp
        self.worker.init_cooler_on = True
        print(f"Initial settings: exp={self.args.exp:.4f}s, gain={self.worker.init_em_gain}")

        self.thread.start()

    def on_click(self, event):
        """Handle mouse click on image."""
        event.accept()
        self.pos = event.pos()
        print(f"Click: ({int(self.pos.x())}, {int(self.pos.y())})")

    def on_exposure_changed(self, value):
        """Handle exposure time change (debounced)."""
        print(f"Exposure: {value:.4f} sec")
        self.worker.exposure_time = value
        self._restart_debounce.start()  # Resets timer on each change

    def on_gain_changed(self, value):
        """Handle EM gain change (debounced)."""
        print(f"EM Gain: {value}")
        self.worker.em_gain = value
        self._restart_debounce.start()  # Resets timer on each change

    def _apply_restart(self):
        """Apply pending restart after debounce period."""
        self.worker.restart_needed = True

    def on_advanced_toggled(self, checked):
        """Handle advanced mode toggle (via worker thread)."""
        print(f"EM Advanced: {checked}")
        self.worker.pending_advanced = checked
        self.worker.advanced_pending = True

    def on_target_temp_changed(self, value):
        """Handle target temperature change (via worker thread)."""
        if not hasattr(self, 'worker'):
            return  # Not yet initialized
        print(f"Target Temp: {value}°C")
        self.worker.pending_temp = value
        self.worker.temp_pending = True

    def toggle_cooler(self):
        """Toggle cooler on/off (via worker thread)."""
        if self.cooler_is_on:
            self.cooler_is_on = False
            self.cooler_button.setText("Cooler OFF")
            print("[UI] Cooler -> OFF")
            self.worker.pending_cooler_on = False
        else:
            target = self.target_temp_spinbox.value()
            self.cooler_is_on = True
            self.cooler_button.setText("Cooler ON")
            print(f"[UI] Cooler -> ON, target {target}°C")
            self.worker.pending_cooler_on = True
            self.worker.pending_cooler_temp = target
        self.worker.cooler_pending = True

    def toggle_shutter(self):
        """Toggle shutter open/closed."""
        if self.shutter_is_open:
            self.shutter_is_open = False
            self.shutter_button.setText("Shutter CLOSED")
            print("[UI] Shutter -> CLOSED")
        else:
            self.shutter_is_open = True
            self.shutter_button.setText("Shutter OPEN")
            print("[UI] Shutter -> OPEN")

        # Tell worker to apply the shutter change during next restart cycle
        self.worker.pending_shutter_open = self.shutter_is_open
        self.worker.shutter_pending = True

    def _update_gain_range(self):
        """No-op. Gain range queries moved to worker thread to avoid thread-safety issues."""
        pass

    def start_cooler_shutdown(self):
        """Start gradual cooler shutdown procedure."""
        if self.shutdown_in_progress:
            print("Shutdown already in progress")
            return

        if not self.cooler_is_on:
            print("Cooler is already off")
            return

        self.shutdown_in_progress = True
        self.cooler_button.setText("Shutting down...")
        print("Starting gradual cooler shutdown (+10°C every 30s)")

        # Start the shutdown timer
        self.shutdown_timer = QTimer()
        self.shutdown_timer.timeout.connect(self._cooler_shutdown_step)
        self._cooler_shutdown_step()  # Do first step immediately
        self.shutdown_timer.start(30000)  # 30 seconds

    def _cooler_shutdown_step(self):
        """Execute one step of the cooler shutdown (via worker thread)."""
        # Check if worker completed the previous step
        if self.worker.shutdown_step_result is not None:
            current_temp, done = self.worker.shutdown_step_result
            self.worker.shutdown_step_result = None
            if done:
                self.shutdown_timer.stop()
                self.shutdown_timer = None
                self.cooler_is_on = False
                self.cooler_button.setText("Cooler OFF")
                self.shutdown_in_progress = False
                self.cooler_shutdown_complete = True
                print(f"Cooler shutdown complete at {current_temp:.1f}°C")
                return
        # Request next step from worker
        self.worker.shutdown_step_pending = True

    def toggle_crosshair(self):
        """Toggle crosshair overlay."""
        self.show_crosshair = not self.show_crosshair
        self.crosshair_v.setVisible(self.show_crosshair)
        self.crosshair_h.setVisible(self.show_crosshair)

    def toggle_bullseye(self):
        """Toggle bullseye overlay (circles + cross)."""
        self.show_bullseye = not self.show_bullseye
        for item in self.bullseye_items:
            item.setVisible(self.show_bullseye)
        self.bullseye_cross_v.setVisible(self.show_bullseye)
        self.bullseye_cross_h.setVisible(self.show_bullseye)

    def toggle_denoise(self):
        """Toggle CIC filter (via worker thread)."""
        self.denoise = not self.denoise
        self.worker.pending_denoise = self.denoise
        self.worker.denoise_pending = True
        print(f"[UI] Denoise -> {'ON' if self.denoise else 'OFF'}")

    def toggle_hotpixel(self):
        """Toggle hot pixel filter."""
        self.filter_hot_pixels = not self.filter_hot_pixels
        print(f"Hot pixel filter: {'ON' if self.filter_hot_pixels else 'OFF'}")

    def toggle_average(self):
        """Toggle between live view and averaged view (last 20 frames)."""
        self.show_average = not self.show_average
        if not self.show_average:
            self._frame_buffer.clear()
        print(f"Display mode: {'AVERAGE (20 frames)' if self.show_average else 'LIVE'}")

    def toggle_dark(self):
        """Toggle dark/bias subtraction."""
        if self.cal_dark is None:
            print("Dark subtract: No dark frame loaded")
            return
        self.apply_dark = not self.apply_dark
        print(f"Dark subtract: {'ON' if self.apply_dark else 'OFF'}")

    def toggle_flat(self):
        """Toggle flat field division."""
        if self.cal_flat_norm is None:
            print("Flat divide: No flat frame loaded")
            return
        self.apply_flat = not self.apply_flat
        print(f"Flat divide: {'ON' if self.apply_flat else 'OFF'}")

    def on_format_changed(self, index):
        """Handle format selection change."""
        self.save_as_ser = (index == 1)
        print(f"Save format: {'SER' if self.save_as_ser else 'FITS'}")

    def toggle_capture(self):
        """Toggle capture on/off."""
        if not self.capture_state:
            # Start or resume session
            if not self.session_active:
                self._start_session()

            self.capture_state = True
            self.capture_button.setText("Stop Capture")
            self.cnt = 0

            # Generate filename: ./<YYYY-MM-DD>/<prefix>_<HHMMSS>.ser
            if self.save_as_ser:
                fn = self._make_capture_filename()
                self.ser_writer = SerWriter(fn)
                self.current_capture_path = Path(fn)
                # Determine depth: 2 bytes for uint16
                depth = 2 if self.array.dtype == np.uint16 else 1
                self.ser_writer.set_sizes(self.sx, self.sy, depth)
                print(f"Recording SER: {fn}")
        else:
            self.capture_state = False
            self.capture_button.setText("Start Capture")

            # Close SER file if active
            if self.ser_writer is not None:
                self.ser_writer.close()
                frames = self.ser_writer.count
                print(f"SER closed: {frames} frames")

                # Log capture to session
                if self.session_active and hasattr(self, 'current_capture_path'):
                    size = self.current_capture_path.stat().st_size if self.current_capture_path.exists() else 0
                    self.session.log_capture(self.current_capture_path, int(frames), int(size))
                    print(f"[SESSION] Logged: {self.current_capture_path.name} ({frames} frames, {size/(1024*1024):.1f} MB)")

                self.ser_writer = None

    def _make_capture_filename(self):
        """Build path: ./<YYYY-MM-DD>/<prefix>_<HHMMSS>.ser"""
        prefix = (self.target_edit.text().strip() or "capture")
        now = datetime.now()
        date_dir = Path(now.strftime("%Y-%m-%d"))
        date_dir.mkdir(parents=True, exist_ok=True)
        time_str = now.strftime("%H%M%S")
        return str(date_dir / f"{prefix}_{time_str}.ser")

    def _roll_ser_file(self):
        """Close current SER file and start a new one."""
        if self.ser_writer is None:
            return

        # Close current file
        self.ser_writer.close()
        frames = self.ser_writer.count
        print(f"SER closed: {frames} frames")

        # Log to session
        if self.session_active and hasattr(self, 'current_capture_path'):
            size = self.current_capture_path.stat().st_size if self.current_capture_path.exists() else 0
            self.session.log_capture(self.current_capture_path, int(frames), int(size))
            print(f"[SESSION] Logged: {self.current_capture_path.name} ({frames} frames, {size/(1024*1024):.1f} MB)")

        # Reset frame counter
        self.cnt = 0

        # Open new file
        fn = self._make_capture_filename()
        self.ser_writer = SerWriter(fn)
        self.current_capture_path = Path(fn)
        depth = 2 if self.array.dtype == np.uint16 else 1
        self.ser_writer.set_sizes(self.sx, self.sy, depth)
        print(f"Recording SER: {fn}")

    def _start_session(self):
        """Start a new acquisition session."""
        target = self.target_edit.text().strip()
        filter_name = self.filter_edit.text().strip() or None

        # Update session manager base path from UI
        self.session.base_path = Path(self.data_dir_edit.text()).resolve()

        # Get camera settings for logging
        camera_settings = {
            "exposure": self.worker.exposure_time,
            "em_gain": self.worker.em_gain,
            "temperature": self.target_temp_spinbox.value(),
            "width": self.sx,
            "height": self.sy
        }

        session_dir = self.session.start_session(target, filter_name, camera_settings)
        self.session_active = True
        print(f"[SESSION] Started: {session_dir}")

    def _end_session(self, notes: str = ""):
        """End the current session."""
        if self.session_active:
            summary = self.session.end_session(notes)
            self.session_active = False
            print(f"[SESSION] Ended: {summary.get('total_frames', 0)} frames, {summary.get('total_size_mb', 0):.1f} MB")

    def apply_calibration(self, frame):
        """Apply dark subtraction and flat field correction."""
        result = frame.astype(np.float32)

        # Dark/bias subtraction
        if self.apply_dark and self.cal_dark is not None:
            result = result - self.cal_dark

        # Flat field division
        if self.apply_flat and self.cal_flat_norm is not None:
            result = result / self.cal_flat_norm

        return result.clip(0, 65535).astype(np.uint16)

    def handle_new_frame(self, frame):
        """Handle new frame from worker thread."""
        self.exposure_timer.stop()
        if frame is None:
            return

        # Apply calibration (dark subtraction and/or flat field)
        if self.apply_dark or self.apply_flat:
            frame = self.apply_calibration(frame)

        self.array = frame
        self.idx += 1

        # Add to averaging buffer if enabled
        if self.show_average:
            self._frame_buffer.append(frame.astype(np.float32))
            if len(self._frame_buffer) > self.avg_frame_count:
                self._frame_buffer.pop(0)

        # Calculate FPS
        t1 = time.perf_counter()
        if self.idx > 0:
            self.fps = self.idx / (t1 - self.t0)

        # Save if capturing
        if self.capture_state:
            self.cnt += 1
            self.batch_frames_captured += 1
            self.save_frame(frame)

            # Check batch capture completion
            if self.batch_capture_target > 0 and self.batch_frames_captured >= self.batch_capture_target:
                print(f"[BATCH] Captured {self.batch_frames_captured} frames - target reached")
                self.toggle_capture()
                self._batch_complete()
                return

            # Roll to new file after frame_per_file frames
            if self.cnt >= self.frame_per_file:
                if self.save_as_ser:
                    self._roll_ser_file()
                else:
                    self.toggle_capture()  # FITS: stop and restart

        # === Guiding hook: feed frame to guide pipeline ===
        if self.guide_active or self.guide_calibrating:
            self._guide_process_frame(frame)

        # Throttled display update - schedule if not already pending
        self._pending_frame = frame
        if not self._display_scheduled:
            self._display_scheduled = True
            QTimer.singleShot(67, self._do_display_update)  # ~15 FPS max

    def _do_display_update(self):
        """Deferred display update."""
        self._display_scheduled = False
        if self._pending_frame is not None:
            self.update_display()

    def save_frame(self, frame):
        """Save frame to file (FITS or SER depending on mode)."""
        # Add offset of 1000 to avoid negative values after calibration
        save_data = (frame.astype(np.int32) + 1000).clip(0, 65535).astype(np.uint16)

        # SER mode: append frame to open SER file
        if self.save_as_ser and self.ser_writer is not None:
            self.ser_writer.add_image(save_data)
            return

        # FITS mode: save individual files
        # Create directory for target (no leading dot)
        target = self.target_edit.text().strip() or "capture"
        data_dir = Path(self.data_dir_edit.text()).resolve()
        target_dir = data_dir / target
        target_dir.mkdir(parents=True, exist_ok=True)

        if not HAS_ASTROPY:
            fn = str(target_dir / f"{target}_{time.time_ns()}.npy")
            np.save(fn, save_data)
            print(f"Saved: {fn}")
            return

        fn = str(target_dir / f"{target}_{time.time_ns()}.fits")

        hdr = fits.Header()
        hdr['EXPTIME'] = self.exp_spinbox.value()
        hdr['EMGAIN'] = self.gain_spinbox.value()
        hdr['DATE-OBS'] = datetime.utcnow().isoformat()
        hdr['INSTRUME'] = self.camera.head_model
        hdr['CCD-TEMP'] = self.temperature
        hdr['XPIXSZ'] = self.camera.pixel_size[0]
        hdr['YPIXSZ'] = self.camera.pixel_size[1]
        hdr['PEDESTAL'] = (1000, 'Offset added to avoid negative values')

        fits.writeto(fn, save_data, hdr, overwrite=True)
        print(f"Saved: {fn}")

    def start_exposure_timer(self, duration):
        """Start exposure progress timer."""
        self.exposure_progress.setMaximum(int(duration * 10))
        self.exposure_progress.setValue(0)
        self.exposure_timer.start(100)

    def update_exposure_progress(self):
        """Update exposure progress bar."""
        current = self.exposure_progress.value()
        if current < self.exposure_progress.maximum():
            self.exposure_progress.setValue(current + 1)
        else:
            self.exposure_timer.stop()

    def update_temperature(self, sensor, target, ambient, volts, status):
        """Update temperature display."""
        self.temperature = sensor
        self.temp_status = status
        self.temp_label.setText(f"{sensor:.1f} °C ({status})")

    def update_display(self):
        """Update the image display and stats."""
        if self.array is None:
            return

        self._display_count += 1

        # Use averaged frame or live frame
        if self.show_average and len(self._frame_buffer) > 0:
            # Compute average of buffered frames
            avg = np.mean(self._frame_buffer, axis=0)
            display_array = avg.astype(np.uint16)
        else:
            display_array = self.array

        # Optional hot pixel filtering (skip some frames to reduce load)
        if self.filter_hot_pixels and self._display_count % 2 == 0:
            display_array = filter_outliers_simple(
                display_array.astype(np.float64), sigma_threshold=4.0, in_place=False
            ).astype(np.uint16)

        # Update main image (rotate/flip for correct orientation)
        self.imv.setImage(
            np.rot90(display_array, k=-1),
            autoRange=False,
            autoLevels=False,
            autoHistogramRange=False
        )

        # Auto-level on first frame or if requested
        if self._first_frame or self.auto_level:
            vmin = np.percentile(display_array, 3)
            vmax = np.percentile(display_array, 97)
            hi = vmax * 1.5
            # Avoid degenerate range on uniform frames
            if hi - vmin < 1.0:
                hi = vmin + 1.0
            self.imv.setLevels(vmin, hi)
            self._first_frame = False
            self.auto_level = False

        # Find brightest spot using tracked search
        star_x, star_y, _ = self.star_finder.find_high_value_element(display_array)
        self.pos.setX(star_x)
        self.pos.setY(star_y)
        self.pos = self._clip_pos(self.pos)

        # Extract subregion for zoom view
        x, y = int(self.pos.x()), int(self.pos.y())
        sub = display_array[
            y - self.EDGE:y + self.EDGE,
            x - self.EDGE:x + self.EDGE
        ].copy()

        # Calculate stats
        self.min_val = int(np.min(sub))
        self.max_val = int(np.max(sub))

        # Calculate FWHM/HFD/RMS every frame
        self.rms = np.std(display_array)
        fwhm_result = fit_gauss_circular(sub)
        # Debug: check what fit_gauss_circular returns
        if self._display_count % 30 == 0:
            height = self.max_val - self.min_val
            print(f"[FWHM] sub shape={sub.shape}, min={self.min_val}, max={self.max_val}, height={height}, result={fwhm_result}", flush=True)
        # fit_gauss_circular returns 0 (int) on low signal, 0.0 on fit failure, or fwhm (float)
        self.fwhm = float(fwhm_result) if fwhm_result else 0.0
        self.hfd = compute_hfd(sub)

        # Update stats labels
        self.stats_label1.setText(
            f"FWHM: {self.fwhm:.2f}  HFD: {self.hfd:.2f}  "
            f"Min: {self.min_val}  Max: {self.max_val}"
        )
        self.stats_label2.setText(
            f"RMS: {self.rms:.1f}  FPS: {self.fps:.2f}  Frame: {self.cnt}"
        )

        # Update scope RA/Dec (every ~30 frames to avoid slowdown)
        self._scope_update_counter += 1
        if self._scope_update_counter >= 30:
            self._scope_update_counter = 0
            if self.scope and self.scope.is_connected():
                try:
                    radec = self.scope.GetRaDec()
                    ra, dec = float(radec[0]), float(radec[1])
                except (IndexError, ValueError, SkyxConnectionError):
                    ra, dec = None, None
                if ra is not None and dec is not None:
                    # Convert RA from hours to H:M:S
                    ra_h = int(ra)
                    ra_m = int((ra - ra_h) * 60)
                    ra_s = ((ra - ra_h) * 60 - ra_m) * 60
                    # Convert Dec to D:M:S
                    dec_sign = '+' if dec >= 0 else '-'
                    dec_abs = abs(dec)
                    dec_d = int(dec_abs)
                    dec_m = int((dec_abs - dec_d) * 60)
                    dec_s = ((dec_abs - dec_d) * 60 - dec_m) * 60
                    self.scope_label.setText(
                        f"RA: {ra_h:02d}h{ra_m:02d}m{ra_s:04.1f}s  "
                        f"Dec: {dec_sign}{dec_d:02d}°{dec_m:02d}'{dec_s:04.1f}\""
                    )
                else:
                    self.scope_label.setText("Scope: no data")
            else:
                self.scope_label.setText("Scope: disconnected")

        # Update zoom view
        self._update_zoom_view(sub)

    def _clip_pos(self, pos):
        """Clip position to valid range."""
        x = max(self.EDGE, min(self.sx - self.EDGE, pos.x()))
        y = max(self.EDGE, min(self.sy - self.EDGE, pos.y()))
        return QPoint(int(x), int(y))

    def _update_zoom_view(self, sub):
        """Update the zoom view with the subregion and FWHM/HFD overlay."""
        # Normalize for display
        sub_disp = sub.astype(np.float32)
        sub_disp = sub_disp - self.min_val
        max_range = self.max_val - self.min_val
        if max_range > 0:
            sub_disp = sub_disp * (65535.0 / max_range)
        sub_disp = np.clip(sub_disp, 0, 65535).astype(np.uint16)

        # Resize for display
        if HAS_CV2:
            sub_resized = cv2.resize(sub_disp, (256, 256), interpolation=cv2.INTER_NEAREST)
        else:
            # Use scipy zoom
            zoom_factor = 256 / sub_disp.shape[0]
            sub_resized = zoom(sub_disp, zoom_factor, order=0).astype(np.uint16)

        # Convert to QPixmap
        h, w = sub_resized.shape
        qimg = QImage(sub_resized.data, w, h, w * 2, QImage.Format_Grayscale16)
        pixmap = QPixmap.fromImage(qimg)

        # Draw FWHM/HFD overlay
        painter = QtGui.QPainter(pixmap)
        painter.setPen(QtGui.QColor(0, 255, 0))  # Green text
        font = painter.font()
        font.setPointSize(10)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(5, 15, f"FWHM: {self.fwhm:.1f}")
        painter.drawText(5, 30, f"HFD: {self.hfd:.1f}")
        painter.end()

        self.zoom_view.setPixmap(pixmap)

    def mainloop(self):
        """Main event loop."""
        app = QtWidgets.QApplication.instance()
        app.exec_()

    def _load_config(self):
        """Load saved configuration (target temp, cooler state)."""
        self._saved_target_temp = -60  # Default
        self._saved_cooler_on = False
        try:
            if CONFIG_FILE.exists():
                with open(CONFIG_FILE, 'r') as f:
                    config = json.load(f)
                self._saved_target_temp = config.get('target_temp', -60)
                self._saved_cooler_on = config.get('cooler_on', False)
                print(f"[CONFIG] Loaded: target={self._saved_target_temp}°C, cooler={'ON' if self._saved_cooler_on else 'OFF'}", flush=True)
            else:
                print(f"[CONFIG] No config file found at {CONFIG_FILE}", flush=True)
        except Exception as e:
            print(f"[CONFIG] Could not load config: {e}", flush=True)

    def _save_config(self):
        """Save current configuration."""
        try:
            config = {
                'target_temp': self.target_temp_spinbox.value(),
                'cooler_on': self.cooler_is_on and not self.cooler_shutdown_complete
            }
            with open(CONFIG_FILE, 'w') as f:
                json.dump(config, f)
            print(f"Saved config: target={config['target_temp']}°C, cooler={'ON' if config['cooler_on'] else 'OFF'}")
        except Exception as e:
            print(f"Could not save config: {e}")

    def _restore_cooler_state(self):
        """Restore cooler state from saved config (called before worker starts, direct camera calls)."""
        print(f"[COOLER] Restoring state: saved_on={self._saved_cooler_on}, saved_temp={self._saved_target_temp}", flush=True)

        # Set target temperature from saved config (block signal to avoid triggering on_target_temp_changed)
        self.target_temp_spinbox.blockSignals(True)
        self.target_temp_spinbox.setValue(self._saved_target_temp)
        self.target_temp_spinbox.blockSignals(False)

        # Direct camera calls — worker not running yet, no thread collision
        self.camera.set_temperature(self._saved_target_temp)
        time.sleep(0.1)

        if self._saved_cooler_on:
            self.camera.cooler_on()
            self.cooler_is_on = True
            self.cooler_button.setText("Cooler ON")
            print(f"[COOLER] Cooler ON, target {self._saved_target_temp}°C", flush=True)

    def _apply_startup_options(self):
        """Apply command line options after UI is ready."""
        args = self.args

        # Display overlays
        if getattr(args, 'crosshair', False):
            self.toggle_crosshair()
        if getattr(args, 'bullseye', False):
            self.toggle_bullseye()

        # Frame averaging
        avg_count = getattr(args, 'average', 0)
        if avg_count > 0:
            self.avg_frame_count = avg_count
            self.show_average = True
            print(f"Frame averaging: ON ({avg_count} frames)")

        # Hot pixel filter
        if getattr(args, 'hot_pixel_filter', False):
            self.filter_hot_pixels = True
            print("Hot pixel filter: ON")

        # Output format
        if getattr(args, 'ser', False):
            self.save_as_ser = True
            self.format_combo.setCurrentIndex(1)
            print("Output format: SER")

        # Print startup status
        status = []
        if self.apply_dark:
            status.append("dark")
        if self.apply_flat:
            status.append("flat")
        if status:
            print(f"Processing pipeline: {' → '.join(status)}")

        # Batch capture mode
        if self.batch_capture_target > 0:
            print(f"[BATCH] Target: {self.batch_capture_target} frames")
            if self.batch_wait_temp:
                print("[BATCH] Waiting for temperature to stabilize...")
                QTimer.singleShot(1000, self._check_temp_for_batch)
            elif self.batch_auto_start:
                print("[BATCH] Auto-starting capture...")
                QTimer.singleShot(500, self._start_batch_capture)
        elif self.batch_auto_start:
            print("[BATCH] Auto-starting capture (no frame limit)...")
            QTimer.singleShot(500, self.toggle_capture)

    def _check_temp_for_batch(self):
        """Check if temperature is stable before starting batch capture."""
        # Use temperature from worker's periodic updates (no direct camera call)
        temp = self.temperature
        target = self.target_temp_spinbox.value()

        # Consider stable if within 2 degrees or status indicates stable
        if abs(temp - target) <= 2 or self.temp_status == "Stabilized":
            print(f"[BATCH] Temperature stable at {temp:.1f}°C")
            self.batch_temp_ready = True
            if self.batch_auto_start:
                self._start_batch_capture()
        else:
            print(f"[BATCH] Waiting... {temp:.1f}°C (target: {target}°C)")
            QTimer.singleShot(5000, self._check_temp_for_batch)

    def _start_batch_capture(self):
        """Start capture for batch mode."""
        if not self.capture_state:
            print(f"[BATCH] Starting capture of {self.batch_capture_target} frames")
            self.toggle_capture()

    def _batch_complete(self):
        """Called when batch capture is complete."""
        print(f"[BATCH] Capture complete: {self.batch_frames_captured} frames saved")

        # End session
        if self.session_active:
            self._end_session()

        print("[BATCH] Closing application...")
        # Schedule application quit
        QTimer.singleShot(500, self.win.close)

    # ========================================================================
    # Guiding (auto-guiding via TheSkyX)
    # ========================================================================

    def _guide_centroid(self, stack):
        """Sub-pixel centroid of brightest star in stack image (background-subtracted).

        Returns (cy, cx, snr) or None if no usable star is found.
        """
        # Find rough peak
        smooth = gaussian_filter(stack.astype(float), sigma=2)
        py, px = np.unravel_index(np.argmax(smooth), smooth.shape)
        # Centroid in a box around the peak
        BOX = 16
        h, w = stack.shape
        y0, y1 = max(0, py - BOX), min(h, py + BOX + 1)
        x0, x1 = max(0, px - BOX), min(w, px + BOX + 1)
        sub = stack[y0:y1, x0:x1].astype(float)
        # Background and noise from border pixels
        border = np.concatenate([sub[0, :], sub[-1, :], sub[:, 0], sub[:, -1]])
        bg = np.median(border)
        # Robust noise estimate via MAD (median absolute deviation)
        noise = 1.4826 * np.median(np.abs(border - bg))
        if noise < 1.0:
            noise = 1.0  # floor to avoid div/0 on uniform frames
        peak = sub.max() - bg
        snr = peak / noise
        # Reject if star is not sufficiently above noise
        if snr < self.guide_min_snr:
            print(f"[GUIDE] Star not detected (peak={peak:.0f}, noise={noise:.1f}, snr={snr:.1f})", flush=True)
            return None
        sub_bg = np.maximum(sub - bg, 0)
        total = sub_bg.sum()
        if total <= 0:
            return None
        yy, xx = np.indices(sub_bg.shape, dtype=float)
        cy = (yy * sub_bg).sum() / total + y0
        cx = (xx * sub_bg).sum() / total + x0
        return cy, cx, snr

    def _guide_reset_stack(self):
        self._guide_stack = None
        self._guide_stack_n = 0

    def _guide_process_frame(self, frame):
        """Accumulate frames into a stack; trigger guide step when stack is ready."""
        # Settle delay (after a jog) — drop these frames
        if self._guide_settle_n > 0:
            self._guide_settle_n -= 1
            return

        if self._guide_stack is None:
            self._guide_stack = frame.astype(np.float32).copy()
            self._guide_stack_n = 1
        else:
            self._guide_stack += frame.astype(np.float32)
            self._guide_stack_n += 1

        if self._guide_stack_n < self.guide_stack_count:
            return

        # Stack ready — measure
        stack = self._guide_stack / self._guide_stack_n
        result = self._guide_centroid(stack)
        self._guide_reset_stack()

        if result is None:
            self._update_guide_label("Star lost (low SNR), skipping")
            return
        cy, cx, snr = result

        if self.guide_calibrating:
            self._guide_calibrate_step(cy, cx)
        elif self.guide_active:
            self._guide_correct(cy, cx)

    def _guide_calibrate_step(self, cy, cx):
        """State machine for calibration. Steps:
           0: Record reference position, jog East, set settle.
           1: Record post-East position, jog West (return), set settle.
           2: Record post-return position, jog North, set settle.
           3: Record post-North position, jog South (return), set settle.
           4: Compute calibration matrix, save, finish.
        """
        D = self.guide_jog_arcsec
        step = self.guide_cal_step
        print(f"[GUIDE] Calibration step {step}: position ({cy:.2f}, {cx:.2f})", flush=True)

        if step == 0:
            self._guide_cal_data['ref'] = (cy, cx)
            self._guide_jog_arcsec_safe(D, 0)  # East
            self._guide_settle_n = self.guide_settle_frames
            self.guide_cal_step = 1
        elif step == 1:
            self._guide_cal_data['east'] = (cy, cx)
            self._guide_jog_arcsec_safe(-D, 0)  # West (return)
            self._guide_settle_n = self.guide_settle_frames
            self.guide_cal_step = 2
        elif step == 2:
            self._guide_cal_data['ret_ew'] = (cy, cx)
            self._guide_jog_arcsec_safe(0, D)  # North
            self._guide_settle_n = self.guide_settle_frames
            self.guide_cal_step = 3
        elif step == 3:
            self._guide_cal_data['north'] = (cy, cx)
            self._guide_jog_arcsec_safe(0, -D)  # South (return)
            self._guide_settle_n = self.guide_settle_frames
            self.guide_cal_step = 4
        elif step == 4:
            self._guide_cal_data['ret_ns'] = (cy, cx)
            self._guide_finalize_calibration()

    def _guide_finalize_calibration(self):
        """Compute calibration matrix from collected positions."""
        ref = self._guide_cal_data['ref']
        east = self._guide_cal_data['east']
        north = self._guide_cal_data['north']
        D = self.guide_jog_arcsec

        # Pixels per arcsec for each mount axis
        # East jog: column 1 of matrix (RA column)
        dx_ra = (east[1] - ref[1]) / D  # pixel x change per arcsec RA
        dy_ra = (east[0] - ref[0]) / D  # pixel y change per arcsec RA
        # North jog: column 2 of matrix (DEC column)
        dx_dec = (north[1] - ref[1]) / D
        dy_dec = (north[0] - ref[0]) / D

        M = np.array([[dx_ra, dx_dec],
                      [dy_ra, dy_dec]])

        det = np.linalg.det(M)
        if abs(det) < 1e-6:
            print(f"[GUIDE] Calibration FAILED: matrix is singular (det={det:.3e})", flush=True)
            self.guide_calibrating = False
            self.guide_cal_step = 0
            self._update_guide_label("Calibration FAILED (singular)")
            return

        self.guide_calibration = M
        self.guide_ref_pos = ref
        self.guide_calibrating = False
        self.guide_cal_step = 0

        scale_ra = np.sqrt(dx_ra**2 + dy_ra**2)   # pixels per arcsec, RA axis
        scale_dec = np.sqrt(dx_dec**2 + dy_dec**2)
        angle = np.degrees(np.arctan2(dy_ra, dx_ra))
        print(f"[GUIDE] Calibration done: ref=({ref[0]:.2f},{ref[1]:.2f}) "
              f"RA scale={scale_ra:.3f} px/arcsec, DEC scale={scale_dec:.3f} px/arcsec, "
              f"angle={angle:.1f} deg", flush=True)
        self._save_guide_calibration()
        self._update_guide_label(f"Calibrated: {scale_ra:.2f} px/arcsec")

    def _guide_correct(self, cy, cx):
        """Compute correction from current position vs reference."""
        if self.guide_calibration is None:
            return
        # First measurement after guide start: capture reference
        if getattr(self, '_guide_need_ref', False) or self.guide_ref_pos is None:
            self.guide_ref_pos = (cy, cx)
            self.drizzle_origin_pos = (cy, cx)
            self.drizzle_last_time = time.time()
            self._guide_need_ref = False
            print(f"[GUIDE] Reference position captured: ({cy:.2f}, {cx:.2f})", flush=True)
            self._update_guide_label(f"Guiding: ref=({cy:.1f},{cx:.1f})")
            return
        # Cooldown
        now = time.time()
        if now - self.guide_last_correction_time < self.guide_interval_sec:
            return

        # Drizzle: update target position periodically
        if self.drizzle_enabled and self.drizzle_origin_pos is not None:
            if now - self.drizzle_last_time >= self.drizzle_interval_sec:
                # Random offset uniformly distributed in a disk of radius drizzle_radius_px
                r = self.drizzle_radius_px * np.sqrt(np.random.random())
                theta = 2 * np.pi * np.random.random()
                dy = r * np.sin(theta)
                dx = r * np.cos(theta)
                oy, ox = self.drizzle_origin_pos
                self.guide_ref_pos = (oy + dy, ox + dx)
                self.drizzle_last_time = now
                print(f"[GUIDE] Drizzle target -> offset=({dy:+.2f},{dx:+.2f}) px", flush=True)

        ry, rx = self.guide_ref_pos
        dy_pix = cy - ry
        dx_pix = cx - rx

        # Solve M [d_ra, d_dec]^T = [dx_pix, dy_pix]^T
        try:
            d = np.linalg.solve(self.guide_calibration, np.array([dx_pix, dy_pix]))
        except np.linalg.LinAlgError as e:
            print(f"[GUIDE] solve error: {e}", flush=True)
            return
        d_ra, d_dec = d[0], d[1]

        drift_arcsec = np.sqrt(d_ra**2 + d_dec**2)
        if drift_arcsec < self.guide_min_correction:
            self._update_guide_label(f"drift={drift_arcsec:.2f}\" (below threshold)")
            return

        # Clamp large corrections
        if drift_arcsec > self.guide_max_correction:
            scale = self.guide_max_correction / drift_arcsec
            d_ra *= scale
            d_dec *= scale
            print(f"[GUIDE] Large drift {drift_arcsec:.2f}\" clamped to {self.guide_max_correction:.1f}\"", flush=True)

        # Correct by jogging in the OPPOSITE direction of the drift
        self._guide_jog_arcsec_safe(-d_ra, -d_dec)
        self.guide_last_correction_time = now
        # Settle after correction so we don't measure the move
        self._guide_settle_n = self.guide_settle_frames
        print(f"[GUIDE] Drift dx={dx_pix:.2f}px dy={dy_pix:.2f}px -> "
              f"correction RA={-d_ra:.2f}\" DEC={-d_dec:.2f}\"", flush=True)
        self._update_guide_label(
            f"drift={drift_arcsec:.2f}\" corr RA={-d_ra:+.2f}\" DEC={-d_dec:+.2f}\"")

    def _guide_jog_arcsec_safe(self, d_ra, d_dec):
        """Wrap scope.jog with safety checks. Inputs in arcsec."""
        if self.scope is None:
            print("[GUIDE] Scope not connected, jog skipped", flush=True)
            return
        try:
            # skyx.jog takes arcsec (clamped to ±9.9 internally)
            self.scope.jog(d_ra, d_dec)
        except Exception as e:
            print(f"[GUIDE] Jog error: {e}", flush=True)

    def start_guide_calibration(self):
        if self.guide_calibrating:
            print("[GUIDE] Calibration already in progress", flush=True)
            return
        if self.scope is None:
            print("[GUIDE] Scope not connected, cannot calibrate", flush=True)
            return
        print("[GUIDE] Starting calibration. Ensure a single bright star is in field.", flush=True)
        self.guide_calibrating = True
        self.guide_active = False  # disable guiding during calibration
        self.guide_cal_step = 0
        self._guide_cal_data = {}
        self._guide_reset_stack()
        self._guide_settle_n = 0
        self._update_guide_label("Calibrating: step 0 (ref position)")

    def toggle_guiding(self):
        if self.guide_calibrating:
            print("[GUIDE] Cannot toggle guide during calibration", flush=True)
            return
        if self.guide_active:
            self.guide_active = False
            print("[GUIDE] Guiding STOPPED", flush=True)
            self._update_guide_label("Guiding stopped")
            self.guide_button.setText("Start Guiding")
        else:
            if self.guide_calibration is None:
                print("[GUIDE] No calibration available, run Calibrate first", flush=True)
                return
            if self.scope is None:
                print("[GUIDE] Scope not connected", flush=True)
                return
            # Capture a fresh reference at the current position
            self.guide_ref_pos = None  # will be set by next stack
            self._guide_reset_stack()
            self._guide_settle_n = 0
            self.guide_active = True
            self.guide_last_correction_time = 0  # allow immediate first correction
            print("[GUIDE] Guiding STARTED", flush=True)
            self._update_guide_label("Guiding started, capturing reference...")
            self.guide_button.setText("Stop Guiding")
            # Override _guide_correct to capture ref on first measurement
            self._guide_need_ref = True

    def _save_guide_calibration(self):
        """Save calibration matrix to JSON. Reference position is per-session, not saved."""
        if self.guide_calibration is None:
            return
        try:
            data = {
                'matrix': self.guide_calibration.tolist(),
                'jog_arcsec': self.guide_jog_arcsec,
            }
            with open(self.guide_cal_file, 'w') as f:
                json.dump(data, f)
            print(f"[GUIDE] Calibration saved to {self.guide_cal_file}", flush=True)
        except Exception as e:
            print(f"[GUIDE] Save calibration failed: {e}", flush=True)

    def _load_guide_calibration(self):
        """Load calibration matrix from JSON. Reference position is captured per-session."""
        try:
            if self.guide_cal_file.exists():
                with open(self.guide_cal_file, 'r') as f:
                    data = json.load(f)
                self.guide_calibration = np.array(data['matrix'])
                print(f"[GUIDE] Calibration matrix loaded from {self.guide_cal_file}", flush=True)
        except Exception as e:
            print(f"[GUIDE] Load calibration failed: {e}", flush=True)

    def _update_guide_label(self, text):
        if hasattr(self, 'guide_label') and self.guide_label is not None:
            self.guide_label.setText(f"Guide: {text}")

    def toggle_drizzle(self):
        self.drizzle_enabled = not self.drizzle_enabled
        if self.drizzle_enabled:
            # Anchor drizzle origin to current ref (if any)
            if self.guide_ref_pos is not None:
                self.drizzle_origin_pos = self.guide_ref_pos
            self.drizzle_last_time = time.time()
            print(f"[GUIDE] Drizzle ON (radius={self.drizzle_radius_px}px, "
                  f"every {self.drizzle_interval_sec:.0f}s)", flush=True)
            self.drizzle_button.setText("Drizzle ON")
        else:
            # Restore original target if we had moved it
            if self.drizzle_origin_pos is not None:
                self.guide_ref_pos = self.drizzle_origin_pos
            print("[GUIDE] Drizzle OFF", flush=True)
            self.drizzle_button.setText("Drizzle OFF")

    def _cleanup(self):
        """Cleanup on exit."""
        # Save config before exiting (preserves cooler state unless shutdown was done)
        self._save_config()

        # Stop shutdown timer if running
        if self.shutdown_timer is not None:
            self.shutdown_timer.stop()
            self.shutdown_timer = None

        # Close SER file if recording
        if self.ser_writer is not None:
            self.ser_writer.close()
            print(f"SER closed on exit: {self.ser_writer.count} frames")
            self.ser_writer = None

        # End session if active
        if self.session_active:
            self._end_session()

        # Note: We do NOT turn off the cooler here - it keeps running
        # Only gradual shutdown turns it off

        if self.worker.running:
            print("[UI] Stopping worker...")
            self.worker.stop_capture()
            # Worker loop checks running every ~5ms and calls abort_acquisition() on exit
            self.thread.quit()
            if not self.thread.wait(5000):
                print("[UI] Worker thread did not stop in 5s, continuing anyway")
            else:
                print("[UI] Worker stopped")


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Andor iXon Ultra 888 Camera UI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Keyboard shortcuts:
  D        Toggle dark subtraction
  F        Toggle flat field division
  Space    Start/stop capture
  Ctrl+A   Auto-level display
  Ctrl+B   Toggle bullseye overlay
  Ctrl+C   Toggle crosshair overlay
  Ctrl+G   Toggle frame averaging
  Ctrl+H   Toggle hot pixel filter
  Ctrl+N   Toggle CIC filter
  Ctrl+T   Toggle cooler
"""
    )

    # Basic camera settings
    parser.add_argument("-f", "--filename", type=str, default="ixon_",
                        help="Base filename for captures (default: ixon_)")
    parser.add_argument("-exp", type=float, default=0.001,
                        help="Exposure time in seconds (default: 0.1)")
    parser.add_argument("-gain", type=int, default=1000,
                        help="EM gain DAC value (0-4095) (default: 1000)")
    parser.add_argument("-count", type=int, default=100,
                        help="Number of frames to capture per file (default: 100)")
    parser.add_argument("-temp", type=int, default=-60,
                        help="Target temperature in Celsius (default: -60)")
    parser.add_argument("--fast", action="store_true",
                        help="Use maximum readout speed (30 MHz HS, fastest VS, +2 VS amplitude)")
    parser.add_argument("--vs-amp", type=int, default=None, metavar="N",
                        help="Vertical clock amplitude index (0=Normal, 1=+1, 2=+2, etc.)")
    parser.add_argument("-sim", "--simulate", action="store_true",
                        help="Force simulated camera")

    # Calibration options
    parser.add_argument("--dark", action="store_true",
                        help="Enable dark/bias subtraction on startup")
    parser.add_argument("--no-dark", action="store_true",
                        help="Disable dark/bias subtraction on startup")
    parser.add_argument("--flat", action="store_true",
                        help="Enable flat field division on startup")
    parser.add_argument("--no-flat", action="store_true",
                        help="Disable flat field division on startup")
    parser.add_argument("--dark-file", type=str, default=None,
                        help="Path to dark/bias FITS file (overrides config)")
    parser.add_argument("--flat-file", type=str, default=None,
                        help="Path to flat field FITS file (overrides config)")

    # Display options
    parser.add_argument("--crosshair", action="store_true",
                        help="Show crosshair overlay on startup")
    parser.add_argument("--bullseye", action="store_true",
                        help="Show bullseye overlay on startup")
    parser.add_argument("--average", type=int, default=0, metavar="N",
                        help="Enable frame averaging with N frames (default: off)")
    parser.add_argument("--hot-pixel-filter", action="store_true",
                        help="Enable hot pixel filter on startup")

    # Output format
    parser.add_argument("--ser", action="store_true",
                        help="Use SER format instead of FITS for capture")

    # Session/data management
    parser.add_argument("--target", type=str, default="noname_target",
                        help="Target name (e.g., M42, NGC7000)")
    parser.add_argument("--filter", type=str, default="",
                        help="Filter name (e.g., Ha, OIII, L)")
    parser.add_argument("--data-dir", type=str, default=".",
                        help="Base directory for data (default: current dir)")
    parser.add_argument("--ratio", type=float, default=1.0,
                        help="Center crop ratio (0.5 = center 50%%, 1.0 = full frame)")

    # Batch/scripted capture mode
    parser.add_argument("--capture", type=int, default=220000, metavar="N",
                        help="Capture N total frames then exit (default: 220000)")
    parser.add_argument("--auto-start", action="store_true",
                        help="Start capturing immediately on startup")
    parser.add_argument("--wait-temp", action="store_true",
                        help="Wait for temperature to stabilize before capturing")

    args = parser.parse_args()

    # Use the QApplication created at module level (required for pyqtgraph)
    app = _app

    # Get camera (real or simulated)
    camera = get_camera(simulate=args.simulate)

    # Configure camera (with brief delays to let I2C settle)
    camera.set_exposure_time(args.exp)
    camera.set_output_amplifier(0)  # EM amplifier
    camera.set_hs_speed(HS, 0)  # index=1 (20 MHz), EM amp
    camera.set_em_gain_mode(1)  # 12-bit DAC (0-4095)
    camera.set_preamp_gain(1)  # 2x preamp
    camera.set_vs_speed(0)  # VS speed index 1

    #camera.optimize_readout_speed(use_em_amplifier=True)

    # Create and run UI
    ui = AndorUI(camera, args)

    try:
        ui.mainloop()
    finally:
        # Set cooler mode based on whether we did a proper shutdown
        if ui.cooler_shutdown_complete:
            camera.set_cooler_mode(False)
            print("Camera closing (cooler was shut down)", flush=True)
        else:
            # Always keep cooler running after ShutDown (matches old behavior)
            camera.set_cooler_mode(True)
            print("Camera closing (cooler will stay on)", flush=True)
        camera.close_shutter()
        print("b4 close", flush=True)
        camera.close()
        print("[MAIN] Camera closed", flush=True)
