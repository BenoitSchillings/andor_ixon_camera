#!/usr/bin/env python3
"""Standalone cooler control tool. Run before andor_ui to start cooling."""

import argparse
import time
import sys

from andor import get_camera, ErrorCode


def main():
    parser = argparse.ArgumentParser(description="Set cooler temperature and monitor")
    parser.add_argument("--temp", type=int, default=-80, help="Target temperature (default: -80)")
    parser.add_argument("--duration", type=int, default=300, help="Monitor duration in seconds (default: 300)")
    parser.add_argument("--simulate", action="store_true", help="Use simulated camera")
    args = parser.parse_args()

    camera = get_camera(simulate=args.simulate)

    print(f"Setting target temperature to {args.temp}°C")
    camera.set_temperature(args.temp)
    camera.cooler_on()
    camera.set_temperature(args.temp)
    camera.set_cooler_mode(True)
    print(f"Cooler ON, target {args.temp}°C, maintain mode enabled")

    status_map = {
        ErrorCode.DRV_TEMPERATURE_OFF: "Off",
        ErrorCode.DRV_TEMPERATURE_STABILIZED: "Stabilized",
        ErrorCode.DRV_TEMPERATURE_NOT_STABILIZED: "Cooling...",
        ErrorCode.DRV_TEMPERATURE_NOT_REACHED: "Cooling...",
        ErrorCode.DRV_TEMPERATURE_DRIFT: "Drift",
    }

    print(f"\nMonitoring for {args.duration}s (Ctrl+C to stop early)\n")
    start = time.time()
    try:
        while time.time() - start < args.duration:
            temp, status = camera.get_temperature()
            elapsed = int(time.time() - start)
            label = status_map.get(status, "Unknown")
            print(f"[{elapsed:3d}s] Sensor: {temp:.1f}°C  Target: {args.temp}°C  Status: {label}")
            time.sleep(2)
    except KeyboardInterrupt:
        print("\nStopped by user")

    print("\nExiting (no ShutDown — cooler keeps running)")
    # Don't call camera.close() — ShutDown resets the cooler even with maintain mode


if __name__ == "__main__":
    main()
