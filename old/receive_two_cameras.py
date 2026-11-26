"""
BINgo - Two Laptop UDP Receiver

Receives detection coordinates from:
- Camera 0 / Laptop A
- Camera 1 / Laptop B

This is NOT triangulation yet.
It only confirms that both cameras are detecting the ball
and sending live measurements successfully.
"""

import socket
import json
import time

PORT = 5005

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.bind(("", PORT))
sock.settimeout(0.2)

latest = {
    0: None,
    1: None
}

print("========================================")
print(" BINgo Two-Camera Receiver")
print("========================================")
print(f"Listening on UDP port {PORT}")
print("Press Ctrl+C to stop.")
print("========================================\n")

try:
    while True:
        try:
            data, address = sock.recvfrom(4096)
            message = json.loads(data.decode("utf-8"))

            cam_id = message["camera_id"]
            latest[cam_id] = {
                "message": message,
                "received_at": time.time(),
                "ip": address[0]
            }

        except socket.timeout:
            pass

        # Clear terminal display
        print("\033[2J\033[H", end="")

        print("========================================")
        print(" BINgo Two-Camera Live Status")
        print("========================================")

        for cam_id in [0, 1]:
            item = latest[cam_id]

            if item is None:
                print(f"\nCamera {cam_id}: NO MESSAGES YET")
                continue

            msg = item["message"]
            age_ms = (time.time() - item["received_at"]) * 1000

            if msg["detected"]:
                print(
                    f"\nCamera {cam_id}: BALL DETECTED"
                    f"\n  From IP:     {item['ip']}"
                    f"\n  Pixel:       u={msg['u']}, v={msg['v']}"
                    f"\n  Confidence:  {msg['confidence']:.2f}"
                    f"\n  Message age: {age_ms:.0f} ms"
                )
            else:
                print(
                    f"\nCamera {cam_id}: no ball"
                    f"\n  From IP:     {item['ip']}"
                    f"\n  Message age: {age_ms:.0f} ms"
                )

        print("\n========================================")
        print("This verifies detection + Wi-Fi messaging.")
        print("It is not 3D triangulation yet.")

except KeyboardInterrupt:
    print("\nStopping receiver.")

finally:
    sock.close()