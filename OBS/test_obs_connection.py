"""Check the local OBS WebSocket connection.

Set OBS_WEBSOCKET_PASSWORD in the shell before running this diagnostic.
The OBS WebSocket server must be enabled in OBS settings.
"""

import os
import sys

import obsws_python as obs

HOST = os.environ.get("OBS_WEBSOCKET_HOST", "localhost")
PORT = int(os.environ.get("OBS_WEBSOCKET_PORT", "4455"))
PASSWORD = os.environ.get("OBS_WEBSOCKET_PASSWORD")

if not PASSWORD:
    sys.exit(
        "Set OBS_WEBSOCKET_PASSWORD to the OBS WebSocket password, then rerun."
    )

try:
    client = obs.ReqClient(
        host=HOST,
        port=PORT,
        password=PASSWORD,
        timeout=5,
    )
    version = client.get_version()
    print("Connected to OBS successfully!")
    print("OBS version:", version.obs_version)
    print("WebSocket version:", version.obs_web_socket_version)

    print("\nAvailable OBS inputs:")
    inputs = client.get_input_list()
    for item in inputs.inputs:
        print("-", item["inputName"], "|", item["inputKind"])
except Exception as exc:
    sys.exit(f"OBS connection failed: {exc}")
