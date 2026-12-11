# OBS and camera diagnostics

This folder contains auxiliary camera/OBS troubleshooting scripts from the development workflow. The maintained run sequence is documented in the repository-root RUN_SHEET.md; these scripts are not required for normal BINgo operation.

## Contents

- diagnose_calibration.py — detailed residual analysis for the split-feed ChArUco calibration workflow.
- diagnose_joint_stereo.py and diagnose_stereo_calibration.py — earlier stereo reprojection diagnostics using the legacy calibration filenames and image-folder conventions.
- identify_cameras.py and test_obs_camera.py — enumerate camera devices using macOS AVFoundation.
- test_dual_capture.py — early two-device capture smoke test with fixed device indices.
- test_obs_connection.py — OBS WebSocket connectivity check.

## OBS WebSocket credential

Do not put the OBS WebSocket password in source code. Set it in the shell before running test_obs_connection.py:

```bash
export OBS_WEBSOCKET_PASSWORD='your-local-OBS-password'
python3 OBS/test_obs_connection.py
```

Optional overrides are OBS_WEBSOCKET_HOST and OBS_WEBSOCKET_PORT. The default host is localhost and the default port is 4455. The password must be configured in OBS Studio's WebSocket server settings.

Some scripts use hard-coded device indices, legacy file names, or platform-specific capture backends. Review their constants and calibration inputs before use; passing a syntax check does not guarantee compatibility with the current hardware.
