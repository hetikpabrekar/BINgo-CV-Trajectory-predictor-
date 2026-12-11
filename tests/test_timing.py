"""Regression tests for timing-offset uncertainty passed to the tracker."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from live_tracker_split import load_timing


class TimingUncertaintyTests(unittest.TestCase):
    def write_timing_file(self, payload):
        temp = tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False)
        with temp:
            json.dump(payload, temp)
        self.addCleanup(Path(temp.name).unlink, missing_ok=True)
        return temp.name

    def test_stable_offset_uses_standard_error_not_offset_magnitude(self):
        path = self.write_timing_file(
            {"offset_ms": 24.0, "sem_ms": 0.2, "drifting": False}
        )

        offset_s, uncertainty_s = load_timing(path, disabled=False)

        self.assertAlmostEqual(offset_s, 0.024)
        self.assertAlmostEqual(uncertainty_s, 0.0002)

    def test_drifting_offset_uses_half_drift_range_and_standard_error(self):
        path = self.write_timing_file(
            {
                "offset_ms": 20.0,
                "sem_ms": 0.3,
                "drift_range_ms": 12.0,
                "drifting": True,
            }
        )

        offset_s, uncertainty_s = load_timing(path, disabled=False)

        expected = np.hypot(0.0003, 0.006)
        self.assertAlmostEqual(offset_s, 0.020)
        self.assertAlmostEqual(uncertainty_s, expected)


if __name__ == "__main__":
    unittest.main()
