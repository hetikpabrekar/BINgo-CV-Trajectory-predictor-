"""
Analyze CV Test Log
--------------------
Reads cv_test_log.csv (produced by cv_test_suite.py) and prints a summary
per test phase: detection rate, average confidence, jitter, average FPS,
and false-positive count.

Run:
    python analyze_cv_test.py
"""

import csv
from collections import defaultdict
import statistics

LOG_PATH = "cv_test_log.csv"

phases = defaultdict(list)

with open(LOG_PATH, newline="") as f:
    reader = csv.DictReader(f)
    for row in reader:
        phases[row["phase"]].append(row)

print(f"{'Phase':<24} {'Frames':>7} {'Det Rate':>9} {'Avg Conf':>9} {'Avg FPS':>8} {'Jitter (px)':>12}")
print("-" * 75)

for phase, rows in phases.items():
    n = len(rows)
    detected_rows = [r for r in rows if r["detected"] == "1"]
    det_rate = len(detected_rows) / n * 100 if n else 0
    avg_conf = statistics.mean([float(r["confidence"]) for r in detected_rows]) if detected_rows else 0
    avg_fps = statistics.mean([float(r["fps"]) for r in rows]) if rows else 0

    jitter = "-"
    if len(detected_rows) > 2:
        xs = [int(r["x"]) + int(r["w"]) / 2 for r in detected_rows]
        ys = [int(r["y"]) + int(r["h"]) / 2 for r in detected_rows]
        jitter_val = (statistics.pstdev(xs) + statistics.pstdev(ys)) / 2
        jitter = f"{jitter_val:.1f}"

    print(f"{phase:<24} {n:>7} {det_rate:>8.1f}% {avg_conf:>9.2f} {avg_fps:>8.1f} {jitter:>12}")

print()

if "false_positive_empty" in phases:
    fp_rows = phases["false_positive_empty"]
    fp_hits = [r for r in fp_rows if r["detected"] == "1"]
    print(f"False positives: {len(fp_hits)} out of {len(fp_rows)} empty-room frames "
          f"({len(fp_hits)/len(fp_rows)*100:.1f}%)")

if "tossed_motion_blur" in phases:
    toss_rows = phases["tossed_motion_blur"]
    toss_hits = [r for r in toss_rows if r["detected"] == "1"]
    print(f"Motion blur detection rate: {len(toss_hits)}/{len(toss_rows)} frames "
          f"({len(toss_hits)/len(toss_rows)*100:.1f}%) -- this is your closest real-world number")

