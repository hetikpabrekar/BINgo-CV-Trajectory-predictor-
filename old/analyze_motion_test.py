import pandas as pd

LOG_PATH = "cv_motion_test_log.csv"

df = pd.read_csv(LOG_PATH)

phases = [
    "stationary",
    "slow_motion",
    "medium_motion",
    "fast_motion",
    "actual_toss"
]

print("\n==============================================")
print(" BINgo Stage 2 — Motion Test Results")
print("==============================================")

for phase in phases:

    data = df[df["phase"] == phase]

    if len(data) == 0:
        print(f"\n{phase}: NO DATA")
        continue

    total_frames = len(data)
    detected_frames = data["detected"].sum()
    missed_frames = total_frames - detected_frames

    detection_rate = (
        detected_frames / total_frames * 100
    )

    miss_rate = (
        missed_frames / total_frames * 100
    )

    detected_data = data[data["detected"] == 1]

    if len(detected_data) > 0:
        avg_conf = detected_data["confidence"].mean()
    else:
        avg_conf = 0

    avg_fps = data["fps"].mean()

    print(f"\n{phase}")
    print("----------------------------------------------")
    print(f"Frames tested:       {total_frames}")
    print(f"Frames detected:     {detected_frames}")
    print(f"Frames missed:       {missed_frames}")
    print(f"Detection rate:      {detection_rate:.1f}%")
    print(f"Miss rate:           {miss_rate:.1f}%")
    print(f"Avg confidence:      {avg_conf:.2f}")
    print(f"Avg FPS:             {avg_fps:.1f}")

print("\n==============================================")