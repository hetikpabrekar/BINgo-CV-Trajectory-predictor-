import csv

LOG_PATH = "cv_motion_test_log.csv"

# Read actual toss data
rows = []

with open(LOG_PATH, "r", newline="") as f:
    reader = csv.DictReader(f)

    for row in reader:
        if row["phase"] == "actual_toss":
            rows.append(row)

if not rows:
    print("No actual_toss data found.")
    exit()

# Convert detection values
detections = [int(row["detected"]) for row in rows]

total_frames = len(detections)
detected_frames = sum(detections)
missed_frames = total_frames - detected_frames

print("\n==============================================")
print(" BINgo Stage 2.5 — Toss Detection Gap Analysis")
print("==============================================")

print(f"\nTotal toss frames:       {total_frames}")
print(f"Detected frames:        {detected_frames}")
print(f"Missed frames:           {missed_frames}")
print(f"Detection rate:          {detected_frames/total_frames*100:.1f}%")

# ---------------------------------------------
# Find consecutive missed-frame gaps
# ---------------------------------------------

gaps = []
current_gap = 0
gap_start = None

for i, detected in enumerate(detections):

    if detected == 0:

        if current_gap == 0:
            gap_start = i

        current_gap += 1

    else:

        if current_gap > 0:
            gaps.append((gap_start, i - 1, current_gap))

        current_gap = 0
        gap_start = None

# Handle gap at very end
if current_gap > 0:
    gaps.append((gap_start, len(detections) - 1, current_gap))


print("\n----------------------------------------------")
print("Detection Gap Statistics")
print("----------------------------------------------")

print(f"Number of missed-frame gaps: {len(gaps)}")

if gaps:

    longest_gap = max(gaps, key=lambda x: x[2])

    print(f"Longest missed gap:          {longest_gap[2]} frames")
    print(
        f"Longest gap duration:        "
        f"{longest_gap[2] / 11.7:.2f} seconds"
    )

    print("\nAll missed-frame gaps:")

    for start, end, length in gaps:

        print(
            f"  Frames {start:4d}–{end:4d}: "
            f"{length:2d} missed "
            f"({length / 11.7:.2f} sec)"
        )

    # -----------------------------------------
    # Gap distribution
    # -----------------------------------------

    one_frame = sum(1 for g in gaps if g[2] == 1)
    two_frames = sum(1 for g in gaps if g[2] == 2)
    three_to_five = sum(1 for g in gaps if 3 <= g[2] <= 5)
    six_plus = sum(1 for g in gaps if g[2] >= 6)

    print("\n----------------------------------------------")
    print("Gap Distribution")
    print("----------------------------------------------")

    print(f"1-frame gaps:        {one_frame}")
    print(f"2-frame gaps:        {two_frames}")
    print(f"3–5 frame gaps:      {three_to_five}")
    print(f"6+ frame gaps:       {six_plus}")

else:

    print("No missed-frame gaps found.")

print("\n==============================================")