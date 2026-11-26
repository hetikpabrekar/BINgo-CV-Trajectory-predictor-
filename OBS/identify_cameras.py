
import cv2
import time

for index in range(4):
    print(f"\nTesting camera {index}...")

    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)

    if not cap.isOpened():
        print("Could not open.")
        continue

    start = time.time()

    while time.time() - start < 4:
        ret, frame = cap.read()

        if not ret:
            continue

        cv2.putText(
            frame,
            f"CAMERA INDEX: {index}",
            (30, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.imshow("Camera Identification", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()

cv2.destroyAllWindows()
print("\nCamera identification complete.")
