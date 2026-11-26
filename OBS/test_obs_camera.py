
import cv2

print("Checking available camera devices...\n")

for index in range(10):
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)

    if cap.isOpened():
        ret, frame = cap.read()

        if ret:
            height, width = frame.shape[:2]
            print(f"Camera {index}: WORKING — {width} x {height}")
        else:
            print(f"Camera {index}: Opened, but no frame received")

        cap.release()
    else:
        print(f"Camera {index}: Not available")
