
import cv2
import time

cap1 = cv2.VideoCapture(1, cv2.CAP_AVFOUNDATION)
cap2 = cv2.VideoCapture(3, cv2.CAP_AVFOUNDATION)

if not cap1.isOpened() or not cap2.isOpened():
    print("Could not open both cameras!")
    exit()

print("Both cameras opened successfully.")

start = time.time()
count = 0

while time.time() - start < 10:

    ret1, frame1 = cap1.read()
    ret2, frame2 = cap2.read()

    if ret1 and ret2:
        cv2.imshow("iPhone 1", frame1)
        cv2.imshow("iPhone 2", frame2)
        count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

elapsed = time.time() - start

print(f"Captured {count} paired frames in {elapsed:.2f} seconds")
print(f"Paired capture rate: {count / elapsed:.2f} FPS")

cap1.release()
cap2.release()
cv2.destroyAllWindows()
