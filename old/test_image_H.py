from ultralytics import YOLO
import time

# Load the custom-trained model
model = YOLO("yolov8_model/weights/best.pt")

# Run the model on our test image
start_time = time.time()

results = model(
    "test_image.png",
    device="mps",
    conf=0.25
)

inference_time = (time.time() - start_time) * 1000

# Print the detections
for result in results:

    print("\n========== DETECTION ==========")

    if len(result.boxes) == 0:
        print("No crumpled paper detected.")

    else:
        for box in result.boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            # Calculate center of bounding box
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            print(f"Object: {model.names[class_id]}")
            print(f"Confidence: {confidence:.3f}")

            print("\nBounding box:")
            print(f"  x1 = {x1:.1f}")
            print(f"  y1 = {y1:.1f}")
            print(f"  x2 = {x2:.1f}")
            print(f"  y2 = {y2:.1f}")

            print("\nObject center:")
            print(f"  cx = {center_x:.1f}")
            print(f"  cy = {center_y:.1f}")

    print(f"\nInference time: {inference_time:.1f} ms")

# Save image with bounding box drawn on it
results[0].save(filename="result.png")

print("\nSaved result to: result.png")