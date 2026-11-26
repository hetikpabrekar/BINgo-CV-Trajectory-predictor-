from ultralytics import YOLO

# Load the custom-trained trash detection model
model = YOLO("yolov8_model/weights/best.pt")

# Print information about the model
print("\nModel loaded successfully!")
print("Model classes:")
print(model.names)
