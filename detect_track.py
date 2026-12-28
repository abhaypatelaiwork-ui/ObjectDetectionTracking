import cv2
from ultralytics import YOLO

# 1. Load the pretrained YOLO model
#    yolov8n.pt = "nano" version (smallest, fastest, ~6MB)
#    It will auto-download on first run if not present
model = YOLO("yolov8n.pt")

# 2. Open the webcam
#    0 = default camera. Try 1 if 0 doesn't work.
cap = cv2.VideoCapture(0)

# 3. Check if camera opened successfully
if not cap.isOpened():
    print("ERROR: Cannot open camera. Try cv2.VideoCapture(1)")
    exit()

print("Camera opened. Press 'q' to quit.")

# 4. Loop over video frames
while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Failed to read frame")
        break

    # 5. Run detection + tracking on this frame
    #    persist=True keeps tracking IDs consistent across frames
    results = model.track(frame, persist=True, verbose=False)

    # 6. Draw bounding boxes, class labels, confidence, and tracking IDs
    annotated_frame = results[0].plot()

    # 7. Show the annotated frame
    cv2.imshow("Object Detection & Tracking", annotated_frame)

    # 8. Exit when 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# 9. Clean up
cap.release()
cv2.destroyAllWindows()