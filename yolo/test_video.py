import cv2
from ultralytics import YOLO

# Load model
model = YOLO("yolo12s/train/weights/best.pt")

# Đọc video
cap = cv2.VideoCapture("roomfire_cut.mp4")

# VideoWriter để lưu kết quả
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter("yolo12s_video/output_roomfire.mp4", fourcc, 30.0, (int(cap.get(3)), int(cap.get(4))))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf = 0.15)
    annotated_frame = results[0].plot()

    out.write(annotated_frame)
    cv2.imshow("Fire Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
