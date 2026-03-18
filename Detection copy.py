from ultralytics import YOLO
import os
import cv2

model = YOLO("yolov8n.pt")
video_path = "../Innovation/TestVideo/TestVideo.mp4"
# print("Current working directory:", os.getcwd())
# print("Absolute path of video:", os.path.abspath(video_path))
if not os.path.exists(video_path):
    print("No Video！")
    exit()
cap = cv2.VideoCapture(video_path)

while True:
    ret,frame = cap.read()
    restuls = model(frame)
    for result in restuls:
        boxes = result.boxes
        for box in boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = model.names[cls]
            print(name,conf)
            Danger = ["person","chair","car","bus"]
            if name in Danger and conf >0.5: ## detection
                # print(f"Notice: {name} ({conf:.2f})")
                xyxy = box.xyxy[0].tolist()
                x1, y1, x2, y2 = map(int, xyxy)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{name} {conf:.2f}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,255), 2)
    cv2.imshow("frame", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
cap.release()
cv2.destroyAllWindows()