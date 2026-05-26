from ultralytics import YOLO
import cv2

model = YOLO(r"C:\Users\kabab\Downloads\parking_detection\runs\detect\runs\detect\parking_v2\weights\best.pt")


results = model.predict(
    source=r"dataset/test/images/2012-10-12_16_57_58_jpg.rf.0f483e1ad98677f979fd2b8a89740ab8.jpg",

    imgsz=1280,          # IMPORTANT
    conf=0.05,           # VERY IMPORTANT
    iou=0.2,             # IMPORTANT

    agnostic_nms=True,

    max_det=1000,        # VERY IMPORTANT

    save=True,
    line_width=1
)