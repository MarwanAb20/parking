import pandas as pd
import matplotlib.pyplot as plt


def create_chart(occupied, empty):

    labels = ["Occupied", "Empty"]
    values = [occupied, empty]

    fig, ax = plt.subplots()

    ax.pie(
        values,
        labels=labels,
        autopct="%1.1f%%"
    )

    return fig 

import streamlit as st
import tempfile
import cv2

from inference import predict_image
from analytics import create_chart

st.set_page_config(
    page_title="Smart Parking AI",
    layout="wide"
)

st.title("🚗 Smart Parking AI System")

# ─────────────────────────────
# SIDEBAR
# ─────────────────────────────

st.sidebar.header("Settings")

confidence = st.sidebar.slider(
    "Confidence",
    0.1,
    1.0,
    0.25,
    0.05
)

show_labels = st.sidebar.checkbox(
    "Show Labels",
    True
)

show_boxes = st.sidebar.checkbox(
    "Show Boxes",
    True
)

uploaded = st.file_uploader(
    "Upload Parking Image",
    type=["jpg", "png", "jpeg"]
)

# ─────────────────────────────
# MAIN
# ─────────────────────────────

if uploaded:

    temp_file = tempfile.NamedTemporaryFile(delete=False)

    temp_file.write(uploaded.read())

    with st.spinner("Running AI Detection..."):

        result = predict_image(
            temp_file.name,
            confidence,
            show_labels,
            show_boxes
        )

    image_rgb = cv2.cvtColor(
        result["image"],
        cv2.COLOR_BGR2RGB
    )

    col1, col2 = st.columns([2, 1])

    with col1:

        st.image(
            image_rgb,
            caption="Detection Result",
            use_container_width=True
        )

    with col2:

        st.metric(
            "Occupied",
            result["occupied"]
        )

        st.metric(
            "Empty",
            result["empty"]
        )

        st.metric(
            "Total",
            result["total"]
        )

        st.metric(
            "Occupancy %",
            f"{result['occupancy_rate']:.1f}%"
        )

        fig = create_chart(
            result["occupied"],
            result["empty"]
        )

        st.pyplot(fig)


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

from pathlib import Path
from collections import Counter

label_dir = Path("dataset/train/labels")

counts = Counter()

for file in label_dir.glob("*.txt"):
    for line in file.read_text().splitlines():
        if line.strip():
            counts[line.split()[0]] += 1

print(counts)




#----------------------------------------------------


empty = 0

for f in Path("dataset/train/labels").glob("*.txt"):
    if f.read_text().strip() == "":
        empty += 1

print("Empty files:", empty)


import json
import os
from pathlib import Path
from collections import defaultdict


def convert_coco_to_yolo(json_path, output_dir):

    with open(json_path, "r") as f:
        coco = json.load(f)

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    class_map = {
        "space-empty": 0,
        "space-occupied": 1
    }

    images = {img["id"]: img for img in coco["images"]}

    anns = defaultdict(list)
    for a in coco["annotations"]:
        anns[a["image_id"]].append(a)

    for img_id, img_info in images.items():

        w, h = img_info["width"], img_info["height"]
        name = Path(img_info["file_name"]).stem
        out_file = os.path.join(output_dir, name + ".txt")

        lines = []

        for ann in anns.get(img_id, []):

            cat_name = next(
                (c["name"] for c in coco["categories"]
                 if c["id"] == ann["category_id"]),
                None
            )

            if cat_name not in class_map:
                continue

            cls = class_map[cat_name]

            x, y, bw, bh = ann["bbox"]

            cx = (x + bw / 2) / w
            cy = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h

            lines.append(f"{cls} {cx} {cy} {nw} {nh}")

        with open(out_file, "w") as f:
            f.write("\n".join(lines))


base = "dataset"

convert_coco_to_yolo(
    f"{base}/train/images/_annotations.coco.json",
    f"{base}/train/labels"
)

convert_coco_to_yolo(
    f"{base}/valid/images/_annotations.coco.json",
    f"{base}/valid/labels"
)

convert_coco_to_yolo(
    f"{base}/test/images/_annotations.coco.json",
    f"{base}/test/labels"
)


from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import cv2

MODEL_PATH = r"C:\Users\kabab\Downloads\parking_detection\runs\detect\runs\detect\parking_v2\weights\best.pt"

detection_model = AutoDetectionModel.from_pretrained(
    model_type="yolov8",
    model_path=MODEL_PATH,
    confidence_threshold=0.25,
    device="cuda:0"
)

CLASS_NAMES = {
    0: "empty",
    1: "occupied"
}


def predict_image(
    image_path,
    confidence=0.25,
    show_labels=True,
    show_boxes=True
):

    detection_model.confidence_threshold = confidence

    result = get_sliced_prediction(
        image_path,
        detection_model,

        slice_height=512,
        slice_width=512,

        overlap_height_ratio=0.25,
        overlap_width_ratio=0.25
    )

    image = cv2.imread(image_path)

    occupied = 0
    empty = 0

    for pred in result.object_prediction_list:

        bbox = pred.bbox
        score = pred.score.value
        cls = pred.category.id
        label = CLASS_NAMES[cls]

        if cls == 0:
            empty += 1
            color = (0, 255, 0)

        else:
            occupied += 1
            color = (0, 0, 255)

        x1, y1, x2, y2 = map(int, [
            bbox.minx,
            bbox.miny,
            bbox.maxx,
            bbox.maxy
        ])

        if show_boxes:
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        if show_labels:
            cv2.putText(
                image,
                f"{label} {score:.2f}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

    total = occupied + empty

    occupancy_rate = 0

    if total > 0:
        occupancy_rate = occupied / total * 100

    return {
        "image": image,
        "occupied": occupied,
        "empty": empty,
        "total": total,
        "occupancy_rate": occupancy_rate
    }

from ultralytics import YOLO

def main():
    model = YOLO("yolov8s.pt")  # أفضل من nano لمشروعك

    model.train(
        data="data.yaml",

        # ───── Core ─────
        epochs=100,
        imgsz=960,        # 🔥 مهم جدًا لحل small objects
        batch=8,
        device=0,
        workers=4,

        # ───── Optimizer ─────
        optimizer="SGD",  # أفضل من AdamW لهالنوع
        lr0=0.01,
        weight_decay=0.0005,
        cos_lr=True,

        # ───── Augmentation (خفيفة) ─────
        mosaic=0.5,       # بدل 1.0
        mixup=0.0,        # OFF
        fliplr=0.5,
        scale=0.3,
        translate=0.1,

        hsv_h=0.01,
        hsv_s=0.6,
        hsv_v=0.4,

        close_mosaic=10,

        # ───── Stability ─────
        cache=False,
        amp=True,
        patience=30,

        # ───── Output ─────
        project="runs/detect",
        name="parking_v2",
        save_period=10
    )

if __name__ == "__main__":
    main()