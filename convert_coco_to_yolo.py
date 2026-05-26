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