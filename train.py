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