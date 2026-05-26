from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import cv2
import numpy as np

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


def apply_nms(predictions, iou_threshold=0.4):
    """إزالة المربعات المتكررة"""
    if len(predictions) == 0:
        return []

    # ترتيب حسب الثقة
    predictions = sorted(predictions, key=lambda x: x['score'], reverse=True)

    final_predictions = []

    while len(predictions) > 0:
        # أخذ المربع الأكثر ثقة
        best = predictions.pop(0)
        final_predictions.append(best)

        # إزالة المربعات المتداخلة
        to_remove = []
        for i, pred in enumerate(predictions):
            iou = calculate_iou(best['bbox'], pred['bbox'])
            if iou > iou_threshold:
                to_remove.append(i)

        # حذف المربعات المتداخلة
        for i in reversed(to_remove):
            predictions.pop(i)

    return final_predictions


def calculate_iou(box1, box2):
    """حساب نسبة التداخل بين مربعين"""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    return intersection / (union + 1e-6)


def predict_image(
        image_path,
        confidence=0.25,
        show_labels=True,
        show_boxes=True
):
    # قراءة الصورة للحصول على الأبعاد
    test_image = cv2.imread(image_path)
    height, width = test_image.shape[:2]

    # تعديل إعدادات التقطيع حسب حجم الصورة
    if width > 2000 or height > 2000:
        slice_height = 640
        slice_width = 640
        overlap_ratio = 0.3
    elif width > 3000 or height > 3000:
        slice_height = 768
        slice_width = 768
        overlap_ratio = 0.35
    else:
        slice_height = 512
        slice_width = 512
        overlap_ratio = 0.25

    # خفض عتبة الثقة في النموذج
    detection_model.confidence_threshold = confidence

    # الكشف باستخدام SAHI مع إعدادات محسنة
    result = get_sliced_prediction(
        image_path,
        detection_model,
        slice_height=slice_height,
        slice_width=slice_width,
        overlap_height_ratio=overlap_ratio,
        overlap_width_ratio=overlap_ratio,
        postprocess_type="NMS",
        postprocess_match_metric="IOU",
        postprocess_match_threshold=0.5,
        verbose=0
    )

    image = cv2.imread(image_path)

    # تجميع جميع النتائج
    all_predictions = []

    for pred in result.object_prediction_list:
        bbox = pred.bbox
        score = pred.score.value
        cls = pred.category.id

        x1, y1, x2, y2 = bbox.minx, bbox.miny, bbox.maxx, bbox.maxy

        all_predictions.append({
            'bbox': [x1, y1, x2, y2],
            'score': score,
            'class': cls
        })

    # تطبيق NMS لإزالة التكرارات
    final_predictions = apply_nms(all_predictions, iou_threshold=0.35)

    # حساب الإحصائيات
    occupied = 0
    empty = 0

    for pred in final_predictions:
        x1, y1, x2, y2 = map(int, pred['bbox'])
        score = pred['score']
        cls = pred['class']
        label = CLASS_NAMES[cls]

        if cls == 0:
            empty += 1
            color = (0, 255, 0)
        else:
            occupied += 1
            color = (0, 0, 255)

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
    occupancy_rate = (occupied / total * 100) if total > 0 else 0

    print(f"✅ تم الكشف عن: {total} موقف ({empty} فارغ, {occupied} مشغول)")

    return {
        "image": image,
        "occupied": occupied,
        "empty": empty,
        "total": total,
        "occupancy_rate": occupancy_rate
    }