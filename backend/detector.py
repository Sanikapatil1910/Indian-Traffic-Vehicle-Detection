"""YOLOv8 inference, drawing and statistics."""
import threading

import cv2

import config


class ModelError(RuntimeError):
    """Raised when the model cannot be loaded."""


class TrafficDetector:
    def __init__(self, model_path=config.MODEL_PATH):
        self.model_path = model_path
        self._model = None
        self._lock = threading.Lock()

    @property
    def loaded(self):
        return self._model is not None

    def load(self):
        """Load the weights once. Ultralytics downloads them if the file is missing."""
        with self._lock:
            if self._model is None:
                try:
                    from ultralytics import YOLO

                    self._model = YOLO(str(self.model_path))
                except Exception as exc:
                    raise ModelError(f"Could not load the YOLO model: {exc}") from exc
        return self._model

    def detect(self, image, conf=config.DEFAULT_CONF):
        """Run the model on a BGR image and return a list of detections."""
        model = self.load()
        with self._lock:
            result = model.predict(
                source=image,
                conf=conf,
                iou=config.IOU_THRESHOLD,
                imgsz=config.IMAGE_SIZE,
                classes=list(config.CLASSES),
                verbose=False,
            )[0]

        detections = []
        boxes = result.boxes
        for xyxy, cls_id, score in zip(
            boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()
        ):
            key, label, _ = config.CLASSES[int(cls_id)]
            detections.append(
                {
                    "class_id": int(cls_id),
                    "class": key,
                    "label": label,
                    "confidence": round(float(score), 4),
                    "box": [int(round(v)) for v in xyxy],
                }
            )
        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections


def draw_detections(image, detections):
    """Return a copy of the image with boxes and labels drawn on it."""
    output = image.copy()
    height, width = output.shape[:2]
    thickness = max(1, round((height + width) / 700))
    scale = max(0.4, thickness * 0.25)
    text_thickness = max(1, thickness // 2)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Draw weakest first so the most confident labels stay on top.
    for det in reversed(detections):
        x1, y1, x2, y2 = det["box"]
        colour = config.CLASSES[det["class_id"]][2]
        cv2.rectangle(output, (x1, y1), (x2, y2), colour, thickness)

        text = f"{det['label']} {det['confidence']:.0%}"
        (tw, th), baseline = cv2.getTextSize(text, font, scale, text_thickness)
        box_h = th + baseline + 4
        top = y1 - box_h if y1 >= box_h else y1
        left = max(0, min(x1, width - tw - 6))
        cv2.rectangle(output, (left, top), (left + tw + 6, top + box_h), colour, -1)
        cv2.putText(output, text, (left + 3, top + th + 2), font, scale,
                    (0, 0, 0), text_thickness, cv2.LINE_AA)
    return output


def summarise(detections):
    """Counts per class plus confidence statistics."""
    counts = {key: 0 for key, _, _ in config.CLASSES.values()}
    for det in detections:
        counts[det["class"]] += 1

    scores = [d["confidence"] for d in detections]
    confidence = None
    if scores:
        confidence = {
            "average": round(sum(scores) / len(scores), 4),
            "highest": max(scores),
            "lowest": min(scores),
        }
    return {
        "counts": counts,
        "total_objects": len(detections),
        "total_vehicles": len(detections) - counts["pedestrian"],
        "confidence": confidence,
    }
