from ultralytics import YOLO

class PlateDetector:
    def __init__(self, model_path="../models/best.pt"):
        self.model = YOLO(model_path)

    def detect(self, frame):
        results = self.model(frame, verbose=False)[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "conf": conf,
                "class": cls
            })
        return detections, results