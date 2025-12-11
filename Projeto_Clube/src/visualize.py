import cv2

def draw_boxes(frame, detections, class_name="placa"):
    for det in detections:
        x1, y1, x2, y2 = map(int, det["bbox"])
        conf = det["conf"]

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{class_name} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0), 2)
    return frame