import cv2
from detector import PlateDetector
from visualize import draw_boxes

def run_video(source=0):
    detector = PlateDetector()

    cap = cv2.VideoCapture(source)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections, _ = detector.detect(frame)
        frame = draw_boxes(frame, detections)

        cv2.imshow("Detector de Placas", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_image(path):
    detector = PlateDetector()
    img = cv2.imread(path)

    detections, _ = detector.detect(img)
    img = draw_boxes(img, detections)
    cv2.imshow("Resultado", img)
    cv2.waitKey(0)


if __name__ == "__main__":
    run_image("data\samples\carros.jpg")