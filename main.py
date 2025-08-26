# main.py
import cv2
import threading
from ultralytics import YOLO
from waste_utils import get_waste_category
import pyttsx3

# Load YOLOv8 model
model = YOLO("yolov5s.pt")

# TTS engine
engine = pyttsx3.init()

# Thread-safe speech
def speak_async(text):
    threading.Thread(target=lambda: (engine.say(text), engine.runAndWait())).start()

def run_camera():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run detection
        results = model(frame)
        detections = results[0]

        y_offset = 40
        detected_texts = []

        for box in detections.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            category = get_waste_category(label)

            text = f"{label} - {category}"
            detected_texts.append(text)

            # Draw on screen
            cv2.putText(frame, text, (30, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            y_offset += 40

        # Speak once per frame (not for every object continuously)
        if detected_texts:
            speak_async(", ".join(detected_texts))

        cv2.imshow("Garbage Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_camera()
