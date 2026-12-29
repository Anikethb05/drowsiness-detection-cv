from ultralytics import YOLO
from picamera2 import Picamera2
from gpiozero import LED
import cv2
import time

model = YOLO("best.pt")

picam2 = Picamera2()
picam2.start()

led = LED(17)

# =========================
# MEMORY VARIABLES
# =========================
drowsy_score = 0
MAX_SCORE = 15     # how long memory persists
THRESHOLD = 8      # when to trigger alert

print("🚀 Stable Drowsiness System Running")

while True:
    frame = picam2.capture_array()
    frame = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

    results = model(frame, imgsz=320, conf=0.1, verbose=False)

    detected = False

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])

            print(f"class {cls}")

            if cls in [1, 2]:  # closed eyes or yawning
                detected = True

    # =========================
    # MEMORY LOGIC (KEY FIX)
    # =========================
    if detected:
        drowsy_score += 2   # increase fast
    else:
        drowsy_score -= 1   # decay slowly

    # clamp score
    drowsy_score = max(0, min(MAX_SCORE, drowsy_score))

    print(f"score: {drowsy_score}")

    # =========================
    # ALERT LOGIC
    # =========================
    if drowsy_score >= THRESHOLD:
        print("🚨 DROWSY ALERT!")
        led.blink(0.2, 0.2)
    else:
        led.off()

    print("Frame processed")