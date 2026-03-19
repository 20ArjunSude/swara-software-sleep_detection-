import cv2
import time

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

eye_closed_start = None

def detect_drowsiness(img):
    global eye_closed_start

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    current_time = time.time()

    # 🚫 No face detected
    if len(faces) == 0:
        eye_closed_start = None  # reset timer
        return "No face detected 🚫"

    eyes_detected = False

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)

        if len(eyes) > 0:
            eyes_detected = True
            break

    # 👁️ Eyes open
    if eyes_detected:
        eye_closed_start = None
        return "Awake 😃"

    # 😴 Eyes not detected but face present
    else:
        if eye_closed_start is None:
            eye_closed_start = current_time

        elapsed = current_time - eye_closed_start

        if elapsed >= 3:
            return "Drowsy 😴"
        else:
            return f"Eyes closed... {round(elapsed,1)}s"