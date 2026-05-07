import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import time
import threading
from collections import deque
from feature_builder import build_features
import pyttsx3

# -----------------------------
# Load model
# -----------------------------
model = tf.keras.models.load_model("landmark_model.keras", compile=False)

# -----------------------------
# Labels
# -----------------------------
words = ["STOP", "HELLO", "YES", "GOOD", "CALL"]

emoji_map = {
    "HELLO": "✋",
    "STOP": "✊",
    "YES": "✌",
    "GOOD": "👍",
    "CALL": "🤙"
}

# -----------------------------
# Speech lock
# -----------------------------
speech_lock = threading.Lock()

def speak(text):
    def run():
        if speech_lock.locked():
            return
        with speech_lock:
            engine = pyttsx3.init()
            engine.setProperty('rate', 160)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
    threading.Thread(target=run, daemon=True).start()

last_time = 0

# -----------------------------
# Buffers
# -----------------------------
buffer = deque(maxlen=5)

# -----------------------------
# MediaPipe
# -----------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

# -----------------------------
# Camera
# -----------------------------
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

prev_time = time.time()

print("🚀 Gesture AI Running (MODERN UI)")

# =============================
# MAIN LOOP
# =============================
while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    word = "..."
    conf = 0

    if result.multi_hand_landmarks:

        lm = result.multi_hand_landmarks[0]

        features = build_features(lm.landmark)

        pred = model.predict(np.array([features]), verbose=0)[0]

        digit = int(np.argmax(pred))
        conf = float(np.max(pred))

        # smoothing
        buffer.append(digit)
        digit = max(set(buffer), key=buffer.count)

        sorted_pred = np.sort(pred)
        margin = sorted_pred[-1] - sorted_pred[-2]

        if conf > 0.75 and margin > 0.15:
            word = words[digit]
        else:
            word = "..."

        current_time = time.time()

        # speech
        if word != "...":
            if current_time - last_time > 1.5:
                speak(word)
                last_time = current_time

        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

    else:
        buffer.clear()

    # ==============================
    # MODERN UI
    # ==============================

    h, w, _ = frame.shape

    # dark overlay
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (10, 10, 10), -1)
    frame = cv2.addWeighted(overlay, 0.35, frame, 0.65, 0)

    # top bar
    cv2.rectangle(frame, (0, 0), (w, 60), (20, 20, 20), -1)

    # FPS
    fps = int(1 / (time.time() - prev_time))
    prev_time = time.time()

    # title
    cv2.putText(frame, "Gesture AI",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 180),
                2)

    # FPS display
    cv2.putText(frame, f"{fps} FPS",
                (w - 120, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200, 200, 200),
                2)

    # center gesture
    color = (0,255,180) if conf > 0.8 else (0,200,255) if conf > 0.6 else (0,0,255)

    cv2.putText(frame, word,
                (int(w/2 - 150), int(h/2)),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.5,
                color,
                4)

    # emoji
    emoji = emoji_map.get(word, "")
    cv2.putText(frame, emoji,
                (int(w/2 - 40), int(h/2 + 80)),
                cv2.FONT_HERSHEY_SIMPLEX,
                2,
                (0,255,255),
                3)

    # confidence
    cv2.putText(frame, f"{int(conf*100)}%",
                (int(w/2 - 30), int(h/2 + 140)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (180,180,180),
                2)

    # status indicator
    status_color = (0,255,0) if word != "..." else (0,0,255)

    cv2.circle(frame, (30, h - 30), 10, status_color, -1)

    cv2.putText(frame,
                "Listening" if word != "..." else "No Hand",
                (50, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (200,200,200),
                2)

    cv2.imshow("Gesture AI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# cleanup
cap.release()
cv2.destroyAllWindows()