import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
import threading
import time
import os
from flask import Flask, render_template, Response, jsonify, request
from feature_builder import build_features
from gtts import gTTS
from playsound import playsound

app = Flask(__name__)

# -----------------------------
# Load model
# -----------------------------
model = tf.keras.models.load_model("landmark_model.keras", compile=False)
words = ["STOP", "HELLO", "YES", "GOOD", "CALL"]

# -----------------------------
# MediaPipe
# -----------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.7
)

# -----------------------------
# AUDIO (FINAL STABLE VERSION)
# -----------------------------
audio_enabled = True
last_spoken = ""
last_time = 0

def speak(text):
    try:
        filename = f"{text}.mp3"

        # cache audio (fast after first run)
        if not os.path.exists(filename):
            tts = gTTS(text=text, lang='en')
            tts.save(filename)

        playsound(filename)

    except Exception as e:
        print("Audio error:", e)

# -----------------------------
# Shared state
# -----------------------------
output_frame = None

state = {
    "word": "No Gesture",
    "conf": 0.0,
    "history": []
}

lock = threading.Lock()

# -----------------------------
# Smoothing
# -----------------------------
alpha = 0.6
smooth_pred = np.zeros(5)

# -----------------------------
# Camera thread
# -----------------------------
def camera_thread():
    global output_frame, smooth_pred, last_spoken, last_time

    cap = cv2.VideoCapture(0)
    cap.set(3, 480)
    cap.set(4, 360)

    while True:
        ret, img = cap.read()
        if not ret:
            continue

        img = cv2.flip(img, 1)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        result = hands.process(rgb)

        word = "No Gesture"
        conf = 0

        if result.multi_hand_landmarks:
            lm = result.multi_hand_landmarks[0]

            features = build_features(lm.landmark)
            pred = model.predict(np.array([features]), verbose=0)[0]

            # smoothing
            smooth_pred = alpha * smooth_pred + (1 - alpha) * pred

            digit = int(np.argmax(smooth_pred))
            conf = float(np.max(smooth_pred))

            if conf > 0.75:
                word = words[digit]

                with lock:
                    if len(state["history"]) == 0 or state["history"][-1] != word:
                        state["history"].append(word)
                        if len(state["history"]) > 5:
                            state["history"].pop(0)

                # 🔊 AUDIO (FINAL FIX)
                now = time.time()
                if audio_enabled:
                    if word != last_spoken and (now - last_time > 1.5):
                        threading.Thread(target=speak, args=(word,), daemon=True).start()
                        last_spoken = word
                        last_time = now

            mp_draw.draw_landmarks(img, lm, mp_hands.HAND_CONNECTIONS)

        with lock:
            state["word"] = word
            state["conf"] = conf

        output_frame = img

# start camera thread
threading.Thread(target=camera_thread, daemon=True).start()

# -----------------------------
# Stream
# -----------------------------
def generate():
    global output_frame

    while True:
        if output_frame is None:
            continue

        _, buffer = cv2.imencode('.jpg', output_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# -----------------------------
# Routes
# -----------------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/state')
def get_state():
    with lock:
        return jsonify(state)

@app.route('/toggle_audio', methods=['POST'])
def toggle_audio():
    global audio_enabled
    audio_enabled = not audio_enabled
    return jsonify({"audio": audio_enabled})

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    app.run(threaded=True)