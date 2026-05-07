import cv2
import mediapipe as mp
import numpy as np
from feature_builder import build_features

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

X = []
Y = []

label = int(input("Enter label (0–4): "))
print("Show gesture. Press SPACE to capture. Press Q to quit.\n")

count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    key = cv2.waitKey(1) & 0xFF

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0]
        features = build_features(lm.landmark)

        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        if key == 32:  # SPACE
            X.append(features)
            Y.append(label)
            count += 1
            print("Captured:", count)

    cv2.putText(frame, f"Label {label} Count {count}",
                (30,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Collector", frame)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# append if file exists
try:
    old_X = np.load("landmark_X.npy")
    old_Y = np.load("landmark_Y.npy")
    X = np.vstack((old_X, X))
    Y = np.hstack((old_Y, Y))
except:
    pass

np.save("landmark_X.npy", X)
np.save("landmark_Y.npy", Y)

print("\nSaved total samples:", len(Y))