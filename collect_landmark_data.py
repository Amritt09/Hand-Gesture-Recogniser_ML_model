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

labels = ["STOP", "HELLO", "YES", "GOOD", "CALL"]

print("\nControlled Data Collection")
print("Press 0–4 to SELECT gesture")
print("Press C to CAPTURE")
print("Press N for NEXT gesture")
print("Press Q to finish\n")

current_label = None
count = 0

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    key = cv2.waitKey(1) & 0xFF

    # Select label
    if ord('0') <= key <= ord('4'):
        current_label = key - ord('0')
        count = 0
        print(f"\nSelected: {labels[current_label]}")

    if result.multi_hand_landmarks:
        lm = result.multi_hand_landmarks[0]
        features = build_features(lm.landmark)

        mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

        # Capture ONLY when you press C
        if key == ord('c') and current_label is not None:
            X.append(features)
            Y.append(current_label)
            count += 1
            print(f"{labels[current_label]} → {count}")

    # UI display
    if current_label is not None:
        cv2.putText(frame,
                    f"{labels[current_label]} : {count}",
                    (30,50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,255,0),
                    2)
    else:
        cv2.putText(frame,
                    "Select label (0-4)",
                    (30,50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0,0,255),
                    2)

    cv2.imshow("Collector", frame)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

np.save("landmark_X.npy", np.array(X))
np.save("landmark_Y.npy", np.array(Y))

print("\n✅ Dataset saved:", len(Y))