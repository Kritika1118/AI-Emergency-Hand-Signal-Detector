import cv2
import mediapipe as mp
import csv
import os

# ----------- MediaPipe Setup -----------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ----------- Gesture Mapping -----------
gesture_map = {
    ord('1'): "palm",
    ord('2'): "fist",
    ord('3'): "thumbs_up",
    ord('4'): "peace",
    ord('5'): "ok"
}

current_gesture = "palm"   # default gesture

# ----------- CSV Setup -----------
FILE_NAME = "data.csv"
file_exists = os.path.isfile(FILE_NAME)

cap = cv2.VideoCapture(0)

with open(FILE_NAME, mode="a", newline="") as f:
    writer = csv.writer(f)

    # If file is new, write header
    if not file_exists:
        header = ["label"] + [f"x{i}" for i in range(63)]
        writer.writerow(header)

    print("\n✅ Controls:")
    print("1=palm  2=fist  3=thumbs_up  4=peace  5=ok")
    print("Press 's' to save sample, 'q' to quit\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = hands.process(rgb)

        landmarks = None

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

        # Show current gesture on screen
        cv2.putText(frame, f"Gesture: {current_gesture}", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        cv2.putText(frame, "1=palm 2=fist 3=thumbs_up 4=peace 5=ok | s=save q=quit",
                    (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.imshow("Collect Data", frame)

        key = cv2.waitKey(1) & 0xFF

        # Change gesture using number keys
        if key in gesture_map:
            current_gesture = gesture_map[key]
            print(f"✅ Current Gesture changed to: {current_gesture}")

        # Save sample
        if key == ord("s") and landmarks is not None:
            row = [current_gesture] + landmarks
            writer.writerow(row)
            print(f"✅ Sample Saved for: {current_gesture}")

        # Quit
        if key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
