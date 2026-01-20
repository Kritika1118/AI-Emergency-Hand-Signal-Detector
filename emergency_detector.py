import cv2
import mediapipe as mp
import pickle
import time
from collections import deque, Counter
import os

# ---------------- Load Model ----------------
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# ---------------- MediaPipe Setup ----------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# ---------------- Settings ----------------
PALM_HOLD_SECONDS = 1.5          # SOS trigger if palm held for 1.5 sec
PATTERN_WINDOW_SECONDS = 3.0     # window for FIST-PALM-FIST pattern

CONFIDENCE_THRESHOLD = 0.50      # ✅ You changed it (50%)
SMOOTHING_WINDOW = 5            # ✅ smoother + faster response

# store last predictions: (pred, conf, time)
prediction_history = deque(maxlen=60)

# palm hold tracking
palm_start_time = None

# emergency state
emergency_active = False
emergency_message = ""
emergency_time = None

# Create folder for evidence screenshots
EVIDENCE_FOLDER = "evidence"
os.makedirs(EVIDENCE_FOLDER, exist_ok=True)


def log_emergency(message):
    with open("emergency_log.txt", "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n")


def save_evidence(frame, message):
    filename = f"{EVIDENCE_FOLDER}/evidence_{time.strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
    cv2.imwrite(filename, frame)
    log_emergency(f"📸 Evidence saved: {filename} | {message}")


def get_smoothed_prediction():
    """
    Majority vote smoothing over last SMOOTHING_WINDOW predictions.
    Returns: (gesture, avg_confidence)
    """
    recent = list(prediction_history)[-SMOOTHING_WINDOW:]
    if len(recent) == 0:
        return None, 0.0

    gestures = [p for p, c, t in recent]
    counts = Counter(gestures)
    top_gesture = counts.most_common(1)[0][0]

    confs = [c for p, c, t in recent if p == top_gesture]
    avg_conf = sum(confs) / max(1, len(confs))

    return top_gesture, avg_conf


def detect_fist_palm_fist():
    """
    Detect pattern fist -> palm -> fist in last PATTERN_WINDOW_SECONDS
    using smoothed prediction timeline.
    """
    now = time.time()
    recent = [(p, t) for p, c, t in prediction_history if now - t <= PATTERN_WINDOW_SECONDS]
    recent_preds = [p for p, t in recent]

    pattern = ["fist", "palm", "fist"]
    idx = 0
    for g in recent_preds:
        if g == pattern[idx]:
            idx += 1
            if idx == len(pattern):
                return True
    return False


cap = cv2.VideoCapture(0)
print("✅ AI Emergency Gesture Detector started")
print("✅ Palm hold = SOS | Fist-Palm-Fist = HELP | Press q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    raw_prediction = None
    raw_confidence = 0.0

    # ---------- Predict gesture ----------
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y, lm.z])

            # Predict + confidence
            proba = model.predict_proba([landmarks])[0]
            classes = model.classes_
            idx = proba.argmax()
            raw_prediction = classes[idx]
            raw_confidence = float(proba[idx])

            prediction_history.append((raw_prediction, raw_confidence, time.time()))

    # Smoothed output
    prediction, confidence = get_smoothed_prediction()

    # ---------- SOS LOGIC 1: Palm Hold ----------
    if prediction == "palm" and confidence >= CONFIDENCE_THRESHOLD:
        if palm_start_time is None:
            palm_start_time = time.time()
        else:
            held_time = time.time() - palm_start_time
            if held_time >= PALM_HOLD_SECONDS and not emergency_active:
                emergency_active = True
                emergency_message = "🚨 SOS TRIGGERED (Palm Hold)"
                emergency_time = time.time()

                log_emergency(f"{emergency_message} | Confidence={confidence:.2f}")
                save_evidence(frame, emergency_message)
    else:
        palm_start_time = None

    # ---------- SOS LOGIC 2: Pattern Detection ----------
    if not emergency_active:
        if detect_fist_palm_fist() and confidence >= CONFIDENCE_THRESHOLD:
            emergency_active = True
            emergency_message = "🚨 HELP TRIGGERED (Fist-Palm-Fist)"
            emergency_time = time.time()

            log_emergency(f"{emergency_message} | Confidence={confidence:.2f}")
            save_evidence(frame, emergency_message)

    # ---------- CLEAN UI ONLY (no gesture labels) ----------
    status_text = "STATUS: SAFE ✅"

    if not emergency_active:
        if prediction == "palm" and confidence >= CONFIDENCE_THRESHOLD:
            status_text = "STATUS: SOS READY (Hold Palm) ⚠️"

    cv2.putText(frame, status_text, (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)

    cv2.putText(frame, "Hold PALM 1.5s = SOS | FIST-PALM-FIST = HELP | q=quit",
                (10, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # ---------- Emergency Screen ----------
    if emergency_active:
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 170), (0, 0, 255), -1)
        cv2.putText(frame, emergency_message, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
        cv2.putText(frame, "EVIDENCE CAPTURED + LOGGED", (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.putText(frame, "Auto reset in 5s...", (10, 155),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        # Auto reset after 5 sec
        if emergency_time and (time.time() - emergency_time >= 5):
            emergency_active = False
            emergency_message = ""
            emergency_time = None
            prediction_history.clear()

    cv2.imshow("AI Emergency Gesture Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
