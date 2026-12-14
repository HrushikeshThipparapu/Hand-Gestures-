import math
import time

import cv2
import mediapipe as mp
import pyautogui


def main():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (VideoCapture index 0).")

    last_action_time = 0.0
    action_cooldown_sec = 0.15

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb_frame)

            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
                    index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]

                    h, w, _ = frame.shape
                    thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
                    index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)

                    cv2.circle(frame, (thumb_x, thumb_y), 10, (255, 0, 0), cv2.FILLED)
                    cv2.circle(frame, (index_x, index_y), 10, (0, 255, 0), cv2.FILLED)
                    cv2.line(frame, (thumb_x, thumb_y), (index_x, index_y), (255, 255, 0), 2)

                    distance = math.hypot(index_x - thumb_x, index_y - thumb_y)
                    volume = int(min(max((distance - 20) / 2, 0), 100))

                    now = time.monotonic()
                    action_label = "Hold"
                    if now - last_action_time >= action_cooldown_sec:
                        if volume <= 25:
                            pyautogui.press("volumedown")
                            last_action_time = now
                            action_label = "Down"
                        elif volume >= 65:
                            pyautogui.press("volumeup")
                            last_action_time = now
                            action_label = "Up"

                    cv2.putText(
                        frame,
                        f"Volume: {volume}% ({action_label})",
                        (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (255, 255, 255),
                        2,
                    )

            cv2.imshow("Hand Recognition Based Volume Control", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
