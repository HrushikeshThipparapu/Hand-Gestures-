import cv2
import mediapipe as mp


KEYS = [
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
    ["Z", "X", "C", "V", "B", "N", "M", "Space", "Back"],
]

KEY_WIDTH = 60
KEY_HEIGHT = 60
OFFSET_X = 30
OFFSET_Y = 150


def draw_keyboard(img):
    for row_index, row in enumerate(KEYS):
        for col_index, key in enumerate(row):
            x = OFFSET_X + col_index * KEY_WIDTH + row_index * 30
            y = OFFSET_Y + row_index * KEY_HEIGHT
            w = KEY_WIDTH if key != "Space" else KEY_WIDTH * 3
            h = KEY_HEIGHT
            cv2.rectangle(img, (x, y), (x + w, y + h), (180, 180, 180), -1)
            cv2.putText(img, key, (x + 15, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    return img


def get_key_at_pos(x, y):
    for row_index, row in enumerate(KEYS):
        for col_index, key in enumerate(row):
            key_x = OFFSET_X + col_index * KEY_WIDTH + row_index * 30
            key_y = OFFSET_Y + row_index * KEY_HEIGHT
            w = KEY_WIDTH if key != "Space" else KEY_WIDTH * 3
            h = KEY_HEIGHT
            if key_x < x < key_x + w and key_y < y < key_y + h:
                return key, key_x, key_y, w, h
    return None, None, None, None, None


def main():
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    mp_draw = mp.solutions.drawing_utils

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam (VideoCapture index 0).")

    cap.set(3, 640)
    cap.set(4, 480)

    typed_text = ""
    last_key = ""
    cooldown = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            draw_keyboard(frame)

            cv2.rectangle(frame, (30, 50), (600, 100), (0, 0, 0), -1)
            cv2.putText(frame, typed_text, (40, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = hands.process(rgb)

            if result.multi_hand_landmarks:
                for hand_landmarks in result.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                    h, w, _ = frame.shape
                    index_tip = hand_landmarks.landmark[8]
                    x_tip, y_tip = int(index_tip.x * w), int(index_tip.y * h)
                    cv2.circle(frame, (x_tip, y_tip), 10, (255, 0, 255), -1)

                    if hand_landmarks.landmark[8].y > hand_landmarks.landmark[6].y:
                        key, key_x, key_y, kw, kh = get_key_at_pos(x_tip, y_tip)
                        if key:
                            cv2.rectangle(frame, (key_x, key_y), (key_x + kw, key_y + kh), (0, 255, 0), 3)

                            if cooldown == 0 or last_key != key:
                                if key == "Space":
                                    typed_text += " "
                                elif key == "Back":
                                    typed_text = typed_text[:-1]
                                else:
                                    typed_text += key
                                last_key = key
                                cooldown = 10

            if cooldown > 0:
                cooldown -= 1
            else:
                last_key = ""

            cv2.imshow("AI Virtual Keyboard", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
