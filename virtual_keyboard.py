import cv2
import mediapipe as mp


KEYS = [
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L"],
    ["Z", "X", "C", "V", "B", "N", "M", "Space", "Back"],
]

KEY_WIDTH = 54
KEY_HEIGHT = 54
KEY_GAP = 4
OFFSET_X = 16
OFFSET_Y = 150


def _key_width(key):
    if key == "Space":
        return 86
    if key == "Back":
        return 68
    return KEY_WIDTH


def _iter_key_boxes():
    for row_index, row in enumerate(KEYS):
        x = OFFSET_X + row_index * 15
        y = OFFSET_Y + row_index * (KEY_HEIGHT + KEY_GAP)
        for key in row:
            w = _key_width(key)
            yield key, x, y, w, KEY_HEIGHT
            x += w + KEY_GAP


def draw_keyboard(img):
    for key, x, y, w, h in _iter_key_boxes():
        cv2.rectangle(img, (x, y), (x + w, y + h), (180, 180, 180), -1)
        cv2.rectangle(img, (x, y), (x + w, y + h), (70, 70, 70), 1)
        font_scale = 0.6 if len(key) > 1 else 0.9
        text_x = x + 10 if len(key) > 1 else x + 18
        cv2.putText(img, key, (text_x, y + 36), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2)
    return img


def get_key_at_pos(px, py):
    for key, key_x, key_y, w, h in _iter_key_boxes():
        if key_x < px < key_x + w and key_y < py < key_y + h:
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

            cv2.rectangle(frame, (20, 50), (620, 100), (0, 0, 0), -1)
            display_text = typed_text[-18:]
            cv2.putText(frame, display_text, (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2)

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
        hands.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
