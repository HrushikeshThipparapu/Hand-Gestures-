# Hand-Gesture Computer Vision Toolkit

Real-time webcam human-computer interaction scripts built with **OpenCV**, **MediaPipe Hands**, and **PyAutoGUI**:

1. **`volume_control.py`** — Controls system volume by measuring the pinch distance between your thumb tip and index fingertip.
2. **`virtual_keyboard.py`** — On-screen QWERTY virtual keyboard controlled by index-finger pointing and tap gesture detection.

---

## Repository Structure

```text
hand-gesture-cv-toolkit/
├── volume_control.py     # Hand-tracking system volume controller
├── virtual_keyboard.py   # Gesture-driven on-screen virtual keyboard
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Prerequisites & Setup

- **Python** 3.8 – 3.11 (compatible with `mediapipe.solutions.hands`)
- Working webcam

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## How to Run

### 1. Hand-Gesture Volume Control
```bash
python volume_control.py
```
- Pinch your thumb and index finger closer together to lower volume (`<= 10%`), or spread them apart to raise volume.
- Press **`q`** to quit.

### 2. AI Virtual Keyboard
```bash
python virtual_keyboard.py
```
- Hover your index fingertip over a key and bend your index finger downward (landmark 8 below landmark 6) to type into the preview bar (`Space` and `Back` supported).
- Press **`ESC`** to quit.
