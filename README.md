# Hand Gesture Recognition System

A real-time hand gesture recognition system built with Python, OpenCV, and MediaPipe.

## Features

- **Real-time gesture recognition**: Recognizes gestures like Thumbs Up 👍, Victory ✌️, Palm Open ✋, Fist Closed ✊
- **Multi-hand support**: Detects and tracks multiple hands simultaneously
- **Smooth tracking**: Prevents flickering with gesture smoothing
- **Clean UI**: Labels appear above hands with outlined text for visibility

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

2. Run the application:
```bash
python main.py
```

## Controls

- Press 'q' to quit the application
- Press 'ESC' to exit

## Supported Gestures

- 👍 **Thumbs Up**: Thumb extended upward
- ✌️ **Victory**: Index and middle fingers extended
- ✋ **Palm Open**: All fingers extended
- ✊ **Fist**: All fingers closed
- ❓ **Unknown**: Any other hand position

## Project Structure

- `main.py`: Main application entry point
- `hand_detector.py`: Hand detection and landmark extraction
- `gesture_recognizer.py`: Gesture classification logic
- `ui_renderer.py`: UI rendering and visualization
- `requirements.txt`: Project dependencies
