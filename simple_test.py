"""
Simple test to isolate the hand detection issue
"""

import cv2
import numpy as np
from hand_detector import HandDetector
from gesture_recognizer import GestureRecognizer
from ui_renderer import UIRenderer

def main():
    print("🧪 Simple Hand Detection Test")
    
    # Initialize components
    detector = HandDetector(max_num_hands=2)
    recognizer = GestureRecognizer()
    renderer = UIRenderer()
    
    # Open camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open camera")
        return
    
    print("✅ Camera opened. Press 'q' to quit.")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        frame = cv2.flip(frame, 1)
        
        try:
            # Detect hands
            processed_frame, hands_data = detector.detect_hands(frame)
            
            if hands_data:
                print(f"Frame {frame_count}: Detected {len(hands_data)} hands")
                
                # Test gesture recognition
                for i, hand_data in enumerate(hands_data):
                    print(f"  Hand {i+1} keys: {list(hand_data.keys())}")
                    
                    # Test gesture recognition
                    gesture_result = recognizer.recognize_gesture(
                        hand_data['landmarks'],
                        hand_data['handedness']
                    )
                    print(f"  Gesture: {gesture_result['emoji']} {gesture_result['name']}")
                
                # Try to draw landmarks
                try:
                    annotated_frame = detector.draw_landmarks(processed_frame, hands_data)
                    print("  ✅ Landmarks drawn successfully")
                except Exception as e:
                    print(f"  ❌ Landmark drawing error: {e}")
                    annotated_frame = processed_frame
                
                # Try to render labels
                try:
                    gesture_results = []
                    for hand_data in hands_data:
                        gesture_result = recognizer.recognize_gesture(
                            hand_data['landmarks'],
                            hand_data['handedness']
                        )
                        gesture_results.append(gesture_result)
                    
                    annotated_frame = renderer.render_gesture_labels(
                        annotated_frame, hands_data, gesture_results
                    )
                    print("  ✅ Labels rendered successfully")
                except Exception as e:
                    print(f"  ❌ Label rendering error: {e}")
            
            else:
                annotated_frame = processed_frame
            
            # Display frame
            cv2.imshow('Simple Test', annotated_frame)
            
        except Exception as e:
            print(f"❌ Frame processing error: {e}")
            cv2.imshow('Simple Test', frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("✅ Test completed")

if __name__ == "__main__":
    main()
