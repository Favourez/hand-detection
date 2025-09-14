"""
Enhanced debug version to find the exact error location
"""

import cv2
import numpy as np
import traceback
from hand_detector import HandDetector
from gesture_recognizer import GestureRecognizer
from hand_tracker import HandTracker
from ui_renderer import UIRenderer

def main():
    print("🔍 Enhanced Debug - Finding the exact error location")
    
    # Initialize components
    print("Initializing components...")
    detector = HandDetector(max_num_hands=2)
    recognizer = GestureRecognizer()
    tracker = HandTracker(max_hands=2)
    renderer = UIRenderer()
    
    # Open camera
    print("Opening camera...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open camera")
        return
    
    print("✅ Camera opened. Show your hands to test. Press 'q' to quit.")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        frame = cv2.flip(frame, 1)
        
        try:
            print(f"\n--- Frame {frame_count} ---")
            
            # Step 1: Detect hands
            print("Step 1: Detecting hands...")
            processed_frame, hands_data = detector.detect_hands(frame)
            print(f"✅ Detected {len(hands_data)} hands")
            
            if hands_data:
                # Step 2: Check hands_data structure
                print("Step 2: Checking hands_data structure...")
                for i, hand_data in enumerate(hands_data):
                    print(f"  Hand {i+1} keys: {list(hand_data.keys())}")
                    if 'raw_landmarks' in hand_data:
                        print(f"    raw_landmarks type: {type(hand_data['raw_landmarks'])}")
                    else:
                        print("    ❌ raw_landmarks missing!")
                
                # Step 3: Test gesture recognition
                print("Step 3: Testing gesture recognition...")
                gesture_results = []
                for i, hand_data in enumerate(hands_data):
                    try:
                        gesture_result = recognizer.recognize_gesture(
                            hand_data['landmarks'],
                            hand_data['handedness']
                        )
                        gesture_results.append(gesture_result)
                        print(f"  Hand {i+1}: {gesture_result['emoji']} {gesture_result['name']}")
                    except Exception as e:
                        print(f"  ❌ Gesture recognition error for hand {i+1}: {e}")
                        traceback.print_exc()
                        gesture_results.append({
                            'gesture': 'unknown',
                            'name': 'Unknown',
                            'emoji': '❓',
                            'confidence': 0.0
                        })
                
                # Step 4: Test hand tracking
                print("Step 4: Testing hand tracking...")
                try:
                    tracked_hands = tracker.update_hands(hands_data, gesture_results)
                    print(f"  ✅ Tracked {len(tracked_hands)} hands")
                except Exception as e:
                    print(f"  ❌ Hand tracking error: {e}")
                    traceback.print_exc()
                    tracked_hands = []
                
                # Step 5: Test landmark drawing
                print("Step 5: Testing landmark drawing...")
                try:
                    annotated_frame = detector.draw_landmarks(processed_frame, hands_data)
                    print("  ✅ Landmarks drawn successfully")
                except Exception as e:
                    print(f"  ❌ Landmark drawing error: {e}")
                    traceback.print_exc()
                    annotated_frame = processed_frame
                
                # Step 6: Test gesture label rendering
                print("Step 6: Testing gesture label rendering...")
                try:
                    annotated_frame = renderer.render_gesture_labels(
                        annotated_frame, hands_data, gesture_results
                    )
                    print("  ✅ Gesture labels rendered successfully")
                except Exception as e:
                    print(f"  ❌ Gesture label rendering error: {e}")
                    traceback.print_exc()
                
                # Step 7: Test large gesture display
                print("Step 7: Testing large gesture display...")
                try:
                    annotated_frame = renderer.render_large_gesture_display(
                        annotated_frame, hands_data, gesture_results
                    )
                    print("  ✅ Large gesture display rendered successfully")
                except Exception as e:
                    print(f"  ❌ Large gesture display error: {e}")
                    traceback.print_exc()
                
                # Step 8: Test info panel
                print("Step 8: Testing info panel...")
                try:
                    annotated_frame = renderer.render_info_panel(
                        annotated_frame, len(hands_data), 30.0, hands_data, gesture_results
                    )
                    print("  ✅ Info panel rendered successfully")
                except Exception as e:
                    print(f"  ❌ Info panel error: {e}")
                    traceback.print_exc()
            
            else:
                # No hands detected
                annotated_frame = renderer.render_instructions(processed_frame)
                annotated_frame = renderer.render_info_panel(annotated_frame, 0, 30.0)
            
            # Display frame
            cv2.imshow('Enhanced Debug', annotated_frame)
            
            print("✅ Frame processed successfully")
            
        except Exception as e:
            print(f"❌ Major frame processing error: {e}")
            traceback.print_exc()
            cv2.imshow('Enhanced Debug', frame)
        
        # Check for quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    print("✅ Debug completed")

if __name__ == "__main__":
    main()
