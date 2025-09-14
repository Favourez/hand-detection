"""
Debug version of the Hand Gesture Recognition System
This version includes verbose logging to help identify issues.
"""

import cv2
import numpy as np
import time
import sys
import traceback
from typing import List, Dict, Any, Optional

print("🔧 Debug Mode - Starting Hand Gesture Recognition System")
print("=" * 60)

try:
    print("📦 Importing modules...")
    from hand_detector import HandDetector
    print("✅ HandDetector imported")
    
    from gesture_recognizer import GestureRecognizer
    print("✅ GestureRecognizer imported")
    
    from hand_tracker import HandTracker
    print("✅ HandTracker imported")
    
    from ui_renderer import UIRenderer
    print("✅ UIRenderer imported")
    
except Exception as e:
    print(f"❌ Import error: {e}")
    traceback.print_exc()
    sys.exit(1)

def test_camera():
    """Test camera functionality."""
    print("\n📷 Testing camera...")
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Could not open camera")
            return False
        
        ret, frame = cap.read()
        if not ret:
            print("❌ Could not read frame")
            cap.release()
            return False
        
        print(f"✅ Camera working! Frame shape: {frame.shape}")
        cap.release()
        return True
    except Exception as e:
        print(f"❌ Camera error: {e}")
        return False

def test_components():
    """Test component initialization."""
    print("\n🧪 Testing components...")
    try:
        print("Initializing HandDetector...")
        detector = HandDetector(max_num_hands=2)
        print("✅ HandDetector OK")
        
        print("Initializing GestureRecognizer...")
        recognizer = GestureRecognizer()
        print("✅ GestureRecognizer OK")
        
        print("Initializing HandTracker...")
        tracker = HandTracker()
        print("✅ HandTracker OK")
        
        print("Initializing UIRenderer...")
        renderer = UIRenderer()
        print("✅ UIRenderer OK")
        
        detector.close()
        return True
    except Exception as e:
        print(f"❌ Component error: {e}")
        traceback.print_exc()
        return False

def run_simple_test():
    """Run a simple test with camera."""
    print("\n🎬 Running simple camera test...")
    
    try:
        # Initialize components
        print("Initializing components...")
        detector = HandDetector(max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.4)
        recognizer = GestureRecognizer()
        renderer = UIRenderer()
        
        # Open camera
        print("Opening camera...")
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Could not open camera")
            return False
        
        print("✅ Camera opened successfully")
        print("📋 Controls: Press 'q' to quit, 'ESC' to exit")
        print("🎯 Show your hand to test gesture recognition")
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Could not read frame")
                break
            
            frame_count += 1
            
            # Flip frame for mirror effect
            frame = cv2.flip(frame, 1)
            
            try:
                # Process frame
                processed_frame, hands_data = detector.detect_hands(frame)
                
                if hands_data:
                    print(f"📋 Frame {frame_count}: Detected {len(hands_data)} hand(s)")
                    
                    # Test gesture recognition
                    for i, hand_data in enumerate(hands_data):
                        try:
                            gesture_result = recognizer.recognize_gesture(
                                hand_data['landmarks'],
                                hand_data['handedness']
                            )
                            print(f"   Hand {i+1}: {gesture_result['emoji']} {gesture_result['name']} ({gesture_result['confidence']:.1%})")
                        except Exception as e:
                            print(f"   ⚠️ Gesture recognition error for hand {i+1}: {e}")
                
                # Render enhanced UI
                if hands_data:
                    # Recognize gestures for rendering
                    gesture_results = []
                    for hand_data in hands_data:
                        try:
                            gesture_result = recognizer.recognize_gesture(
                                hand_data['landmarks'],
                                hand_data['handedness']
                            )
                            gesture_results.append(gesture_result)
                        except Exception as e:
                            print(f"   ⚠️ Gesture error: {e}")
                            gesture_results.append({
                                'gesture': 'unknown',
                                'name': 'Unknown',
                                'emoji': '❓',
                                'confidence': 0.0
                            })

                    # Draw landmarks and labels
                    annotated_frame = detector.draw_landmarks(processed_frame, hands_data)
                    annotated_frame = renderer.render_gesture_labels(annotated_frame, hands_data, gesture_results)
                    annotated_frame = renderer.render_large_gesture_display(annotated_frame, hands_data, gesture_results)
                else:
                    annotated_frame = renderer.render_instructions(processed_frame)
                
                # Show FPS every 30 frames
                if frame_count % 30 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed
                    print(f"📊 FPS: {fps:.1f}")
                
                # Display frame
                cv2.imshow('Debug - Hand Gesture Recognition', annotated_frame)
                
            except Exception as e:
                print(f"⚠️ Frame processing error: {e}")
                cv2.imshow('Debug - Hand Gesture Recognition', frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # 'q' or ESC
                print("👋 Exiting...")
                break
        
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        
        print("✅ Test completed successfully")
        return True
        
    except Exception as e:
        print(f"❌ Test error: {e}")
        traceback.print_exc()
        return False

def main():
    """Main debug function."""
    print("🚀 Starting debug tests...")
    
    # Test camera
    if not test_camera():
        print("❌ Camera test failed")
        return
    
    # Test components
    if not test_components():
        print("❌ Component test failed")
        return
    
    # Run simple test
    print("\n" + "="*60)
    print("🎬 Starting live camera test...")
    print("   This will open a camera window.")
    print("   Show your hand to test gesture recognition.")
    print("   Press 'q' or ESC to quit.")
    print("="*60)
    
    input("Press Enter to continue...")
    
    if run_simple_test():
        print("🎉 All tests passed!")
    else:
        print("❌ Some tests failed")

if __name__ == "__main__":
    main()
