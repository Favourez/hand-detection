"""
Test Script for Hand Gesture Recognition System

This script tests the individual components and overall system functionality.
"""

import cv2
import numpy as np
import sys
import time

# Import our modules
from hand_detector import HandDetector
from gesture_recognizer import GestureRecognizer
from hand_tracker import HandTracker
from ui_renderer import UIRenderer


def test_imports():
    """Test if all modules can be imported successfully."""
    print("🧪 Testing module imports...")
    
    try:
        import cv2
        print(f"✅ OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import mediapipe as mp
        print(f"✅ MediaPipe version: {mp.__version__}")
    except ImportError as e:
        print(f"❌ MediaPipe import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✅ NumPy version: {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    print("✅ All imports successful!")
    return True


def test_components():
    """Test individual components."""
    print("\n🧪 Testing components...")
    
    try:
        # Test HandDetector
        print("Testing HandDetector...")
        detector = HandDetector()
        print("✅ HandDetector initialized")
        
        # Test GestureRecognizer
        print("Testing GestureRecognizer...")
        recognizer = GestureRecognizer()
        print("✅ GestureRecognizer initialized")
        
        # Test HandTracker
        print("Testing HandTracker...")
        tracker = HandTracker()
        print("✅ HandTracker initialized")
        
        # Test UIRenderer
        print("Testing UIRenderer...")
        renderer = UIRenderer()
        print("✅ UIRenderer initialized")
        
        # Cleanup
        detector.close()
        
        print("✅ All components working!")
        return True
        
    except Exception as e:
        print(f"❌ Component test failed: {e}")
        return False


def test_camera():
    """Test camera access."""
    print("\n🧪 Testing camera access...")
    
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Could not open camera")
            return False
        
        ret, frame = cap.read()
        if not ret:
            print("❌ Could not read frame from camera")
            cap.release()
            return False
        
        print(f"✅ Camera working! Frame shape: {frame.shape}")
        cap.release()
        return True
        
    except Exception as e:
        print(f"❌ Camera test failed: {e}")
        return False


def test_gesture_recognition():
    """Test gesture recognition with dummy data."""
    print("\n🧪 Testing gesture recognition...")
    
    try:
        recognizer = GestureRecognizer()
        
        # Create dummy landmarks (21 points for a hand)
        dummy_landmarks = []
        for i in range(21):
            dummy_landmarks.append([100 + i * 5, 200 + i * 3, 0.0])
        
        # Test gesture recognition
        result = recognizer.recognize_gesture(dummy_landmarks, "Right")
        
        print(f"✅ Gesture recognition working!")
        print(f"   Result: {result['name']} {result['emoji']} ({result['confidence']:.1%})")
        
        return True
        
    except Exception as e:
        print(f"❌ Gesture recognition test failed: {e}")
        return False


def run_quick_test():
    """Run a quick test of the entire system."""
    print("\n🧪 Running quick system test...")
    
    try:
        # Initialize components
        detector = HandDetector(max_num_hands=1)
        recognizer = GestureRecognizer()
        tracker = HandTracker(max_hands=1)
        renderer = UIRenderer()
        
        # Create a test image
        test_image = np.zeros((480, 640, 3), dtype=np.uint8)
        test_image[:] = (50, 50, 50)  # Dark gray background
        
        # Process the test image
        processed_image, hands_data = detector.detect_hands(test_image)
        
        if hands_data:
            print("✅ Hands detected in test image")
        else:
            print("ℹ️ No hands detected in test image (expected)")
        
        # Test UI rendering
        result_image = renderer.render_instructions(test_image)
        result_image = renderer.render_info_panel(result_image, 0)
        
        print("✅ UI rendering working!")
        
        # Cleanup
        detector.close()
        
        return True
        
    except Exception as e:
        print(f"❌ Quick system test failed: {e}")
        return False


def main():
    """Run all tests."""
    print("🤚 Hand Gesture Recognition System - Test Suite")
    print("=" * 50)
    
    all_passed = True
    
    # Run tests
    tests = [
        ("Module Imports", test_imports),
        ("Components", test_components),
        ("Camera Access", test_camera),
        ("Gesture Recognition", test_gesture_recognition),
        ("Quick System Test", run_quick_test)
    ]
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        if not test_func():
            all_passed = False
            print(f"❌ {test_name} FAILED")
        else:
            print(f"✅ {test_name} PASSED")
    
    print("\n" + "="*50)
    if all_passed:
        print("🎉 ALL TESTS PASSED!")
        print("\n🚀 You can now run the main application:")
        print("   python main.py")
    else:
        print("❌ SOME TESTS FAILED!")
        print("\n🔧 Please check the error messages above and fix any issues.")
    
    print("\n📋 Usage:")
    print("   python main.py [camera_id] [max_hands]")
    print("   Example: python main.py 0 2")


if __name__ == "__main__":
    main()
