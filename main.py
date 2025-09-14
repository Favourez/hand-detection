"""
Hand Gesture Recognition System - Main Application

A real-time hand gesture recognition system built with Python, OpenCV, and MediaPipe.
Supports multiple hands, gesture smoothing, and clean UI visualization.

Author: AI Assistant
Date: 2025-09-14
"""

import cv2
import numpy as np
import time
import sys
from typing import List, Dict, Any, Optional

# Import our custom modules
from hand_detector import HandDetector
from gesture_recognizer import GestureRecognizer
from hand_tracker import HandTracker
from ui_renderer import UIRenderer


class HandGestureApp:
    """
    Main application class for the hand gesture recognition system.
    
    Features:
    - Real-time hand detection and gesture recognition
    - Multi-hand support with tracking
    - Smooth gesture recognition to prevent flickering
    - Clean UI with gesture labels and system info
    """
    
    def __init__(self, camera_id: int = 0, max_hands: int = 2):
        """
        Initialize the Hand Gesture Recognition Application.
        
        Args:
            camera_id: Camera device ID (default: 0)
            max_hands: Maximum number of hands to detect (default: 2)
        """
        self.camera_id = camera_id
        self.max_hands = max_hands
        
        # Initialize components
        self.hand_detector = None
        self.gesture_recognizer = None
        self.hand_tracker = None
        self.ui_renderer = None
        self.cap = None
        
        # Performance tracking
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0.0
        
        # Application state
        self.running = False
        
    def initialize(self) -> bool:
        """
        Initialize all components and camera.
        
        Returns:
            True if initialization successful, False otherwise
        """
        try:
            print("🚀 Initializing Hand Gesture Recognition System...")
            
            # Initialize camera
            print("📷 Setting up camera...")
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                print(f"❌ Error: Could not open camera {self.camera_id}")
                return False
            
            # Set camera properties for better performance
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Initialize components
            print("🤖 Initializing AI components...")
            self.hand_detector = HandDetector(
                max_num_hands=self.max_hands,
                min_detection_confidence=0.6,  # Lowered for better detection
                min_tracking_confidence=0.4    # Lowered for better tracking
            )

            self.gesture_recognizer = GestureRecognizer(smoothing_window=3)  # Faster response
            self.hand_tracker = HandTracker(
                max_hands=self.max_hands,
                smoothing_window=3,  # Faster response for real-time
                distance_threshold=150.0  # Increased for better tracking
            )
            
            self.ui_renderer = UIRenderer()
            
            print("✅ Initialization complete!")
            print("\n📋 Controls:")
            print("   - Press 'q' or 'ESC' to quit")
            print("   - Show your hands to the camera")
            print("\n🎯 Supported Gestures:")
            print("   👍 Thumbs Up")
            print("   ✌️ Victory Sign")
            print("   ✋ Open Palm")
            print("   ✊ Closed Fist")
            print("\n🎬 Starting camera feed...\n")
            
            return True
            
        except Exception as e:
            print(f"❌ Initialization error: {e}")
            return False
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame for hand detection and gesture recognition.

        Args:
            frame: Input frame from camera

        Returns:
            Processed frame with annotations
        """
        try:
            # Detect hands
            processed_frame, hands_data = self.hand_detector.detect_hands(frame)

            if hands_data:
                # Recognize gestures for each hand
                gesture_results = []
                for hand_data in hands_data:
                    try:
                        gesture_result = self.gesture_recognizer.recognize_gesture(
                            hand_data['landmarks'],
                            hand_data['handedness']
                        )
                        gesture_results.append(gesture_result)
                    except Exception as e:
                        print(f"⚠️ Gesture recognition error: {e}")
                        # Create a default unknown gesture result
                        gesture_results.append({
                            'gesture': 'unknown',
                            'name': 'Unknown',
                            'emoji': '❓',
                            'confidence': 0.0
                        })

                # Update hand tracking
                try:
                    tracked_hands = self.hand_tracker.update_hands(hands_data, gesture_results)
                except Exception as e:
                    print(f"⚠️ Hand tracking error: {e}")
                    # Fallback to basic rendering without tracking
                    tracked_hands = []
                    for hand_data, gesture_result in zip(hands_data, gesture_results):
                        tracked_hands.append({
                            'hand_id': 'fallback',
                            'landmarks': hand_data['landmarks'],
                            'handedness': hand_data['handedness'],
                            'confidence': hand_data['confidence'],
                            'gesture_result': gesture_result,
                            'tracking_confidence': hand_data['confidence'],
                            'frames_tracked': 1
                        })

                # Extract data for rendering
                render_hands_data = []
                render_gesture_results = []

                for tracked_hand in tracked_hands:
                    render_hands_data.append({
                        'landmarks': tracked_hand['landmarks'],
                        'handedness': tracked_hand['handedness'],
                        'confidence': tracked_hand['confidence']
                    })
                    render_gesture_results.append(tracked_hand['gesture_result'])

                # Draw hand landmarks (use original hands_data which has raw_landmarks)
                annotated_frame = self.hand_detector.draw_landmarks(processed_frame, hands_data)

                # Render gesture labels
                annotated_frame = self.ui_renderer.render_gesture_labels(
                    annotated_frame, render_hands_data, render_gesture_results
                )

                # Render large gesture display
                annotated_frame = self.ui_renderer.render_large_gesture_display(
                    annotated_frame, render_hands_data, render_gesture_results
                )

                # Render info panel with gesture info
                annotated_frame = self.ui_renderer.render_info_panel(
                    annotated_frame, len(tracked_hands), self.current_fps,
                    render_hands_data, render_gesture_results
                )

            else:
                # No hands detected - show instructions
                annotated_frame = self.ui_renderer.render_instructions(processed_frame)
                annotated_frame = self.ui_renderer.render_info_panel(
                    annotated_frame, 0, self.current_fps
                )

            return annotated_frame

        except Exception as e:
            print(f"❌ Frame processing error: {e}")
            # Return original frame with error message
            error_frame = frame.copy()
            cv2.putText(error_frame, f"Error: {str(e)[:50]}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            return error_frame
    
    def update_fps(self) -> None:
        """Update FPS calculation."""
        self.fps_counter += 1
        current_time = time.time()
        
        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time
    
    def run(self) -> None:
        """
        Main application loop.
        """
        if not self.initialize():
            return
        
        self.running = True
        
        try:
            while self.running:
                # Read frame from camera
                ret, frame = self.cap.read()
                if not ret:
                    print("❌ Error: Could not read frame from camera")
                    break
                
                # Flip frame horizontally for mirror effect
                frame = cv2.flip(frame, 1)
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Update FPS
                self.update_fps()
                
                # Display frame
                cv2.imshow('Hand Gesture Recognition', processed_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:  # 'q' or ESC
                    print("👋 Shutting down...")
                    break
                    
        except KeyboardInterrupt:
            print("\n👋 Interrupted by user")
        except Exception as e:
            print(f"❌ Runtime error: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self) -> None:
        """Clean up resources."""
        print("🧹 Cleaning up resources...")
        
        self.running = False
        
        if self.cap:
            self.cap.release()
        
        if self.hand_detector:
            self.hand_detector.close()
        
        cv2.destroyAllWindows()
        print("✅ Cleanup complete")


def main():
    """Main entry point."""
    print("🤚 Hand Gesture Recognition System")
    print("=" * 40)
    
    # Check for command line arguments
    camera_id = 0
    max_hands = 2
    
    if len(sys.argv) > 1:
        try:
            camera_id = int(sys.argv[1])
            print(f"📷 Using camera ID: {camera_id}")
        except ValueError:
            print("⚠️ Invalid camera ID, using default (0)")
    
    if len(sys.argv) > 2:
        try:
            max_hands = int(sys.argv[2])
            max_hands = max(1, min(max_hands, 4))  # Limit between 1-4
            print(f"🤚 Max hands: {max_hands}")
        except ValueError:
            print("⚠️ Invalid max hands value, using default (2)")
    
    # Create and run application
    app = HandGestureApp(camera_id=camera_id, max_hands=max_hands)
    app.run()


if __name__ == "__main__":
    main()
