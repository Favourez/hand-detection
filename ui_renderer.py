"""
UI Renderer Module

This module provides clean visualization and UI rendering functionality
for the hand gesture recognition system.
"""

import cv2
import numpy as np
from typing import List, Dict, Tuple, Any
import math


class UIRenderer:
    """
    A class for rendering UI elements and visualizations for hand gesture recognition.
    
    Provides clean, readable text overlays with outlined text for visibility
    on any background.
    """
    
    def __init__(self):
        """Initialize the UIRenderer."""
        # Font settings
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.8
        self.font_thickness = 2
        self.outline_thickness = 4
        
        # Colors (BGR format)
        self.colors = {
            'white': (255, 255, 255),
            'black': (0, 0, 0),
            'green': (0, 255, 0),
            'blue': (255, 0, 0),
            'red': (0, 0, 255),
            'yellow': (0, 255, 255),
            'cyan': (255, 255, 0),
            'magenta': (255, 0, 255),
            'orange': (0, 165, 255),
            'purple': (128, 0, 128)
        }
        
        # Hand colors for multi-hand support
        self.hand_colors = [
            self.colors['green'],
            self.colors['blue'],
            self.colors['red'],
            self.colors['yellow'],
            self.colors['cyan'],
            self.colors['magenta'],
            self.colors['orange'],
            self.colors['purple']
        ]
    
    def render_gesture_labels(self, image: np.ndarray, hands_data: List[Dict[str, Any]],
                            gesture_results: List[Dict[str, Any]]) -> np.ndarray:
        """
        Render gesture labels above detected hands.

        Args:
            image: Input image
            hands_data: List of hand detection data
            gesture_results: List of gesture recognition results

        Returns:
            Image with rendered gesture labels
        """
        annotated_image = image.copy()

        for i, (hand_data, gesture_result) in enumerate(zip(hands_data, gesture_results)):
            landmarks = hand_data['landmarks']
            handedness = hand_data['handedness']

            if not landmarks:
                continue

            # Get hand color - use different colors for left/right hands
            if handedness == "Left":
                hand_color = self.colors['blue']
            else:  # Right hand
                hand_color = self.colors['green']

            # Calculate label position (above the hand)
            hand_center = self._calculate_hand_center(landmarks)
            label_position = self._calculate_label_position(landmarks, hand_center)

            # Create label text
            gesture_name = gesture_result['name']
            gesture_emoji = gesture_result['emoji']
            confidence = gesture_result['confidence']

            # Format label text with larger, more visible text
            main_label = f"{gesture_emoji} {gesture_name}"
            detail_label = f"{handedness} Hand ({confidence:.0%})"

            # Render main label with larger font
            self._draw_outlined_text(
                annotated_image,
                main_label,
                label_position,
                hand_color,
                font_scale=1.2,  # Larger font
                thickness=3
            )

            # Render detail label below main label
            detail_position = (label_position[0], label_position[1] + 40)
            self._draw_outlined_text(
                annotated_image,
                detail_label,
                detail_position,
                hand_color,
                font_scale=0.7,
                thickness=2
            )

            # Draw hand bounding box with thicker lines
            self._draw_hand_bounding_box(annotated_image, landmarks, hand_color, thickness=3)

        return annotated_image
    
    def render_info_panel(self, image: np.ndarray, hands_count: int, fps: float = None,
                         hands_data: List[Dict[str, Any]] = None,
                         gesture_results: List[Dict[str, Any]] = None) -> np.ndarray:
        """
        Render information panel with system stats and current gestures.

        Args:
            image: Input image
            hands_count: Number of detected hands
            fps: Current FPS (optional)
            hands_data: List of hand detection data (optional)
            gesture_results: List of gesture recognition results (optional)

        Returns:
            Image with rendered info panel
        """
        annotated_image = image.copy()
        h, w = image.shape[:2]

        # Panel background - make it taller for gesture display
        panel_height = 120 if hands_count > 0 else 80
        panel_color = (0, 0, 0, 180)  # Semi-transparent black
        overlay = annotated_image.copy()
        cv2.rectangle(overlay, (0, 0), (w, panel_height), panel_color[:3], -1)
        annotated_image = cv2.addWeighted(annotated_image, 0.7, overlay, 0.3, 0)

        # Info text
        info_lines = [
            f"Hands Detected: {hands_count}",
            "Controls: 'q' or 'ESC' to quit"
        ]

        if fps is not None:
            info_lines.insert(1, f"FPS: {fps:.1f}")

        # Render info lines
        y_offset = 25
        for line in info_lines:
            self._draw_outlined_text(
                annotated_image,
                line,
                (10, y_offset),
                self.colors['white'],
                font_scale=0.6,
                thickness=1
            )
            y_offset += 25

        # Display current gestures for both hands
        if hands_data and gesture_results and hands_count > 0:
            y_offset += 10

            # Create gesture status line
            gesture_status = "Current: "
            left_gesture = None
            right_gesture = None

            for hand_data, gesture_result in zip(hands_data, gesture_results):
                handedness = hand_data['handedness']
                emoji = gesture_result['emoji']
                name = gesture_result['name']

                if handedness == "Left":
                    left_gesture = f"L:{emoji}{name}"
                else:
                    right_gesture = f"R:{emoji}{name}"

            # Display both hands' gestures
            if left_gesture and right_gesture:
                gesture_status = f"Left: {left_gesture[2:]} | Right: {right_gesture[2:]}"
            elif left_gesture:
                gesture_status = f"Left Hand: {left_gesture[2:]}"
            elif right_gesture:
                gesture_status = f"Right Hand: {right_gesture[2:]}"

            self._draw_outlined_text(
                annotated_image,
                gesture_status,
                (10, y_offset),
                self.colors['yellow'],
                font_scale=0.8,
                thickness=2
            )

        return annotated_image
    
    def render_instructions(self, image: np.ndarray) -> np.ndarray:
        """
        Render gesture instructions when no hands are detected.
        
        Args:
            image: Input image
            
        Returns:
            Image with rendered instructions
        """
        annotated_image = image.copy()
        h, w = image.shape[:2]
        
        # Instructions text
        instructions = [
            "👋 Show your hand to the camera",
            "Supported gestures:",
            "👍 Thumbs Up",
            "✌️ Victory Sign", 
            "✋ Open Palm",
            "✊ Closed Fist"
        ]
        
        # Calculate center position
        center_x = w // 2
        start_y = h // 2 - (len(instructions) * 30) // 2
        
        # Render instructions
        for i, instruction in enumerate(instructions):
            y_pos = start_y + i * 40
            
            # Get text size for centering
            text_size = cv2.getTextSize(instruction, self.font, 0.8, 2)[0]
            x_pos = center_x - text_size[0] // 2
            
            # Use different color for title
            color = self.colors['yellow'] if i == 0 else self.colors['white']
            font_scale = 1.0 if i == 0 else 0.7
            
            self._draw_outlined_text(
                annotated_image,
                instruction,
                (x_pos, y_pos),
                color,
                font_scale=font_scale,
                thickness=2 if i == 0 else 1
            )
        
        return annotated_image
    
    def _draw_outlined_text(self, image: np.ndarray, text: str, position: Tuple[int, int], 
                           color: Tuple[int, int, int], font_scale: float = 0.8, 
                           thickness: int = 2) -> None:
        """
        Draw text with black outline for visibility on any background.
        
        Args:
            image: Image to draw on
            text: Text to draw
            position: (x, y) position
            color: Text color (BGR)
            font_scale: Font scale
            thickness: Text thickness
        """
        # Draw black outline
        cv2.putText(image, text, position, self.font, font_scale, 
                   self.colors['black'], thickness + 2, cv2.LINE_AA)
        
        # Draw colored text on top
        cv2.putText(image, text, position, self.font, font_scale, 
                   color, thickness, cv2.LINE_AA)
    
    def _calculate_hand_center(self, landmarks: List[List[float]]) -> Tuple[int, int]:
        """
        Calculate the center point of the hand.
        
        Args:
            landmarks: List of hand landmarks
            
        Returns:
            Center point (x, y)
        """
        if not landmarks:
            return (0, 0)
        
        x_coords = [lm[0] for lm in landmarks]
        y_coords = [lm[1] for lm in landmarks]
        
        center_x = int(sum(x_coords) / len(x_coords))
        center_y = int(sum(y_coords) / len(y_coords))
        
        return (center_x, center_y)
    
    def _calculate_label_position(self, landmarks: List[List[float]], 
                                hand_center: Tuple[int, int]) -> Tuple[int, int]:
        """
        Calculate optimal position for gesture label.
        
        Args:
            landmarks: List of hand landmarks
            hand_center: Center point of the hand
            
        Returns:
            Label position (x, y)
        """
        if not landmarks:
            return hand_center
        
        # Find the topmost point of the hand
        min_y = min(lm[1] for lm in landmarks)
        
        # Position label above the hand with some padding
        label_x = hand_center[0] - 50  # Offset to center the text
        label_y = int(min_y - 20)  # Above the hand
        
        # Ensure label stays within image bounds
        label_x = max(10, label_x)
        label_y = max(30, label_y)
        
        return (label_x, label_y)
    
    def _draw_hand_bounding_box(self, image: np.ndarray, landmarks: List[List[float]],
                               color: Tuple[int, int, int], thickness: int = 2) -> None:
        """
        Draw a bounding box around the detected hand.

        Args:
            image: Image to draw on
            landmarks: List of hand landmarks
            color: Box color (BGR)
            thickness: Line thickness
        """
        if not landmarks:
            return

        # Calculate bounding box
        x_coords = [lm[0] for lm in landmarks]
        y_coords = [lm[1] for lm in landmarks]

        min_x, max_x = int(min(x_coords)), int(max(x_coords))
        min_y, max_y = int(min(y_coords)), int(max(y_coords))

        # Add padding
        padding = 20
        min_x = max(0, min_x - padding)
        min_y = max(0, min_y - padding)
        max_x = min(image.shape[1], max_x + padding)
        max_y = min(image.shape[0], max_y + padding)

        # Draw bounding box
        cv2.rectangle(image, (min_x, min_y), (max_x, max_y), color, thickness)
    
    def create_color_palette(self, num_colors: int) -> List[Tuple[int, int, int]]:
        """
        Create a color palette for multiple hands.
        
        Args:
            num_colors: Number of colors needed
            
        Returns:
            List of BGR color tuples
        """
        colors = []
        for i in range(num_colors):
            # Generate colors using HSV and convert to BGR
            hue = int(180 * i / num_colors)
            hsv_color = np.uint8([[[hue, 255, 255]]])
            bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
            colors.append(tuple(map(int, bgr_color)))
        
        return colors

    def render_large_gesture_display(self, image: np.ndarray, hands_data: List[Dict[str, Any]],
                                   gesture_results: List[Dict[str, Any]]) -> np.ndarray:
        """
        Render large, prominent gesture display in the center-bottom of the screen.

        Args:
            image: Input image
            hands_data: List of hand detection data
            gesture_results: List of gesture recognition results

        Returns:
            Image with large gesture display
        """
        if not hands_data or not gesture_results:
            return image

        annotated_image = image.copy()
        h, w = image.shape[:2]

        # Create display area at bottom center
        display_y = h - 150
        display_height = 120

        # Semi-transparent background
        overlay = annotated_image.copy()
        cv2.rectangle(overlay, (0, display_y), (w, h), (0, 0, 0), -1)
        annotated_image = cv2.addWeighted(annotated_image, 0.8, overlay, 0.2, 0)

        # Organize gestures by hand
        left_gesture = None
        right_gesture = None

        for hand_data, gesture_result in zip(hands_data, gesture_results):
            handedness = hand_data['handedness']
            if handedness == "Left":
                left_gesture = gesture_result
            else:
                right_gesture = gesture_result

        # Display gestures side by side
        center_x = w // 2

        if left_gesture and right_gesture:
            # Both hands detected - show side by side
            left_x = center_x - 200
            right_x = center_x + 50

            # Left hand
            left_text = f"{left_gesture['emoji']} {left_gesture['name']}"
            self._draw_outlined_text(
                annotated_image,
                "LEFT HAND",
                (left_x, display_y + 30),
                self.colors['blue'],
                font_scale=0.8,
                thickness=2
            )
            self._draw_outlined_text(
                annotated_image,
                left_text,
                (left_x, display_y + 70),
                self.colors['blue'],
                font_scale=1.5,
                thickness=3
            )

            # Right hand
            right_text = f"{right_gesture['emoji']} {right_gesture['name']}"
            self._draw_outlined_text(
                annotated_image,
                "RIGHT HAND",
                (right_x, display_y + 30),
                self.colors['green'],
                font_scale=0.8,
                thickness=2
            )
            self._draw_outlined_text(
                annotated_image,
                right_text,
                (right_x, display_y + 70),
                self.colors['green'],
                font_scale=1.5,
                thickness=3
            )

        elif left_gesture:
            # Only left hand
            text = f"{left_gesture['emoji']} {left_gesture['name']}"
            label_text = "LEFT HAND"
            color = self.colors['blue']

            # Center the text
            text_size = cv2.getTextSize(text, self.font, 1.8, 3)[0]
            text_x = center_x - text_size[0] // 2

            self._draw_outlined_text(
                annotated_image,
                label_text,
                (center_x - 60, display_y + 30),
                color,
                font_scale=1.0,
                thickness=2
            )
            self._draw_outlined_text(
                annotated_image,
                text,
                (text_x, display_y + 80),
                color,
                font_scale=1.8,
                thickness=4
            )

        elif right_gesture:
            # Only right hand
            text = f"{right_gesture['emoji']} {right_gesture['name']}"
            label_text = "RIGHT HAND"
            color = self.colors['green']

            # Center the text
            text_size = cv2.getTextSize(text, self.font, 1.8, 3)[0]
            text_x = center_x - text_size[0] // 2

            self._draw_outlined_text(
                annotated_image,
                label_text,
                (center_x - 70, display_y + 30),
                color,
                font_scale=1.0,
                thickness=2
            )
            self._draw_outlined_text(
                annotated_image,
                text,
                (text_x, display_y + 80),
                color,
                font_scale=1.8,
                thickness=4
            )

        return annotated_image
