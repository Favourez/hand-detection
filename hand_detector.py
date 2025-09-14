"""
Hand Detection Module using MediaPipe

This module provides hand detection and landmark extraction functionality
using Google's MediaPipe framework.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import List, Tuple, Optional, Dict, Any


class HandDetector:
    """
    A class for detecting hands and extracting landmarks using MediaPipe.
    
    Attributes:
        mp_hands: MediaPipe hands solution
        hands: MediaPipe hands detector
        mp_drawing: MediaPipe drawing utilities
        mp_drawing_styles: MediaPipe drawing styles
    """
    
    def __init__(self, 
                 static_image_mode: bool = False,
                 max_num_hands: int = 2,
                 min_detection_confidence: float = 0.7,
                 min_tracking_confidence: float = 0.5):
        """
        Initialize the HandDetector.
        
        Args:
            static_image_mode: Whether to treat input as static images
            max_num_hands: Maximum number of hands to detect
            min_detection_confidence: Minimum confidence for hand detection
            min_tracking_confidence: Minimum confidence for hand tracking
        """
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
    def detect_hands(self, image: np.ndarray) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Detect hands in the given image and extract landmarks.
        
        Args:
            image: Input image as numpy array (BGR format)
            
        Returns:
            Tuple containing:
            - Processed image (RGB format)
            - List of hand data dictionaries containing landmarks and handedness
        """
        # Convert BGR to RGB for MediaPipe
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        rgb_image.flags.writeable = False
        
        # Process the image
        results = self.hands.process(rgb_image)
        
        # Convert back to BGR for OpenCV
        rgb_image.flags.writeable = True
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        
        hands_data = []
        
        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                # Extract landmark coordinates
                landmarks = []
                h, w, _ = image.shape
                
                for landmark in hand_landmarks.landmark:
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    z = landmark.z
                    landmarks.append([x, y, z])
                
                # Get handedness (Left/Right)
                hand_label = handedness.classification[0].label
                hand_score = handedness.classification[0].score
                
                hand_data = {
                    'landmarks': landmarks,
                    'handedness': hand_label,
                    'confidence': hand_score,
                    'raw_landmarks': hand_landmarks
                }
                
                hands_data.append(hand_data)
        
        return bgr_image, hands_data
    
    def draw_landmarks(self, image: np.ndarray, hands_data: List[Dict[str, Any]]) -> np.ndarray:
        """
        Draw hand landmarks on the image.

        Args:
            image: Input image
            hands_data: List of hand data dictionaries

        Returns:
            Image with drawn landmarks
        """
        annotated_image = image.copy()

        for hand_data in hands_data:
            # Check if raw_landmarks exists, if not, skip drawing landmarks
            if 'raw_landmarks' in hand_data and hand_data['raw_landmarks'] is not None:
                raw_landmarks = hand_data['raw_landmarks']

                # Draw landmarks
                self.mp_drawing.draw_landmarks(
                    annotated_image,
                    raw_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    self.mp_drawing_styles.get_default_hand_connections_style()
                )
            else:
                # If no raw landmarks, draw simple circles at landmark positions
                landmarks = hand_data.get('landmarks', [])
                for landmark in landmarks:
                    if len(landmark) >= 2:
                        x, y = int(landmark[0]), int(landmark[1])
                        cv2.circle(annotated_image, (x, y), 3, (0, 255, 0), -1)

        return annotated_image
    
    def get_landmark_positions(self, landmarks: List[List[float]]) -> Dict[str, Tuple[int, int]]:
        """
        Get specific landmark positions by name.
        
        Args:
            landmarks: List of landmark coordinates
            
        Returns:
            Dictionary mapping landmark names to (x, y) coordinates
        """
        # MediaPipe hand landmark indices
        landmark_names = {
            'WRIST': 0,
            'THUMB_CMC': 1, 'THUMB_MCP': 2, 'THUMB_IP': 3, 'THUMB_TIP': 4,
            'INDEX_FINGER_MCP': 5, 'INDEX_FINGER_PIP': 6, 'INDEX_FINGER_DIP': 7, 'INDEX_FINGER_TIP': 8,
            'MIDDLE_FINGER_MCP': 9, 'MIDDLE_FINGER_PIP': 10, 'MIDDLE_FINGER_DIP': 11, 'MIDDLE_FINGER_TIP': 12,
            'RING_FINGER_MCP': 13, 'RING_FINGER_PIP': 14, 'RING_FINGER_DIP': 15, 'RING_FINGER_TIP': 16,
            'PINKY_MCP': 17, 'PINKY_PIP': 18, 'PINKY_DIP': 19, 'PINKY_TIP': 20
        }
        
        positions = {}
        for name, index in landmark_names.items():
            if index < len(landmarks):
                positions[name] = (landmarks[index][0], landmarks[index][1])
        
        return positions
    
    def calculate_distance(self, point1: Tuple[int, int], point2: Tuple[int, int]) -> float:
        """
        Calculate Euclidean distance between two points.
        
        Args:
            point1: First point (x, y)
            point2: Second point (x, y)
            
        Returns:
            Distance between the points
        """
        return np.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def close(self):
        """Close the MediaPipe hands detector."""
        if self.hands:
            self.hands.close()
