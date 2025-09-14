"""
Gesture Recognition Module

This module provides gesture classification functionality based on hand landmarks.
Supports recognition of common gestures like thumbs up, victory, palm open, fist, etc.
"""

import numpy as np
from typing import List, Dict, Tuple, Any
from collections import deque
import math


class GestureRecognizer:
    """
    A class for recognizing hand gestures based on landmark positions.
    
    Supports gestures:
    - Thumbs Up 👍
    - Victory ✌️ 
    - Palm Open ✋
    - Fist ✊
    - Unknown ❓
    """
    
    def __init__(self, smoothing_window: int = 5):
        """
        Initialize the GestureRecognizer.
        
        Args:
            smoothing_window: Number of frames to use for gesture smoothing
        """
        self.smoothing_window = smoothing_window
        self.gesture_history = {}  # Track gesture history for each hand
        
        # Gesture mappings
        self.gesture_emojis = {
            'thumbs_up': '👍',
            'victory': '✌️',
            'palm_open': '✋',
            'fist': '✊',
            'unknown': '❓'
        }
        
        self.gesture_names = {
            'thumbs_up': 'Thumbs Up',
            'victory': 'Victory',
            'palm_open': 'Palm Open',
            'fist': 'Fist',
            'unknown': 'Unknown'
        }
    
    def recognize_gesture(self, landmarks: List[List[float]], handedness: str, hand_id: str = None) -> Dict[str, Any]:
        """
        Recognize gesture from hand landmarks.

        Args:
            landmarks: List of 21 hand landmarks [x, y, z]
            handedness: Hand label ('Left' or 'Right')
            hand_id: Unique identifier for the hand (for tracking)

        Returns:
            Dictionary containing gesture information
        """
        try:
            if len(landmarks) != 21:
                return self._create_gesture_result('unknown', 0.0)

            # Convert landmarks to numpy array for easier processing
            landmarks_array = np.array(landmarks, dtype=np.float32)

            # Check for invalid landmarks
            if np.any(np.isnan(landmarks_array)) or np.any(np.isinf(landmarks_array)):
                return self._create_gesture_result('unknown', 0.0)

            # Normalize landmarks relative to wrist
            normalized_landmarks = self._normalize_landmarks(landmarks_array)

            # Check each gesture
            gesture_scores = {
                'thumbs_up': self._check_thumbs_up(normalized_landmarks, handedness),
                'victory': self._check_victory(normalized_landmarks),
                'palm_open': self._check_palm_open(normalized_landmarks),
                'fist': self._check_fist(normalized_landmarks)
            }

            # Find the gesture with highest confidence
            best_gesture = max(gesture_scores.items(), key=lambda x: x[1])
            gesture_name, confidence = best_gesture

            # Apply threshold for unknown gesture
            if confidence < 0.5:  # Lowered threshold for better detection
                gesture_name = 'unknown'
                confidence = max(0.1, 1.0 - max(gesture_scores.values()))

            # Apply smoothing if hand_id is provided
            if hand_id:
                gesture_name = self._apply_smoothing(hand_id, gesture_name)

            return self._create_gesture_result(gesture_name, confidence)

        except Exception as e:
            print(f"⚠️ Gesture recognition error: {e}")
            return self._create_gesture_result('unknown', 0.0)
    
    def _normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize landmarks relative to wrist position.

        Args:
            landmarks: Array of landmarks [21, 3]

        Returns:
            Normalized landmarks
        """
        try:
            wrist = landmarks[0]  # Wrist is landmark 0
            normalized = landmarks - wrist

            # Scale by hand size (distance from wrist to middle finger MCP)
            hand_size = np.linalg.norm(normalized[9])  # Middle finger MCP
            if hand_size > 1e-6:  # Avoid division by very small numbers
                normalized = normalized / hand_size
            else:
                # If hand size is too small, return original landmarks
                normalized = landmarks

            return normalized
        except Exception as e:
            print(f"⚠️ Landmark normalization error: {e}")
            return landmarks
    
    def _check_thumbs_up(self, landmarks: np.ndarray, handedness: str) -> float:
        """Check if the gesture is thumbs up."""
        # Thumb tip (4), thumb IP (3), thumb MCP (2)
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_mcp = landmarks[2]
        
        # Index finger tip (8) and MCP (5)
        index_tip = landmarks[8]
        index_mcp = landmarks[5]
        
        # Middle finger tip (12) and MCP (9)
        middle_tip = landmarks[12]
        middle_mcp = landmarks[9]
        
        # Ring finger tip (16) and MCP (13)
        ring_tip = landmarks[16]
        ring_mcp = landmarks[13]
        
        # Pinky tip (20) and MCP (17)
        pinky_tip = landmarks[20]
        pinky_mcp = landmarks[17]
        
        score = 0.0
        
        # Check if thumb is extended upward
        if thumb_tip[1] < thumb_ip[1] < thumb_mcp[1]:  # Y decreases upward
            score += 0.3
        
        # Check if other fingers are folded
        fingers_folded = 0
        if index_tip[1] > index_mcp[1]:  # Index finger folded
            fingers_folded += 1
        if middle_tip[1] > middle_mcp[1]:  # Middle finger folded
            fingers_folded += 1
        if ring_tip[1] > ring_mcp[1]:  # Ring finger folded
            fingers_folded += 1
        if pinky_tip[1] > pinky_mcp[1]:  # Pinky folded
            fingers_folded += 1
        
        score += (fingers_folded / 4.0) * 0.7
        
        return min(score, 1.0)
    
    def _check_victory(self, landmarks: np.ndarray) -> float:
        """Check if the gesture is victory sign (peace sign)."""
        # Index finger tip (8) and MCP (5)
        index_tip = landmarks[8]
        index_mcp = landmarks[5]
        
        # Middle finger tip (12) and MCP (9)
        middle_tip = landmarks[12]
        middle_mcp = landmarks[9]
        
        # Ring finger tip (16) and MCP (13)
        ring_tip = landmarks[16]
        ring_mcp = landmarks[13]
        
        # Pinky tip (20) and MCP (17)
        pinky_tip = landmarks[20]
        pinky_mcp = landmarks[17]
        
        # Thumb tip (4) and MCP (2)
        thumb_tip = landmarks[4]
        thumb_mcp = landmarks[2]
        
        score = 0.0
        
        # Check if index and middle fingers are extended
        if index_tip[1] < index_mcp[1] and middle_tip[1] < middle_mcp[1]:
            score += 0.4
        
        # Check if ring and pinky are folded
        if ring_tip[1] > ring_mcp[1] and pinky_tip[1] > pinky_mcp[1]:
            score += 0.3
        
        # Check if thumb is folded or neutral
        if thumb_tip[1] > thumb_mcp[1] - 0.1:  # Allow some tolerance
            score += 0.3
        
        return min(score, 1.0)
    
    def _check_palm_open(self, landmarks: np.ndarray) -> float:
        """Check if the gesture is open palm."""
        score = 0.0
        extended_fingers = 0
        
        # Check each finger
        finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        finger_mcps = [2, 5, 9, 13, 17]   # Corresponding MCPs
        
        for tip_idx, mcp_idx in zip(finger_tips, finger_mcps):
            tip = landmarks[tip_idx]
            mcp = landmarks[mcp_idx]
            
            # For thumb, check x-axis extension; for others, check y-axis
            if tip_idx == 4:  # Thumb
                if abs(tip[0]) > abs(mcp[0]):  # Thumb extended outward
                    extended_fingers += 1
            else:  # Other fingers
                if tip[1] < mcp[1]:  # Finger extended upward
                    extended_fingers += 1
        
        score = extended_fingers / 5.0
        return score
    
    def _check_fist(self, landmarks: np.ndarray) -> float:
        """Check if the gesture is a closed fist."""
        score = 0.0
        folded_fingers = 0
        
        # Check each finger
        finger_tips = [4, 8, 12, 16, 20]  # Thumb, Index, Middle, Ring, Pinky
        finger_mcps = [2, 5, 9, 13, 17]   # Corresponding MCPs
        
        for tip_idx, mcp_idx in zip(finger_tips, finger_mcps):
            tip = landmarks[tip_idx]
            mcp = landmarks[mcp_idx]
            
            # For thumb, check if it's close to palm; for others, check if folded
            if tip_idx == 4:  # Thumb
                if abs(tip[0]) < abs(mcp[0]) * 0.7:  # Thumb close to palm
                    folded_fingers += 1
            else:  # Other fingers
                if tip[1] > mcp[1] - 0.05:  # Finger folded (with tolerance)
                    folded_fingers += 1
        
        score = folded_fingers / 5.0
        return score
    
    def _apply_smoothing(self, hand_id: str, current_gesture: str) -> str:
        """
        Apply temporal smoothing to reduce gesture flickering.
        
        Args:
            hand_id: Unique identifier for the hand
            current_gesture: Current frame's gesture
            
        Returns:
            Smoothed gesture
        """
        if hand_id not in self.gesture_history:
            self.gesture_history[hand_id] = deque(maxlen=self.smoothing_window)
        
        # Add current gesture to history
        self.gesture_history[hand_id].append(current_gesture)
        
        # If we don't have enough history, return current gesture
        if len(self.gesture_history[hand_id]) < 3:
            return current_gesture
        
        # Find most common gesture in recent history
        gesture_counts = {}
        for gesture in self.gesture_history[hand_id]:
            gesture_counts[gesture] = gesture_counts.get(gesture, 0) + 1
        
        # Return most frequent gesture
        most_common = max(gesture_counts.items(), key=lambda x: x[1])
        return most_common[0]
    
    def _create_gesture_result(self, gesture_name: str, confidence: float) -> Dict[str, Any]:
        """
        Create a standardized gesture result dictionary.
        
        Args:
            gesture_name: Name of the recognized gesture
            confidence: Confidence score (0.0 to 1.0)
            
        Returns:
            Gesture result dictionary
        """
        return {
            'gesture': gesture_name,
            'name': self.gesture_names.get(gesture_name, 'Unknown'),
            'emoji': self.gesture_emojis.get(gesture_name, '❓'),
            'confidence': confidence
        }
    
    def clear_history(self, hand_id: str = None):
        """
        Clear gesture history for smoothing.
        
        Args:
            hand_id: Specific hand ID to clear, or None to clear all
        """
        if hand_id:
            if hand_id in self.gesture_history:
                del self.gesture_history[hand_id]
        else:
            self.gesture_history.clear()
