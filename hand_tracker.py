"""
Hand Tracking Module

This module provides multi-hand tracking and gesture smoothing functionality
to ensure stable gesture recognition across frames.
"""

import numpy as np
from typing import List, Dict, Tuple, Any, Optional
from collections import deque
import math


class HandTracker:
    """
    A class for tracking multiple hands across frames and providing smooth gesture recognition.
    
    Features:
    - Multi-hand tracking with unique IDs
    - Gesture smoothing to prevent flickering
    - Hand association across frames
    - Tracking confidence management
    """
    
    def __init__(self, max_hands: int = 2, smoothing_window: int = 5, 
                 distance_threshold: float = 100.0, max_missing_frames: int = 10):
        """
        Initialize the HandTracker.
        
        Args:
            max_hands: Maximum number of hands to track
            smoothing_window: Number of frames for gesture smoothing
            distance_threshold: Maximum distance for hand association
            max_missing_frames: Maximum frames a hand can be missing before removal
        """
        self.max_hands = max_hands
        self.smoothing_window = smoothing_window
        self.distance_threshold = distance_threshold
        self.max_missing_frames = max_missing_frames
        
        # Tracking data
        self.tracked_hands = {}  # hand_id -> hand_info
        self.next_hand_id = 0
        self.frame_count = 0
        
        # Gesture history for smoothing
        self.gesture_history = {}  # hand_id -> deque of gestures
    
    def update_hands(self, hands_data: List[Dict[str, Any]], 
                    gesture_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Update hand tracking with new detection data.
        
        Args:
            hands_data: List of detected hand data
            gesture_results: List of gesture recognition results
            
        Returns:
            List of tracked hand data with stable IDs and smoothed gestures
        """
        self.frame_count += 1
        current_detections = []
        
        # Process each detected hand
        for hand_data, gesture_result in zip(hands_data, gesture_results):
            landmarks = hand_data['landmarks']
            handedness = hand_data['handedness']
            confidence = hand_data['confidence']
            
            # Calculate hand center for tracking
            hand_center = self._calculate_hand_center(landmarks)
            
            detection = {
                'landmarks': landmarks,
                'handedness': handedness,
                'confidence': confidence,
                'center': hand_center,
                'gesture_result': gesture_result,
                'frame': self.frame_count
            }
            
            current_detections.append(detection)
        
        # Associate detections with existing tracks
        tracked_results = self._associate_detections(current_detections)
        
        # Update missing hand counters and remove old tracks
        self._cleanup_old_tracks()
        
        return tracked_results
    
    def _associate_detections(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Associate current detections with existing hand tracks.
        
        Args:
            detections: List of current hand detections
            
        Returns:
            List of tracked hand results
        """
        tracked_results = []
        used_track_ids = set()
        
        # Try to match each detection with existing tracks
        for detection in detections:
            best_match_id = None
            best_distance = float('inf')
            
            # Find closest existing track
            for track_id, track_info in self.tracked_hands.items():
                if track_id in used_track_ids:
                    continue
                
                # Check handedness consistency
                if track_info['handedness'] != detection['handedness']:
                    continue
                
                # Calculate distance
                distance = self._calculate_distance(
                    detection['center'], 
                    track_info['last_center']
                )
                
                if distance < self.distance_threshold and distance < best_distance:
                    best_distance = distance
                    best_match_id = track_id
            
            # Update existing track or create new one
            if best_match_id is not None:
                hand_id = best_match_id
                used_track_ids.add(hand_id)
                self._update_existing_track(hand_id, detection)
            else:
                hand_id = self._create_new_track(detection)
            
            # Apply gesture smoothing
            smoothed_gesture = self._apply_gesture_smoothing(
                hand_id, 
                detection['gesture_result']
            )
            
            # Create result
            result = {
                'hand_id': hand_id,
                'landmarks': detection['landmarks'],
                'handedness': detection['handedness'],
                'confidence': detection['confidence'],
                'gesture_result': smoothed_gesture,
                'tracking_confidence': self.tracked_hands[hand_id]['tracking_confidence'],
                'frames_tracked': self.tracked_hands[hand_id]['frames_tracked']
            }
            
            tracked_results.append(result)
        
        return tracked_results
    
    def _create_new_track(self, detection: Dict[str, Any]) -> str:
        """
        Create a new hand track.
        
        Args:
            detection: Hand detection data
            
        Returns:
            New hand ID
        """
        hand_id = f"hand_{self.next_hand_id}"
        self.next_hand_id += 1
        
        self.tracked_hands[hand_id] = {
            'handedness': detection['handedness'],
            'last_center': detection['center'],
            'last_seen_frame': self.frame_count,
            'created_frame': self.frame_count,
            'frames_tracked': 1,
            'tracking_confidence': detection['confidence'],
            'missing_frames': 0
        }
        
        # Initialize gesture history
        self.gesture_history[hand_id] = deque(maxlen=self.smoothing_window)
        
        return hand_id
    
    def _update_existing_track(self, hand_id: str, detection: Dict[str, Any]) -> None:
        """
        Update an existing hand track.
        
        Args:
            hand_id: Hand track ID
            detection: New detection data
        """
        track_info = self.tracked_hands[hand_id]
        
        # Update track information
        track_info['last_center'] = detection['center']
        track_info['last_seen_frame'] = self.frame_count
        track_info['frames_tracked'] += 1
        track_info['missing_frames'] = 0
        
        # Update tracking confidence (exponential moving average)
        alpha = 0.3
        track_info['tracking_confidence'] = (
            alpha * detection['confidence'] + 
            (1 - alpha) * track_info['tracking_confidence']
        )
    
    def _apply_gesture_smoothing(self, hand_id: str, 
                               gesture_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply temporal smoothing to gesture recognition.
        
        Args:
            hand_id: Hand track ID
            gesture_result: Current gesture result
            
        Returns:
            Smoothed gesture result
        """
        if hand_id not in self.gesture_history:
            self.gesture_history[hand_id] = deque(maxlen=self.smoothing_window)
        
        # Add current gesture to history
        self.gesture_history[hand_id].append(gesture_result['gesture'])
        
        # If we don't have enough history, return current gesture
        if len(self.gesture_history[hand_id]) < 3:
            return gesture_result
        
        # Count gesture occurrences in recent history
        gesture_counts = {}
        confidence_sum = {}
        
        for i, gesture in enumerate(self.gesture_history[hand_id]):
            if gesture not in gesture_counts:
                gesture_counts[gesture] = 0
                confidence_sum[gesture] = 0.0
            
            # Weight recent gestures more heavily
            weight = (i + 1) / len(self.gesture_history[hand_id])
            gesture_counts[gesture] += weight
            confidence_sum[gesture] += gesture_result['confidence'] * weight
        
        # Find most confident gesture
        best_gesture = max(gesture_counts.items(), key=lambda x: x[1])
        smoothed_gesture = best_gesture[0]
        
        # Calculate average confidence for the smoothed gesture
        avg_confidence = confidence_sum[smoothed_gesture] / gesture_counts[smoothed_gesture]
        
        # Create smoothed result
        smoothed_result = gesture_result.copy()
        if smoothed_gesture != gesture_result['gesture']:
            # Update gesture info if it changed
            smoothed_result = self._create_gesture_result(smoothed_gesture, avg_confidence)
        
        return smoothed_result
    
    def _cleanup_old_tracks(self) -> None:
        """Remove old or lost hand tracks."""
        tracks_to_remove = []
        
        for hand_id, track_info in self.tracked_hands.items():
            frames_since_seen = self.frame_count - track_info['last_seen_frame']
            
            if frames_since_seen > 0:
                track_info['missing_frames'] += 1
            
            # Remove tracks that have been missing too long
            if track_info['missing_frames'] > self.max_missing_frames:
                tracks_to_remove.append(hand_id)
        
        # Remove old tracks
        for hand_id in tracks_to_remove:
            del self.tracked_hands[hand_id]
            if hand_id in self.gesture_history:
                del self.gesture_history[hand_id]
    
    def _calculate_hand_center(self, landmarks: List[List[float]]) -> Tuple[float, float]:
        """
        Calculate the center point of a hand.
        
        Args:
            landmarks: List of hand landmarks
            
        Returns:
            Center point (x, y)
        """
        if not landmarks:
            return (0.0, 0.0)
        
        x_coords = [lm[0] for lm in landmarks]
        y_coords = [lm[1] for lm in landmarks]
        
        center_x = sum(x_coords) / len(x_coords)
        center_y = sum(y_coords) / len(y_coords)
        
        return (center_x, center_y)
    
    def _calculate_distance(self, point1: Tuple[float, float], 
                          point2: Tuple[float, float]) -> float:
        """
        Calculate Euclidean distance between two points.
        
        Args:
            point1: First point (x, y)
            point2: Second point (x, y)
            
        Returns:
            Distance between points
        """
        return math.sqrt((point1[0] - point2[0])**2 + (point1[1] - point2[1])**2)
    
    def get_tracking_stats(self) -> Dict[str, Any]:
        """
        Get current tracking statistics.
        
        Returns:
            Dictionary with tracking stats
        """
        active_tracks = len(self.tracked_hands)
        total_frames_tracked = sum(
            track['frames_tracked'] for track in self.tracked_hands.values()
        )
        
        avg_tracking_confidence = 0.0
        if active_tracks > 0:
            avg_tracking_confidence = sum(
                track['tracking_confidence'] for track in self.tracked_hands.values()
            ) / active_tracks
        
        return {
            'active_tracks': active_tracks,
            'total_frames_tracked': total_frames_tracked,
            'average_tracking_confidence': avg_tracking_confidence,
            'frame_count': self.frame_count
        }
    
    def _create_gesture_result(self, gesture_name: str, confidence: float) -> Dict[str, Any]:
        """
        Create a standardized gesture result dictionary.

        Args:
            gesture_name: Name of the recognized gesture
            confidence: Confidence score (0.0 to 1.0)

        Returns:
            Gesture result dictionary
        """
        # Gesture mappings
        gesture_emojis = {
            'thumbs_up': '👍',
            'victory': '✌️',
            'palm_open': '✋',
            'fist': '✊',
            'unknown': '❓'
        }

        gesture_names = {
            'thumbs_up': 'Thumbs Up',
            'victory': 'Victory',
            'palm_open': 'Palm Open',
            'fist': 'Fist',
            'unknown': 'Unknown'
        }

        return {
            'gesture': gesture_name,
            'name': gesture_names.get(gesture_name, 'Unknown'),
            'emoji': gesture_emojis.get(gesture_name, '❓'),
            'confidence': confidence
        }

    def reset(self) -> None:
        """Reset all tracking data."""
        self.tracked_hands.clear()
        self.gesture_history.clear()
        self.next_hand_id = 0
        self.frame_count = 0
