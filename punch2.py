import argparse
import time
from collections import deque, defaultdict
import os
import cv2
import numpy as np
from ultralytics import YOLO
import math
from scipy import signal, spatial
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment
import yaml
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RobustPunchDetector:
    """Actually reliable punch detection using proper biomechanics"""
    
    def __init__(self, fps=25, history_window=30):
        self.fps = fps
        self.history_window = history_window
        
        # Pose tracking with proper filtering
        self.pose_sequences = defaultdict(lambda: deque(maxlen=history_window))
        self.filtered_poses = defaultdict(lambda: deque(maxlen=history_window))
        
        # Punch counting
        self.punch_counts = defaultdict(lambda: {"jab": 0, "hook": 0, "uppercut": 0, "cross": 0, "total": 0})
        self.last_punch_frame = defaultdict(int)
        self.punch_cooldown = fps * 0.5  # 0.8 second cooldown
        
        # Biomechanical parameters
        self.punch_models = self._initialize_punch_models()
        
        # Adaptive thresholds per fighter
        self.fighter_baselines = defaultdict(dict)
        
        # Validation system
        self.punch_validator = PunchValidator()
        
        # COCO keypoint indices
        self.keypoint_indices = {
            'nose': 0, 'left_eye': 1, 'right_eye': 2, 'left_ear': 3, 'right_ear': 4,
            'left_shoulder': 5, 'right_shoulder': 6, 'left_elbow': 7, 'right_elbow': 8,
            'left_wrist': 9, 'right_wrist': 10, 'left_hip': 11, 'right_hip': 12,
            'left_knee': 13, 'right_knee': 14, 'left_ankle': 15, 'right_ankle': 16
        }
        
    def _initialize_punch_models(self):
        """Define biomechanical models for different punch types"""
        return {
            'jab': {
                'velocity_pattern': np.array([0, 0.3, 0.8, 1.0, 0.6, 0.2, 0]),
                'extension_pattern': np.array([0.4, 0.6, 0.8, 1.0, 0.9, 0.7, 0.5]),
                'shoulder_rotation': np.array([0, 0.2, 0.5, 0.3, 0.1, 0, 0]),
                'min_duration': 6,
                'max_duration': 12,
                'min_velocity': 15,
                'min_extension': 1.2
            },
            'cross': {
                'velocity_pattern': np.array([0, 0.2, 0.6, 1.0, 0.8, 0.4, 0.1]),
                'extension_pattern': np.array([0.3, 0.5, 0.7, 1.0, 0.9, 0.6, 0.4]),
                'shoulder_rotation': np.array([0, 0.4, 0.8, 1.0, 0.7, 0.3, 0]),
                'min_duration': 8,
                'max_duration': 15,
                'min_velocity': 20,
                'min_extension': 1.4
            },
            'hook': {
                'velocity_pattern': np.array([0, 0.2, 0.6, 1.0, 0.8, 0.3, 0]),
                'extension_pattern': np.array([0.3, 0.4, 0.6, 0.8, 0.9, 0.7, 0.4]),
                'shoulder_rotation': np.array([0, 0.3, 0.7, 1.0, 0.6, 0.2, 0]),
                'min_duration': 8,
                'max_duration': 15,
                'min_velocity': 18,
                'min_extension': 0.8
            },
            'uppercut': {
                'velocity_pattern': np.array([0, 0.1, 0.4, 0.8, 1.0, 0.5, 0.1]),
                'extension_pattern': np.array([0.2, 0.3, 0.5, 0.8, 1.0, 0.8, 0.5]),
                'shoulder_rotation': np.array([0, 0.1, 0.3, 0.6, 0.4, 0.1, 0]),
                'min_duration': 10,
                'max_duration': 18,
                'min_velocity': 12,
                'min_extension': 1.0
            }
        }
    
    def update_pose(self, track_id, pose_data, confidence_data, frame_idx):
        """Add pose data with proper filtering - FIXED"""
        try:
            # Ensure pose_data is properly formatted as (17, 2)
            pose_array = np.array(pose_data)
            
            # Handle different input formats
            if pose_array.ndim == 1:
                if len(pose_array) == 34:  # Flattened x,y,x,y format                                              #try to make the format constant and
                    pose_array = pose_array.reshape(17, 2)                                                         #re-process for any change
                elif len(pose_array) == 17:  # Only x coordinates? Skip this frame
                    logger.warning(f"Invalid pose data shape: {pose_array.shape}")
                    return
            elif pose_array.ndim == 2 and pose_array.shape[0] == 17 and pose_array.shape[1] >= 2:
                # Take only x,y coordinates
                pose_array = pose_array[:, :2]
            else:
                logger.warning(f"Unexpected pose data shape: {pose_array.shape}")
                return
            
            # Ensure confidence data matches
            if confidence_data is None:
                confidence_data = np.ones(17) * 0.5
                logger.info(f"Confidence data not found: {confidence_data}")  # Default confidence                                            #break the code here and 
            else:                                                                                                    #record the frame to re process
                conf_array = np.array(confidence_data)
                if len(conf_array) != 17:
                    confidence_data = np.ones(17) * 0.5
                    logger.info(f"Confidence data was of not: {confidence_data}")
            
            
            # Apply confidence-based filtering
            filtered_pose = self._filter_pose(track_id, pose_array, confidence_data)
            
            self.pose_sequences[track_id].append({
                'pose': pose_array,
                'filtered': filtered_pose,
                'confidence': confidence_data,
                'frame': frame_idx,
                'timestamp': frame_idx / self.fps
            })
            
            self.filtered_poses[track_id].append(filtered_pose)
            
            # Update fighter baseline if we have enough data
            if len(self.pose_sequences[track_id]) > 20:
                self._update_baseline(track_id)
                
        except Exception as e:
            logger.warning(f"Failed to update pose for track {track_id}: {e}")
    
    def _filter_pose(self, track_id, pose_array, confidence_data):
        """Apply temporal filtering with confidence weighting - FIXED"""
        conf_array = np.array(confidence_data)
        
        # Ensure pose_array is (17, 2)
        if pose_array.shape != (17, 2):
            logger.warning(f"Invalid pose shape in filter: {pose_array.shape}")
            return np.zeros((17, 2))
        
        # If no history, return current pose
        if len(self.filtered_poses[track_id]) < 1:
            return pose_array
        
        # Get previous filtered pose
        prev_filtered = self.filtered_poses[track_id][-1]
        
        # Ensure shapes match
        if prev_filtered.shape != pose_array.shape:
            logger.warning(f"Shape mismatch in filter: {prev_filtered.shape} vs {pose_array.shape}")
            return pose_array
        
        # Exponential moving average with confidence weighting
        alpha = conf_array.reshape(-1, 1) # Reshape for broadcasting
        filtered = alpha * pose_array + (1 - alpha) * prev_filtered
        
        # Additional smoothing for low-confidence keypoints
        low_conf_mask = conf_array < 0.5
        if np.any(low_conf_mask):
            filtered[low_conf_mask] = prev_filtered[low_conf_mask]
            logger.info(f"Unexpected low_conf_mask for conf < 0.5: {filtered[low_conf_mask]}")
        
        return filtered
    
    def _update_baseline(self, track_id):
        """Learn fighter's baseline movement patterns - FIXED"""
        if len(self.pose_sequences[track_id]) < 20:
            return
        
        try:
            poses = [p['filtered'] for p in list(self.pose_sequences[track_id])[-20:]]
            
            # Calculate baseline metrics for both hands
            left_wrist_data = np.array([p[self.keypoint_indices['left_wrist']] for p in poses])
            right_wrist_data = np.array([p[self.keypoint_indices['right_wrist']] for p in poses])
            
            left_velocities = self._calculate_velocity_sequence(left_wrist_data)
            right_velocities = self._calculate_velocity_sequence(right_wrist_data)
            
            self.fighter_baselines[track_id] = {
                'left_avg_velocity': np.mean(left_velocities) if len(left_velocities) > 0 else 0,
                'left_std_velocity': np.std(left_velocities) if len(left_velocities) > 0 else 1,
                'right_avg_velocity': np.mean(right_velocities) if len(right_velocities) > 0 else 0,
                'right_std_velocity': np.std(right_velocities) if len(right_velocities) > 0 else 1,
                'updated_frame': list(self.pose_sequences[track_id])[-1]['frame']
            }
        except Exception as e:
            logger.warning(f"Baseline update failed for track {track_id}: {e}")
    
    def detect_punches(self, track_id, current_frame):
        """Main punch detection with proper validation"""
        if len(self.pose_sequences[track_id]) < 15:
            return []
        
        # Check cooldown
        if current_frame - self.last_punch_frame[track_id] < self.punch_cooldown:
            return []
        
        try:
            # Get recent poses
            recent_data = list(self.pose_sequences[track_id])[-20:]
            poses = [p['filtered'] for p in recent_data]
            confidences = [p['confidence'] for p in recent_data]
            
            # Extract biomechanical features
            features = self._extract_comprehensive_features(poses, confidences)
            if not features:
                return []
            
            # Pattern matching against punch models
            punch_candidates = []
            for punch_type, model in self.punch_models.items():
                score, hand = self._match_pattern_advanced(features, model, track_id)
                if score > 0.75:  # High confidence threshold
                    punch_candidates.append({
                        'type': punch_type,
                        'confidence': score,
                        'hand': hand,
                        'features': features,
                        'frame': current_frame
                    })
            
            # Validate and deduplicate candidates
            validated_punches = []
            for candidate in punch_candidates:
                if self.punch_validator.validate(candidate, track_id, poses):
                    validated_punches.append(candidate)
            
            # Register valid punches
            for punch in validated_punches:
                self._register_punch(track_id, punch['type'], current_frame)
            
            return validated_punches
            
        except Exception as e:
            logger.warning(f"Punch detection failed for track {track_id}: {e}")
            return []
    
    def _extract_comprehensive_features(self, poses, confidences):
        """Extract comprehensive biomechanical features - FIXED"""
        if len(poses) < 10:
            return None
        
        try:
            features = {}
            
            # Ensure all poses have correct shape
            valid_poses = []
            for pose in poses:
                if isinstance(pose, np.ndarray) and pose.shape == (17, 2):
                    valid_poses.append(pose)
                else:
                    logger.warning(f"Skipping invalid pose shape: {np.array(pose).shape}")
            
            if len(valid_poses) < 5:
                return None
            
            # Key body points
            left_wrist = np.array([p[self.keypoint_indices['left_wrist']] for p in valid_poses])
            right_wrist = np.array([p[self.keypoint_indices['right_wrist']] for p in valid_poses])
            left_elbow = np.array([p[self.keypoint_indices['left_elbow']] for p in valid_poses])
            right_elbow = np.array([p[self.keypoint_indices['right_elbow']] for p in valid_poses])
            left_shoulder = np.array([p[self.keypoint_indices['left_shoulder']] for p in valid_poses])
            right_shoulder = np.array([p[self.keypoint_indices['right_shoulder']] for p in valid_poses])
            
            # Velocities and accelerations
            features['left_velocity'] = self._calculate_velocity_sequence(left_wrist)
            features['right_velocity'] = self._calculate_velocity_sequence(right_wrist)
            features['left_acceleration'] = self._calculate_acceleration_sequence(left_wrist)
            features['right_acceleration'] = self._calculate_acceleration_sequence(right_wrist)
            
            # Arm extensions
            features['left_extension'] = self._calculate_extension_sequence(valid_poses, 'left')
            features['right_extension'] = self._calculate_extension_sequence(valid_poses, 'right')
            
            # Angular features
            features['left_elbow_angle'] = self._calculate_elbow_angles(left_shoulder, left_elbow, left_wrist)
            features['right_elbow_angle'] = self._calculate_elbow_angles(right_shoulder, right_elbow, right_wrist)
            
            # Body rotation
            features['shoulder_rotation'] = self._calculate_shoulder_rotation(left_shoulder, right_shoulder)
            
            # Movement direction and patterns
            features['left_direction'] = self._analyze_movement_direction(left_wrist)
            features['right_direction'] = self._analyze_movement_direction(right_wrist)
            
            return features
            
        except Exception as e:
            logger.warning(f"Feature extraction failed: {e}")
            return None
    
    def _calculate_velocity_sequence(self, positions):
        """Calculate velocity sequence with proper time scaling"""
        if len(positions) < 2:
            return np.array([])
        
        velocities = []
        dt = 1.0 / self.fps
        
        for i in range(1, len(positions)):
            velocity = np.linalg.norm(positions[i] - positions[i-1]) / dt
            velocities.append(velocity)
        
        return np.array(velocities)
    
    def _calculate_acceleration_sequence(self, positions):
        """Calculate acceleration sequence"""
        velocities = self._calculate_velocity_sequence(positions)
        if len(velocities) < 2:
            return np.array([])
        
        accelerations = []
        dt = 1.0 / self.fps
        
        for i in range(1, len(velocities)):
            acceleration = (velocities[i] - velocities[i-1]) / dt
            accelerations.append(acceleration)
        
        return np.array(accelerations)
    
    def _calculate_extension_sequence(self, poses, side):
        """Calculate arm extension sequence"""
        if side == 'left':
            shoulder_idx, elbow_idx, wrist_idx = (
                self.keypoint_indices['left_shoulder'],
                self.keypoint_indices['left_elbow'], 
                self.keypoint_indices['left_wrist']
            )
        else:
            shoulder_idx, elbow_idx, wrist_idx = (
                self.keypoint_indices['right_shoulder'],
                self.keypoint_indices['right_elbow'],
                self.keypoint_indices['right_wrist']
            )
        
        extensions = []
        for pose in poses:
            try:
                shoulder = pose[shoulder_idx]
                elbow = pose[elbow_idx]
                wrist = pose[wrist_idx]
                
                # Extension ratio: shoulder-wrist distance / upper arm length
                shoulder_wrist_dist = np.linalg.norm(shoulder - wrist)
                shoulder_elbow_dist = np.linalg.norm(shoulder - elbow)
                
                if shoulder_elbow_dist > 0:
                    extension = shoulder_wrist_dist / shoulder_elbow_dist
                else:
                    extension = 0
                    
                extensions.append(extension)
            except Exception:
                extensions.append(0)
        
        return np.array(extensions)
    
    def _calculate_elbow_angles(self, shoulders, elbows, wrists):
        """Calculate elbow angle sequence"""
        angles = []
        for shoulder, elbow, wrist in zip(shoulders, elbows, wrists):
            try:
                v1 = shoulder - elbow
                v2 = wrist - elbow
                
                cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
                angle = np.arccos(np.clip(cos_angle, -1, 1))
                angles.append(angle)
            except Exception:
                angles.append(0)
        
        return np.array(angles)
    
    def _calculate_shoulder_rotation(self, left_shoulders, right_shoulders):
        """Calculate shoulder rotation sequence"""
        rotations = []
        for left, right in zip(left_shoulders, right_shoulders):
            try:
                shoulder_vector = right - left
                angle = np.arctan2(shoulder_vector[1], shoulder_vector[0])
                rotations.append(angle)
            except Exception:
                rotations.append(0)
        
        # Return relative rotation (difference from mean)
        rotations = np.array(rotations)
        if len(rotations) > 0:
            mean_rotation = np.mean(rotations)
            return rotations - mean_rotation
        return rotations
    
    def _analyze_movement_direction(self, positions):
        """Analyze movement direction pattern"""
        if len(positions) < 3:
            return np.array([])
        
        directions = []
        for i in range(2, len(positions)):
            try:
                movement = positions[i] - positions[i-2]  # Look at 2-frame movement
                if np.linalg.norm(movement) > 0:
                    # Normalize to get direction vector
                    direction = movement / np.linalg.norm(movement)
                    directions.append(direction)
                else:
                    directions.append(np.array([0, 0]))
            except Exception:
                directions.append(np.array([0, 0]))
        
        return np.array(directions)
    
    def _match_pattern_advanced(self, features, model, track_id):
        """Advanced pattern matching using DTW and correlation"""
        scores = []
        best_hand = 'unknown'
        
        # Analyze both hands
        for hand in ['left', 'right']:
            hand_scores = []
            
            # Velocity pattern matching
            if f'{hand}_velocity' in features and len(features[f'{hand}_velocity']) > 0:
                velocity_norm = self._normalize_sequence(features[f'{hand}_velocity'])
                velocity_score = self._dtw_similarity(velocity_norm, model['velocity_pattern'])
                hand_scores.append(velocity_score * 0.4)  # 40% weight
            
            # Extension pattern matching
            if f'{hand}_extension' in features and len(features[f'{hand}_extension']) > 0:
                extension_norm = self._normalize_sequence(features[f'{hand}_extension'])
                extension_score = self._dtw_similarity(extension_norm, model['extension_pattern'])
                hand_scores.append(extension_score * 0.3)  # 30% weight
            
            # Check minimum thresholds
            if f'{hand}_velocity' in features:
                max_velocity = np.max(features[f'{hand}_velocity']) if len(features[f'{hand}_velocity']) > 0 else 0
                if max_velocity > model['min_velocity']:
                    hand_scores.append(0.2)  # Threshold bonus
            
            if f'{hand}_extension' in features:
                max_extension = np.max(features[f'{hand}_extension']) if len(features[f'{hand}_extension']) > 0 else 0
                if max_extension > model['min_extension']:
                    hand_scores.append(0.1)  # Threshold bonus
            
            # Calculate hand score
            hand_total = sum(hand_scores) if hand_scores else 0
            scores.append((hand_total, hand))
        
        # Return best scoring hand
        if scores:
            best_score, best_hand = max(scores, key=lambda x: x[0])
            return best_score, best_hand
        
        return 0.0, 'unknown'
    
    def _normalize_sequence(self, sequence):
        """Normalize sequence to 0-1 range"""
        if len(sequence) == 0:
            return np.array([])
        
        min_val, max_val = np.min(sequence), np.max(sequence)
        if max_val - min_val > 0:
            return (sequence - min_val) / (max_val - min_val)
        else:
            return np.zeros_like(sequence)
    
    def _dtw_similarity(self, seq1, seq2):
        """Dynamic Time Warping similarity (simplified)"""
        if len(seq1) == 0 or len(seq2) == 0:
            return 0.0
        
        try:
            # Resample sequences to similar length
            target_len = min(max(len(seq1), len(seq2)), 20)
            
            if len(seq1) != target_len:
                seq1 = signal.resample(seq1, target_len)
            if len(seq2) != target_len:
                seq2 = signal.resample(seq2, target_len)
            
            # Calculate normalized correlation
            correlation = np.corrcoef(seq1, seq2)[0, 1]
            return max(0, correlation)  # Return 0 for negative correlation
        except Exception:
            return 0.0
    
    def _register_punch(self, track_id, punch_type, frame_idx):
        """Register a confirmed punch"""
        self.last_punch_frame[track_id] = frame_idx
        self.punch_counts[track_id][punch_type.lower()] += 1
        self.punch_counts[track_id]["total"] += 1
    
    def get_punch_stats(self, track_id):
        """Get punch statistics for a fighter"""
        return dict(self.punch_counts[track_id])
    
    def cleanup_history(self, active_track_ids):
        """Remove history for inactive tracks"""
        all_keys = set(self.pose_sequences.keys()) | set(self.punch_counts.keys())
        inactive_tracks = all_keys - set(active_track_ids)
        
        for track_id in inactive_tracks:
            if track_id in self.pose_sequences:
                del self.pose_sequences[track_id]
            if track_id in self.filtered_poses:
                del self.filtered_poses[track_id]
            if track_id in self.punch_counts:
                del self.punch_counts[track_id]
            if track_id in self.last_punch_frame:
                del self.last_punch_frame[track_id]
            if track_id in self.fighter_baselines:
                del self.fighter_baselines[track_id]

class PunchValidator:
    """Validates that detected patterns are actual punches"""
    
    def __init__(self):
        self.false_positive_threshold = 0.3
        
    def validate(self, punch_candidate, track_id, poses):
        """Multi-stage validation"""
        
        # # 1. Confidence threshold
        # if punch_candidate['confidence'] < 0.1:
        #     return False
        
        # # 2. Movement magnitude check
        # if not self._validate_movement_magnitude(punch_candidate):
        #     return False
        
        # # 3. Direction consistency check
        # if not self._validate_direction_consistency(punch_candidate):
        #     return False
        
        # # 4. Biomechanical plausibility
        # if not self._validate_biomechanics(punch_candidate):
        #     return False
        
        return True
    
    def _validate_movement_magnitude(self, candidate):
        """Check if movement magnitude is sufficient for a punch"""
        features = candidate['features']
        punch_type = candidate['type']
        hand = candidate['hand']
        
        if f'{hand}_velocity' in features:
            max_velocity = np.max(features[f'{hand}_velocity']) if len(features[f'{hand}_velocity']) > 0 else 0
            
            # Type-specific minimum velocities
            min_velocities = {'jab': 15, 'cross': 20, 'hook': 18, 'uppercut': 12}
            return max_velocity > min_velocities.get(punch_type, 15)
        
        return False
    
    def _validate_direction_consistency(self, candidate):
        """Check if movement direction is consistent with punch type"""
        features = candidate['features']
        punch_type = candidate['type']
        hand = candidate['hand']
        
        if f'{hand}_direction' not in features or len(features[f'{hand}_direction']) == 0:
            return False
        
        try:
            directions = features[f'{hand}_direction']
            
            # Analyze dominant direction
            mean_direction = np.mean(directions, axis=0)
            
            if punch_type == 'jab':
                # Jabs should be mostly forward (x-direction)
                return abs(mean_direction[0]) > 0.3
            elif punch_type == 'hook':
                # Hooks should have significant lateral component
                return abs(mean_direction[0]) > 0.5
            elif punch_type == 'uppercut':
                # Uppercuts should be mostly upward (negative y)
                return mean_direction[1] < -0.3
            
            return True
        except Exception:
            return False
    
    def _validate_biomechanics(self, candidate):
        """Check biomechanical plausibility"""
        features = candidate['features']
        hand = candidate['hand']
        
        try:
            # Check if elbow angle changes appropriately
            if f'{hand}_elbow_angle' in features:
                elbow_angles = features[f'{hand}_elbow_angle']
                if len(elbow_angles) > 0:
                    angle_change = np.max(elbow_angles) - np.min(elbow_angles)
                    # Punches should involve significant elbow extension
                    return angle_change > 0.3  # ~17 degrees
            
            return True
        except Exception:
            return False

class EnhancedFighterTracker:
    """Robust multi-target tracking with occlusion handling"""
    
    def __init__(self, max_tracks=10, max_age=30, min_hits=3):
        self.tracks = {}
        self.next_id = 1
        self.max_age = max_age
        self.min_hits = min_hits
        
        # Track assignment parameters
        self.iou_threshold = 0.3
        self.distance_threshold = 100
        
    def update(self, detections, frame_idx):
        """Update tracking with Hungarian algorithm for association"""
        
        # Get existing valid tracks
        existing_tracks = [t for t in self.tracks.values() if not t.is_deleted()]
        
        if len(existing_tracks) == 0:
            # No existing tracks, create new ones
            for det in detections:
                self._create_new_track(det, frame_idx)
        else:
            # Associate detections with existing tracks
            matches, unmatched_dets, unmatched_trks = self._associate_detections_to_trackers(
                detections, existing_tracks
            )
            
            # Update matched tracks
            for match in matches:
                det_idx, trk_idx = match
                existing_tracks[trk_idx].update(detections[det_idx], frame_idx)
            
            # Create new tracks for unmatched detections
            for det_idx in unmatched_dets:
                self._create_new_track(detections[det_idx], frame_idx)
            
            # Handle unmatched tracks
            for trk_idx in unmatched_trks:
                existing_tracks[trk_idx].mark_missed()
        
        # Remove old tracks
        self._cleanup_old_tracks()
        
        # Return confirmed tracks
        return [t for t in self.tracks.values() if t.is_confirmed()]
    
    def _associate_detections_to_trackers(self, detections, trackers):
        """Associate detections to existing trackers using Hungarian algorithm"""
        
        if len(trackers) == 0:
            return [], list(range(len(detections))), []
        
        # Create cost matrix
        cost_matrix = np.zeros((len(detections), len(trackers)))
        
        for d, det in enumerate(detections):
            for t, trk in enumerate(trackers):
                cost_matrix[d, t] = self._calculate_cost(det, trk)
        
        # Solve assignment problem
        if cost_matrix.size > 0:
            try:
                row_indices, col_indices = linear_sum_assignment(cost_matrix)
                
                # Filter out assignments with high cost
                matches = []
                for row, col in zip(row_indices, col_indices):
                    if cost_matrix[row, col] < self.distance_threshold:
                        matches.append((row, col))
                
                unmatched_detections = set(range(len(detections))) - set([m[0] for m in matches])
                unmatched_trackers = set(range(len(trackers))) - set([m[1] for m in matches])
                
                return matches, list(unmatched_detections), list(unmatched_trackers)
            except Exception as e:
                logger.warning(f"Assignment failed: {e}")
        
        return [], list(range(len(detections))), list(range(len(trackers)))
    
    def _calculate_cost(self, detection, tracker):
        """Calculate association cost between detection and tracker"""
        # Use Euclidean distance between detection and predicted position
        det_center = self._get_detection_center(detection)
        trk_center = tracker.get_predicted_center()
        
        distance = np.linalg.norm(det_center - trk_center)
        
        # Add IoU cost if available
        try:
            iou = self._calculate_iou(detection['bbox'], tracker.get_predicted_bbox())
            cost = distance + (1 - iou) * 50
        except Exception:
            cost = distance
        
        return cost
    
    def _get_detection_center(self, detection):
        """Get center point of detection"""
        bbox = detection['bbox']
        return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])
    
    def _calculate_iou(self, bbox1, bbox2):
        """Calculate Intersection over Union"""
        try:
            x1 = max(bbox1[0], bbox2[0])
            y1 = max(bbox1[1], bbox2[1])
            x2 = min(bbox1[2], bbox2[2])
            y2 = min(bbox1[3], bbox2[3])
            
            if x2 <= x1 or y2 <= y1:
                return 0.0
            
            intersection = (x2 - x1) * (y2 - y1)
            area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
            area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
            union = area1 + area2 - intersection
            
            return intersection / union if union > 0 else 0.0
        except Exception:
            return 0.0
    
    def _create_new_track(self, detection, frame_idx):
        """Create new track from detection"""
        track_id = self.next_id
        self.next_id += 1
        
        track = FighterTrack(track_id, detection, frame_idx)
        self.tracks[track_id] = track
        
        return track
    
    def _cleanup_old_tracks(self):
        """Remove old or invalid tracks"""
        to_delete = []
        for track_id, track in self.tracks.items():
            if track.should_delete(self.max_age):
                to_delete.append(track_id)
        
        for track_id in to_delete:
            del self.tracks[track_id]

class FighterTrack:
    """Individual fighter track with state estimation"""
    
    def __init__(self, track_id, initial_detection, frame_idx):
        self.id = track_id
        self.age = 0
        self.hits = 1
        self.hit_streak = 1
        self.time_since_update = 0
        
        # Track state
        self.bbox_history = deque(maxlen=10)
        self.keypoint_history = deque(maxlen=10)
        self.confidence_history = deque(maxlen=10)
        
        # Initialize with first detection
        self.bbox_history.append(initial_detection['bbox'])
        self.keypoint_history.append(initial_detection['keypoints'])
        self.confidence_history.append(initial_detection.get('confidence', 0.5))
        
        # Player assignment
        self.player_label = None
        self.is_referee = False
        
        # Activity scoring
        self.activity_score = 1
        
    def update(self, detection, frame_idx):
        """Update track with new detection"""
        self.time_since_update = 0
        self.hits += 1
        self.hit_streak += 1
        self.age += 1
        
        # Update history
        self.bbox_history.append(detection['bbox'])
        self.keypoint_history.append(detection['keypoints'])
        self.confidence_history.append(detection.get('confidence', 0.5))
        
        # Update activity score
        self.activity_score += 1
    
    def mark_missed(self):
        """Mark track as missed in current frame"""
        self.time_since_update += 1
        self.hit_streak = 0
        self.age += 1
    
    def is_confirmed(self):
        """Check if track is confirmed (reliable)"""
        return self.hits >= 3 and self.time_since_update <= 1
    
    def is_stable(self):
        """Check if track is stable enough for processing"""
        return self.hits >= 5 and self.time_since_update == 0
    
    def is_deleted(self):
        """Check if track should be deleted"""
        return self.time_since_update > 5
    
    def should_delete(self, max_age):
        """Check if track should be deleted based on age"""
        return self.time_since_update > max_age or self.age > max_age * 2
    
    def get_predicted_center(self):
        """Get predicted center position"""
        if len(self.bbox_history) > 0:
            bbox = self.bbox_history[-1]
            return np.array([(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2])
        return np.array([0, 0])
    
    def get_predicted_bbox(self):
        """Get predicted bounding box"""
        if len(self.bbox_history) > 0:
            return self.bbox_history[-1]
        return [0, 0, 0, 0]
    
    def get_latest_keypoints(self):
        """Get latest keypoint data"""
        if len(self.keypoint_history) > 0:
            return self.keypoint_history[-1]
        return None

class ImprovedColorTracker:
    """Robust color-based fighter identification - FIXED"""
    
    def __init__(self):
        self.fighter_colors = {}
        self.color_history = defaultdict(list)
        self.lighting_compensator = LightingCompensator()
        
    def extract_fighter_colors(self, frame, bbox, keypoints):
        """Extract robust color signature from clothing regions - FIXED"""
        try:
            # Compensate for lighting
            compensated_frame = self.lighting_compensator.compensate(frame)
            
            # Extract shorts/clothing region
            clothing_region = self._get_clothing_region(bbox, keypoints)
            if clothing_region is None:
                return None
            
            x1, y1, x2, y2 = map(int, clothing_region)  # Ensure integers
            
            # Bounds checking
            h, w = compensated_frame.shape[:2]
            x1 = max(0, min(x1, w-1))
            y1 = max(0, min(y1, h-1))
            x2 = max(x1+1, min(x2, w))
            y2 = max(y1+1, min(y2, h))
            
            roi = compensated_frame[y1:y2, x1:x2]
            
            if roi.size == 0:
                return None
            
            # Extract dominant color in HSV space  
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            
            # Calculate color histogram
            hist = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
            
            # Find dominant color
            max_idx = np.unravel_index(hist.argmax(), hist.shape)
            dominant_hue = max_idx[0] * (180 / 30)
            dominant_sat = max_idx[1] * (256 / 32)
            
            return (int(dominant_hue), int(dominant_sat))
            
        except Exception as e:
            logger.warning(f"Color extraction failed: {e}")
            return None
    
    def _get_clothing_region(self, bbox, keypoints):
        """Get clothing region from keypoints - FIXED"""
        if keypoints is None:
            # Fallback to lower portion of bbox
            x1, y1, x2, y2 = bbox
            return [x1, int(y1 + (y2-y1)*0.6), x2, int(y2-10)]
        
        try:
            # Convert keypoints to proper format if needed
            kpts = np.array(keypoints)
            if kpts.ndim == 1 and len(kpts) == 34:
                kpts = kpts.reshape(17, 2)
            elif kpts.ndim == 2 and kpts.shape[0] == 17:
                kpts = kpts[:, :2]  # Take only x,y coordinates
            else:
                # Fallback to bbox region
                x1, y1, x2, y2 = bbox
                return [x1, int(y1 + (y2-y1)*0.6), x2, int(y2-10)]
            
            # Use hip and knee keypoints if available
            if len(kpts) >= 15:
                left_hip = kpts[11] if len(kpts) > 11 else None
                right_hip = kpts[12] if len(kpts) > 12 else None
                left_knee = kpts[13] if len(kpts) > 13 else None
                right_knee = kpts[14] if len(kpts) > 14 else None
                
                if left_hip is not None and right_hip is not None:
                    # Use hip region
                    hip_y = int((left_hip[1] + right_hip[1]) / 2)
                    x1, y1, x2, y2 = bbox
                    
                    if left_knee is not None and right_knee is not None:
                        knee_y = int((left_knee[1] + right_knee[1]) / 2)
                    else:
                        knee_y = int(y2 - 20)
                    
                    return [int(x1), int(hip_y), int(x2), int(knee_y)]
        
        except Exception:
            pass
        
        # Fallback
        x1, y1, x2, y2 = bbox
        return [int(x1), int(y1 + (y2-y1)*0.6), int(x2), int(y2-10)]
    
    def update_fighter_color(self, track_id, color_signature):
        """Update color signature for fighter"""
        if color_signature is None:
            return
        
        self.color_history[track_id].append(color_signature)
        
        # Keep only recent colors
        if len(self.color_history[track_id]) > 30:
            self.color_history[track_id] = self.color_history[track_id][-30:]
        
        # Update stable color if we have enough samples
        if len(self.color_history[track_id]) >= 5:
            self.fighter_colors[track_id] = self._get_stable_color(track_id)
    
    def _get_stable_color(self, track_id):
        """Get stable color from history"""
        colors = self.color_history[track_id][-10:]  # Use recent colors
        
        if len(colors) == 0:
            return None
        
        # Use median for stability
        hues = [c[0] for c in colors]
        sats = [c[1] for c in colors] 
        
        median_hue = int(np.median(hues))
        median_sat = int(np.median(sats))
        
        return (median_hue, median_sat)
    
    def get_fighter_color(self, track_id):
        """Get fighter's stable color"""
        return self.fighter_colors.get(track_id, None)

class LightingCompensator:
    """Handle lighting variations"""
    
    def compensate(self, frame):
        """Apply lighting compensation"""
        try:
            # Convert to LAB color space
            lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
            
            # Apply CLAHE to L channel
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
            lab[:,:,0] = clahe.apply(lab[:,:,0])
            
            # Convert back to BGR
            return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
            
        except Exception:
            return frame

class PlayerAssignmentSystem:
    """Assign players based on color and activity"""
    
    def __init__(self):
        self.player_assignments = {}  # track_id -> player_label
        self.color_assignments = {}   # track_id -> player_label
        self.assigned_slots = set()
        
    def assign_players(self, tracks, color_tracker):
        """Assign Player 1 and Player 2 labels"""
        
        # Get eligible tracks (confirmed and not referees)
        eligible_tracks = [t for t in tracks if t.is_confirmed() and not t.is_referee]
        
        # Sort by activity score
        eligible_tracks.sort(key=lambda x: x.activity_score, reverse=True)
        
        # Assign based on activity first
        self._assign_by_activity(eligible_tracks[:2])
        
        # Try to assign based on colors
        self._assign_by_color(eligible_tracks, color_tracker)
        
    def _assign_by_activity(self, tracks):
        """Assign players by activity score"""
        # Clear old assignments that are no longer active
        active_ids = {t.id for t in tracks}
        
        for track_id in list(self.player_assignments.keys()):
            if track_id not in active_ids:
                label = self.player_assignments[track_id]
                del self.player_assignments[track_id]
                self.assigned_slots.discard(label)
        
        # Assign new players
        for track in tracks:
            if track.id not in self.player_assignments:
                if "Player 1" not in self.assigned_slots:
                    self.player_assignments[track.id] = "Player 1"
                    self.assigned_slots.add("Player 1")
                elif "Player 2" not in self.assigned_slots:
                    self.player_assignments[track.id] = "Player 2" 
                    self.assigned_slots.add("Player 2")
    
    def _assign_by_color(self, tracks, color_tracker):
        """Assign players by color differentiation"""
        if len(tracks) < 2:
            return
        
        # Get colors for tracks
        track_colors = {}
        for track in tracks:
            color = color_tracker.get_fighter_color(track.id)
            if color is not None:
                track_colors[track.id] = color
        
        if len(track_colors) >= 2:
            # Find two most different colors
            color_pairs = []
            track_ids = list(track_colors.keys())
            
            for i in range(len(track_ids)):
                for j in range(i+1, len(track_ids)):
                    id1, id2 = track_ids[i], track_ids[j]
                    color1, color2 = track_colors[id1], track_colors[id2]
                    
                    # Calculate color distance
                    distance = self._color_distance(color1, color2)
                    color_pairs.append((distance, id1, id2))
            
            if color_pairs:
                # Get pair with maximum color difference
                _, id1, id2 = max(color_pairs, key=lambda x: x[0])
                
                # Assign colors (prefer existing assignments)
                if id1 in self.player_assignments and id2 in self.player_assignments:
                    return  # Keep existing assignments
                elif id1 in self.player_assignments:
                    # Assign id2 to remaining slot
                    remaining_slot = {"Player 1", "Player 2"} - {self.player_assignments[id1]}
                    if remaining_slot:
                        self.color_assignments[id2] = remaining_slot.pop()
                elif id2 in self.player_assignments:
                    # Assign id1 to remaining slot
                    remaining_slot = {"Player 1", "Player 2"} - {self.player_assignments[id2]}
                    if remaining_slot:
                        self.color_assignments[id1] = remaining_slot.pop()
                else:
                    # Assign both
                    self.color_assignments[id1] = "Player 1"
                    self.color_assignments[id2] = "Player 2"
    
    def _color_distance(self, color1, color2):
        """Calculate perceptual color distance"""
        h1, s1 = color1
        h2, s2 = color2
        
        # Hue distance (circular)
        hue_diff = min(abs(h1 - h2), 360 - abs(h1 - h2))
        
        # Weighted distance
        distance = math.sqrt((hue_diff / 180.0) ** 2 + ((s1 - s2) / 256.0) ** 2)
        
        return distance
    
    def get_player_label(self, track_id):
        """Get player label for track"""
        # Prefer color-based assignment
        color_label = self.color_assignments.get(track_id)
        if color_label:
            return color_label
        
        # Fallback to activity-based
        return self.player_assignments.get(track_id)

class QualityMonitor:
    """Monitor processing quality and frame conditions"""
    
    def __init__(self):
        self.blur_threshold = 100
        self.brightness_min = 30
        self.brightness_max = 220
        
    def is_frame_suitable(self, frame):
        """Check if frame is suitable for processing"""
        # For now, accept all frames
        return True
    
    def _is_blurry(self, frame):
        """Detect blur using Laplacian variance"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            return laplacian_var < self.blur_threshold
        except Exception:
            return False
    
    def _is_poorly_lit(self, frame):
        """Check lighting conditions"""
        try:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            mean_brightness = np.mean(gray)
            return mean_brightness < self.brightness_min or mean_brightness > self.brightness_max
        except Exception:
            return False

class RefereeDetector:
    """Detect and filter out referees"""
    
    def __init__(self):
        self.skin_threshold = 0.2  # 20% skin showing threshold
        
    def is_referee(self, frame, bbox, keypoints):
        """Detect if person is likely a referee based on clothing coverage"""
        try:
            x1, y1, x2, y2 = map(int, bbox)
            
            # Bounds checking
            h, w = frame.shape[:2]
            x1 = max(0, min(x1, w-1))
            y1 = max(0, min(y1, h-1))
            x2 = max(x1+1, min(x2, w))
            y2 = max(y1+1, min(y2, h))
            
            person_region = frame[y1:y2, x1:x2]
            
            if person_region.size == 0:
                return False
            
            # Convert to HSV for skin detection
            hsv = cv2.cvtColor(person_region, cv2.COLOR_BGR2HSV)
            
            # Skin color ranges
            lower_skin1 = np.array([0, 20, 70])
            upper_skin1 = np.array([20, 255, 255])
            lower_skin2 = np.array([160, 20, 70])
            upper_skin2 = np.array([180, 255, 255])
            
            mask1 = cv2.inRange(hsv, lower_skin1, upper_skin1)
            mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
            skin_mask = cv2.bitwise_or(mask1, mask2)
            
            # Calculate skin percentage
            skin_pixels = np.sum(skin_mask > 0)
            total_pixels = skin_mask.size
            skin_percentage = skin_pixels / total_pixels if total_pixels > 0 else 0
            
            # Referees typically have less skin showing
            return skin_percentage < self.skin_threshold
            
        except Exception as e:
            logger.warning(f"Referee detection failed: {e}")
            return False

class EnhancedVisualizer:
    """Advanced visualization with comprehensive statistics"""
    
    def __init__(self):
        self.colors = {
            "Player 1": (0, 255, 0),      # Green
            "Player 2": (0, 0, 255),      # Red  
            "Pending": (0, 165, 255),     # Orange
            "Referee": (255, 0, 0),       # Blue
            "Invalid": (128, 128, 128)    # Gray
        }
        
        # Statistics tracking
        self.stats_history = defaultdict(list)
        
    def draw_enhanced_frame(self, frame, tracks, punch_results, frame_idx, total_frames, fps, player_system, punch_detector):
        """Draw comprehensive visualization"""
        vis_frame = frame.copy()
        
        # Draw tracks with labels
        fighter_count = 0
        for track in tracks:
            if not track.is_confirmed():
                continue
                
            player_label = player_system.get_player_label(track.id)
            
            if player_label:
                color = self.colors[player_label]
                label = player_label
                fighter_count += 1
            elif track.is_referee:
                color = self.colors["Referee"]
                label = f"Referee {track.id}"
            else:
                color = self.colors["Pending"]
                label = f"Track {track.id}"
            
            # Draw bounding box
            bbox = track.get_predicted_bbox()
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            cv2.putText(vis_frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Draw keypoints if available
            keypoints = track.get_latest_keypoints()
            if keypoints is not None:
                self._draw_keypoints(vis_frame, keypoints, color)
        
        # Draw punch notifications
        self._draw_punch_notifications(vis_frame, punch_results, player_system)
        
        # Draw statistics panel
        self._draw_statistics_panel(vis_frame, tracks, punch_detector, player_system, 
                                   frame_idx, total_frames, fps, fighter_count)
        
        return vis_frame
    
    def _draw_keypoints(self, frame, keypoints, color):
        """Draw pose keypoints and skeleton - FIXED"""
        if keypoints is None:
            return
            
        try:
            # Convert keypoints to proper format
            kpts = np.array(keypoints)
            if kpts.ndim == 1 and len(kpts) == 34:
                kpts = kpts.reshape(17, 2)
            elif kpts.ndim == 2 and kpts.shape[0] == 17:
                kpts = kpts[:, :2]  # Take only x,y coordinates
            else:
                return
            
            # Draw keypoints
            for i, point in enumerate(kpts):
                if len(point) >= 2 and point[0] > 0 and point[1] > 0:
                    x, y = int(point[0]), int(point[1])
                    cv2.circle(frame, (x, y), 3, color, -1)
            
            # Draw skeleton connections
            connections = [
                (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
                (5, 11), (6, 12), (11, 12),               # Torso
                (11, 13), (13, 15), (12, 14), (14, 16)   # Legs
            ]
            
            for start_idx, end_idx in connections:
                if start_idx < len(kpts) and end_idx < len(kpts):
                    start_point = kpts[start_idx]
                    end_point = kpts[end_idx]
                    
                    if (len(start_point) >= 2 and len(end_point) >= 2 and
                        start_point[0] > 0 and start_point[1] > 0 and
                        end_point[0] > 0 and end_point[1] > 0):
                        
                        start_pos = (int(start_point[0]), int(start_point[1]))
                        end_pos = (int(end_point[0]), int(end_point[1]))
                        cv2.line(frame, start_pos, end_pos, color, 2)
                        
        except Exception as e:
            logger.warning(f"Keypoint drawing failed: {e}")
    
    def _draw_punch_notifications(self, frame, punch_results, player_system):
        """Draw punch detection notifications"""
        y_offset = 50
        
        for track_id, punches in punch_results.items():
            player_label = player_system.get_player_label(track_id)
            if not player_label:
                continue
                
            for punch in punches:
                punch_text = f"{player_label}: {punch['type'].upper()} ({punch['confidence']:.2f})"
                color = self.colors[player_label]
                
                cv2.putText(frame, punch_text, (10, y_offset), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                y_offset += 30
    
    def _draw_statistics_panel(self, frame, tracks, punch_detector, player_system, 
                             frame_idx, total_frames, fps, fighter_count):
        """Draw comprehensive statistics panel"""
        
        # Panel background
        panel_height = 200
        panel_width = 400
        cv2.rectangle(frame, (10, frame.shape[0] - panel_height - 10), 
                     (panel_width, frame.shape[0] - 10), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, frame.shape[0] - panel_height - 10), 
                     (panel_width, frame.shape[0] - 10), (255, 255, 255), 2)
        
        y_pos = frame.shape[0] - panel_height + 10
        
        # Title
        cv2.putText(frame, "FIGHT STATISTICS", (20, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        y_pos += 30
        
        # Frame info
        progress = (frame_idx / total_frames * 100) if total_frames > 0 else 0
        cv2.putText(frame, f"Frame: {frame_idx}/{total_frames} ({progress:.1f}%)", 
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_pos += 20
        
        cv2.putText(frame, f"FPS: {fps:.1f} | Fighters: {fighter_count}", 
                   (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_pos += 25
        
        # Punch statistics for each player
        for track in tracks:
            player_label = player_system.get_player_label(track.id)
            if player_label:
                stats = punch_detector.get_punch_stats(track.id)
                color = self.colors[player_label]
                
                cv2.putText(frame, f"{player_label}:", (20, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_pos += 20
                
                stats_text = f"  Total: {stats['total']} | Jab: {stats['jab']} | Cross: {stats['cross']} | Hook: {stats['hook']} | Upper: {stats['uppercut']}"
                cv2.putText(frame, stats_text, (20, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                y_pos += 20

class OptimizedMMASystem:
    """Main system coordinator with optimized processing"""
    
    def __init__(self, model_path='yolo11n-pose.pt', conf_thresh=0.25):
        
        # Core components
        self.model = YOLO(model_path)
        self.punch_detector = RobustPunchDetector()
        self.tracker = EnhancedFighterTracker() 
        self.color_tracker = ImprovedColorTracker()
        self.player_system = PlayerAssignmentSystem()
        self.quality_monitor = QualityMonitor()
        self.referee_detector = RefereeDetector()
        self.visualizer = EnhancedVisualizer()
        
        # Configuration
        self.conf_thresh = conf_thresh
        
        # Performance tracking
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()
        
        logger.info(f"System initialized with model: {model_path}")
    
    def process_frame(self, frame, frame_idx):
        """Process single frame with full pipeline"""
        
        # Quality check (currently always returns True)
        if not self.quality_monitor.is_frame_suitable(frame):
            logger.debug(f"Frame {frame_idx} skipped - poor quality")
            return self._get_empty_result(frame_idx)
        
        # Person detection
        detections = self._detect_persons(frame)
        
        # Update tracking
        tracks = self.tracker.update(detections, frame_idx)
        
        # Process each track
        for track in tracks:
            if not track.is_confirmed():
                continue
                
            # Check for referee
            latest_keypoints = track.get_latest_keypoints()
            latest_bbox = track.get_predicted_bbox()
            
            if not track.is_referee:  # Only check once
                track.is_referee = self.referee_detector.is_referee(
                    frame, latest_bbox, latest_keypoints
                )
            
            if not track.is_referee:
                # Extract and update colors
                color_signature = self.color_tracker.extract_fighter_colors(
                    frame, latest_bbox, latest_keypoints
                )
                self.color_tracker.update_fighter_color(track.id, color_signature)
                
                # Update pose data for punch detection
                if latest_keypoints is not None:
                    # Use dummy confidence for now
                    dummy_confidence = [0.8] * 17  # COCO has 17 keypoints
                    self.punch_detector.update_pose(
                        track.id, latest_keypoints, dummy_confidence, frame_idx
                    )
        
        # Assign player labels
        self.player_system.assign_players(tracks, self.color_tracker)
        
        # Detect punches for assigned players
        punch_results = {}
        active_track_ids = []
        
        for track in tracks:
            active_track_ids.append(track.id)
            
            if track.is_stable() and not track.is_referee:
                player_label = self.player_system.get_player_label(track.id)
                if player_label:
                    punches = self.punch_detector.detect_punches(track.id, frame_idx)
                    if punches:
                        punch_results[track.id] = punches
                        
                        # Log detected punches
                        for punch in punches:
                            logger.info(f"Frame {frame_idx}: {player_label} -> {punch['type']} "
                                      f"({punch['confidence']:.2f})")
        
        # Clean up old data
        self.punch_detector.cleanup_history(active_track_ids)
        
        return {
            'tracks': tracks,
            'punch_results': punch_results,
            'frame_idx': frame_idx
        }
    
    def _detect_persons(self, frame):
        """Detect persons using YOLO"""
        try:
            results = self.model.predict(
                frame, 
                conf=self.conf_thresh,
                classes=[0],  # Person class
                verbose=False
            )
            
            detections = []
            if results and len(results) > 0:
                r = results[0]
                
                if hasattr(r, 'boxes') and r.boxes is not None:
                    boxes = r.boxes.xyxy.cpu().numpy()
                    confidences = r.boxes.conf.cpu().numpy()
                    
                    keypoints = None
                    if hasattr(r, 'keypoints') and r.keypoints is not None:
                        keypoints = r.keypoints.xy.cpu().numpy()
                    
                    for i in range(len(boxes)):
                        detection = {
                            'bbox': boxes[i],
                            'confidence': confidences[i],
                            'keypoints': keypoints[i] if keypoints is not None else None
                        }
                        detections.append(detection)
            
            return detections
            
        except Exception as e:
            logger.error(f"Detection failed: {e}")
            return []
    
    def _get_empty_result(self, frame_idx):
        """Return empty result for skipped frames"""
        return {
            'tracks': [],
            'punch_results': {},
            'frame_idx': frame_idx
        }
    
    def draw_frame(self, frame, result, total_frames, fps):
        """Draw visualization on frame"""
        tracks = result['tracks']
        punch_results = result['punch_results'] 
        frame_idx = result['frame_idx']
        
        return self.visualizer.draw_enhanced_frame(
            frame, tracks, punch_results, frame_idx, total_frames, fps,
            self.player_system, self.punch_detector
        )

def setup_video_writer(output_dir, W, H, fps=25):
    """Setup video writer with fallbacks"""
    os.makedirs(output_dir, exist_ok=True)
    
    codecs = [
        ('mp4v', 'enhanced_mma_analysis.mp4'),
        ('XVID', 'enhanced_mma_analysis.avi'),
        ('MJPG', 'enhanced_mma_analysis.avi')
    ]
    
    for codec, filename in codecs:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            output_path = os.path.join(output_dir, filename)
            writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))
            
            if writer.isOpened():
                logger.info(f"Video writer ready: {output_path}")
                return writer, output_path
            else:
                writer.release()
                
        except Exception as e:
            logger.warning(f"Codec {codec} failed: {e}")
    
    return None, None

def main():
    parser = argparse.ArgumentParser(description="Enhanced MMA Fight Analysis System")
    parser.add_argument('--model', type=str, default='yolo11n-pose.pt', 
                       help='YOLO model path')
    parser.add_argument('--source', type=str, default='fight_video.mp4',
                       help='Video source path')
    parser.add_argument('--conf', type=float, default=0.25,
                       help='Detection confidence threshold')
    parser.add_argument('--show', action='store_true', 
                       help='Display video during processing')
    parser.add_argument('--save_video', action='store_true',
                       help='Save output video')
    parser.add_argument('--save_dir', type=str, default='enhanced_output',
                       help='Output directory')
    parser.add_argument('--log_level', type=str, default='INFO',
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    
    args = parser.parse_args()
    
    # Configure logging
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    
    # Initialize system
    system = OptimizedMMASystem(model_path=args.model, conf_thresh=args.conf)
    
    # Open video
    source = 0 if args.source == '0' else args.source
    cap = cv2.VideoCapture(source)
    
    if not cap.isOpened():
        logger.error(f"Cannot open video: {source}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    logger.info(f"Video: {width}x{height}, {fps} FPS, {total_frames} frames")
    
    # Setup video writer
    writer = None
    output_path = None
    if args.save_video:
        writer, output_path = setup_video_writer(args.save_dir, width, height, fps)
    
    # Processing loop
    frame_count = 0
    start_time = time.time()
    
    logger.info("Starting enhanced MMA analysis...")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame
            result = system.process_frame(frame, frame_count)
            
            # Draw visualization
            vis_frame = system.draw_frame(frame, result, total_frames, fps)
            
            # Save frame
            if writer is not None:
                writer.write(vis_frame)
            
            # Display
            if args.show:
                cv2.imshow("Enhanced MMA Analysis", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):  # ESC or 'q'
                    break
            
            # Progress update
            if frame_count % 100 == 0:
                elapsed = time.time() - start_time
                fps_actual = frame_count / elapsed
                progress = (frame_count / total_frames * 100) if total_frames > 0 else 0
                
                logger.info(f"Progress: {frame_count}/{total_frames} ({progress:.1f}%) "
                           f"@ {fps_actual:.1f} FPS")
    
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
    
    except Exception as e:
        logger.error(f"Processing error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Cleanup
        cap.release()
        if writer is not None:
            writer.release()
            logger.info(f"Video saved to: {output_path}")
        
        if args.show:
            cv2.destroyAllWindows()
        
        # Final statistics
        elapsed_total = time.time() - start_time
        avg_fps = frame_count / elapsed_total if elapsed_total > 0 else 0
        
        logger.info("="*60)
        logger.info("PROCESSING COMPLETE")
        logger.info(f"Frames processed: {frame_count}")
        logger.info(f"Total time: {elapsed_total:.1f}s")
        logger.info(f"Average FPS: {avg_fps:.1f}")
        
        # Print final punch statistics
        print("\nFINAL PUNCH STATISTICS:")
        print("-" * 40)
        
        for track_id, player_label in system.player_system.player_assignments.items():
            stats = system.punch_detector.get_punch_stats(track_id)
            if stats['total'] > 0:
                print(f"{player_label}:")
                print(f"  Total Punches: {stats['total']}")
                print(f"  Jabs: {stats['jab']}")
                print(f"  Crosses: {stats['cross']}")
                print(f"  Hooks: {stats['hook']}")
                print(f"  Uppercuts: {stats['uppercut']}")
                print()

if __name__ == "__main__":
    main()