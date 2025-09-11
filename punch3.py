import argparse
import time
from collections import deque, defaultdict
import os
import cv2
import numpy as np
from ultralytics import YOLO
import math
from scipy import signal
from scipy.optimize import linear_sum_assignment
import logging

# Import the reliable player detection pipeline as-is
import cleanPlayerDetection as reliable_detection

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
        self.punch_cooldown = fps * 0.8  # 0.8 second cooldown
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
                if len(pose_array) == 34:  # Flattened x,y,x,y format
                    pose_array = pose_array.reshape(17, 2)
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
                confidence_data = np.ones(17) * 0.5  # Default confidence
            else:
                conf_array = np.array(confidence_data)
                if len(conf_array) != 17:
                    confidence_data = np.ones(17) * 0.5

            # Apply confidence-based filtering
            filtered_pose = self._filter_pose(track_id, pose_array, confidence_data)

            self.pose_sequences[track_id].append({
                'pose': pose_array,
                'filtered': filtered_pose,
                'confidence': np.array(confidence_data),
                'frame': frame_idx,
                'timestamp': frame_idx / self.fps
            })
            self.filtered_poses[track_id].append(filtered_pose)

            # Update fighter baseline if we have enough data
            if len(self.pose_sequences[track_id]) > 20:
                self._update_baseline(track_id)
        except Exception as e:
            logger.warning(f"Failed to update pose for track {track_id}: {e}")

    def _filter_pose(self, track_id, pose_data, confidence_data):
        """Apply temporal filtering with confidence weighting - FIXED"""
        pose_array = np.array(pose_data)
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
        alpha = np.clip(conf_array.reshape(-1, 1), 0.3, 0.9)  # Reshape for broadcasting
        filtered = alpha * pose_array + (1 - alpha) * prev_filtered

        # Additional smoothing for low-confidence keypoints
        low_conf_mask = conf_array < 0.5
        if np.any(low_conf_mask):
            filtered[low_conf_mask] = prev_filtered[low_conf_mask]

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
        # 1. Confidence threshold
        if punch_candidate['confidence'] < 0.75:
            return False

        # 2. Movement magnitude check
        if not self._validate_movement_magnitude(punch_candidate):
            return False

        # 3. Direction consistency check
        if not self._validate_direction_consistency(punch_candidate):
            return False

        # 4. Biomechanical plausibility
        if not self._validate_biomechanics(punch_candidate):
            return False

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

class EnhancedVisualizer:
    """Advanced visualization with comprehensive statistics"""
    def __init__(self):
        self.colors = {
            "Player 1": (0, 255, 0),  # Green
            "Player 2": (0, 0, 255),  # Red
            "Pending": (0, 165, 255),  # Orange
            "Referee": (255, 0, 0),  # Blue
            "Invalid": (128, 128, 128)  # Gray
        }

    def draw_enhanced_frame(self, frame, detections, punch_results, frame_idx, total_frames, fps, punch_detector, pipeline):
        """Draw comprehensive visualization using reliable pipeline's visualizer"""
        # Use the reliable pipeline's draw_frame for visualization, adapting punch results
        vis_frame = pipeline.draw_frame(frame, detections, frame_idx, total_frames)

        # Overlay punch notifications and statistics
        y_offset = 50
        fighter_count = sum(1 for d in detections if pipeline.tracker.is_eligible_fighter(d['track_id']))
        for det in detections:
            track_id = det['track_id']
            if track_id in punch_results:
                punches = punch_results[track_id]
                player_label = pipeline.tracker.get_color_label(track_id) or pipeline.tracker.get_player_label(track_id)
                if player_label:
                    color = self.colors.get(player_label, (255, 255, 255))
                    for punch in punches:
                        punch_text = f"{player_label}: {punch['type'].upper()} ({punch['confidence']:.2f})"
                        cv2.putText(vis_frame, punch_text, (10, y_offset),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                        y_offset += 30

        # Draw statistics panel
        panel_height = 200
        panel_width = 400
        cv2.rectangle(vis_frame, (10, vis_frame.shape[0] - panel_height - 10),
                      (panel_width, vis_frame.shape[0] - 10), (0, 0, 0), -1)
        cv2.rectangle(vis_frame, (10, vis_frame.shape[0] - panel_height - 10),
                      (panel_width, vis_frame.shape[0] - 10), (255, 255, 255), 2)
        y_pos = vis_frame.shape[0] - panel_height + 10

        cv2.putText(vis_frame, "FIGHT STATISTICS", (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        y_pos += 30

        progress = (frame_idx / total_frames * 100) if total_frames > 0 else 0
        cv2.putText(vis_frame, f"Frame: {frame_idx}/{total_frames} ({progress:.1f}%)",
                    (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_pos += 20
        cv2.putText(vis_frame, f"FPS: {fps:.1f} | Fighters: {fighter_count}",
                    (20, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        y_pos += 25

        # Punch statistics for each player
        for det in detections:
            track_id = det['track_id']
            player_label = pipeline.tracker.get_color_label(track_id) or pipeline.tracker.get_player_label(track_id)
            if player_label:
                stats = punch_detector.get_punch_stats(track_id)
                color = self.colors[player_label]
                cv2.putText(vis_frame, f"{player_label}:", (20, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_pos += 20
                stats_text = f" Total: {stats['total']} | Jab: {stats['jab']} | Cross: {stats['cross']} | Hook: {stats['hook']} | Upper: {stats['uppercut']}"
                cv2.putText(vis_frame, stats_text, (20, y_pos),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                y_pos += 20

        return vis_frame

class OptimizedMMASystem:
    """Main system coordinator with optimized processing using reliable detection"""
    def __init__(self, model_path='yolo11n-pose.pt', conf_thresh=0.25):
        # Use the reliable MMAFighterPipeline for detection
        self.pipeline = reliable_detection.MMAFighterPipeline(model_path=model_path, conf_thresh=conf_thresh)
        self.punch_detector = RobustPunchDetector()
        self.quality_monitor = QualityMonitor()
        self.visualizer = EnhancedVisualizer()

        # Performance tracking
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()
        logger.info(f"System initialized with model: {model_path}")

    def setup_roi(self, frame, auto_detect=True):
        """Setup ROI using reliable pipeline"""
        self.pipeline.setup_roi(frame, auto_detect)

    def process_frame(self, frame, frame_idx):
        """Process single frame with full pipeline using reliable detection"""
        # Quality check (currently always returns True)
        if not self.quality_monitor.is_frame_suitable(frame):
            logger.debug(f"Frame {frame_idx} skipped - poor quality")
            return self._get_empty_result(frame_idx)

        # Use reliable pipeline for detections
        detections = self.pipeline.process_frame(frame, frame_idx)

        # Process detections for punch analysis
        punch_results = {}
        active_track_ids = []
        for det in detections:
            track_id = det['track_id']
            active_track_ids.append(track_id)
            if self.pipeline.tracker.is_eligible_fighter(track_id) and not det['is_clothed']:
                # Extract keypoints and confidence
                kxy, kcf = det['keypoints']
                # Update pose for punch detection
                self.punch_detector.update_pose(track_id, kxy, kcf, frame_idx)
                # Detect punches
                punches = self.punch_detector.detect_punches(track_id, frame_idx)
                if punches:
                    punch_results[track_id] = punches
                    # Log detected punches
                    player_label = self.pipeline.tracker.get_color_label(track_id) or self.pipeline.tracker.get_player_label(track_id)
                    for punch in punches:
                        logger.info(f"Frame {frame_idx}: {player_label} -> {punch['type']} ({punch['confidence']:.2f})")

        # Clean up old data
        self.punch_detector.cleanup_history(active_track_ids)

        return {
            'detections': detections,
            'punch_results': punch_results,
            'frame_idx': frame_idx
        }

    def _get_empty_result(self, frame_idx):
        """Return empty result for skipped frames"""
        return {
            'detections': [],
            'punch_results': {},
            'frame_idx': frame_idx
        }

    def draw_frame(self, frame, result, total_frames, fps):
        """Draw visualization on frame"""
        detections = result['detections']
        punch_results = result['punch_results']
        frame_idx = result['frame_idx']
        return self.visualizer.draw_enhanced_frame(
            frame, detections, punch_results, frame_idx, total_frames, fps, self.punch_detector, self.pipeline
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
    parser.add_argument('--interactive_roi', action='store_true', help='Interactive ROI selection')
    args = parser.parse_args()

    # Configure logging
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Initialize system with reliable detection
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

    # Setup ROI using reliable pipeline
    ret, first_frame = cap.read()
    if not ret:
        logger.error("Cannot read first frame")
        return
    system.setup_roi(first_frame, auto_detect=not args.interactive_roi)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset to start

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
                logger.info(f"Progress: {frame_count}/{total_frames} ({progress:.1f}%) @ {fps_actual:.1f} FPS")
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
        for track_id in system.pipeline.tracker.track_info:
            player_label = system.pipeline.tracker.get_color_label(track_id) or system.pipeline.tracker.get_player_label(track_id)
            if player_label:
                stats = system.punch_detector.get_punch_stats(track_id)
                if stats['total'] > 0:
                    print(f"{player_label}:")
                    print(f" Total Punches: {stats['total']}")
                    print(f" Jabs: {stats['jab']}")
                    print(f" Crosses: {stats['cross']}")
                    print(f" Hooks: {stats['hook']}")
                    print(f" Uppercuts: {stats['uppercut']}")
                    print()

if __name__ == "__main__":
    main()
