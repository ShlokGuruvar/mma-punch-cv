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
        self.punch_cooldown = fps * 0.5  # 0.5 second cooldown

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
        alpha = conf_array.reshape(-1, 1)  # Reshape for broadcasting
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
                if score > 0.35:  # High confidence threshold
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
        if punch_candidate['confidence'] < 0.1:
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


class MMAFighterDetector:
    """Handles fighter detection and validation logic"""

    def __init__(self, conf_thresh=0.5, kp_conf_thresh=0.5, required_ratio=0.65):
        self.conf_thresh = conf_thresh
        self.kp_conf_thresh = kp_conf_thresh
        self.required_ratio = required_ratio

        # COCO keypoint indices
        self.NOSE = 0; self.LEFT_EYE = 1; self.RIGHT_EYE = 2
        self.LEFT_SHOULDER = 5; self.RIGHT_SHOULDER = 6
        self.LEFT_ELBOW = 7; self.RIGHT_ELBOW = 8
        self.LEFT_WRIST = 9; self.RIGHT_WRIST = 10
        self.LEFT_HIP = 11; self.RIGHT_HIP = 12
        self.LEFT_KNEE = 13; self.RIGHT_KNEE = 14
        self.LEFT_ANKLE = 15; self.RIGHT_ANKLE = 16

        self.UPPER_BODY = [self.LEFT_SHOULDER, self.RIGHT_SHOULDER,
                          self.LEFT_ELBOW, self.RIGHT_ELBOW,
                          self.LEFT_WRIST, self.RIGHT_WRIST, self.NOSE]
        self.LOWER_BODY = [self.LEFT_HIP, self.RIGHT_HIP,
                          self.LEFT_KNEE, self.RIGHT_KNEE,
                          self.LEFT_ANKLE, self.RIGHT_ANKLE]
        self.CORE = [self.LEFT_SHOULDER, self.RIGHT_SHOULDER,
                    self.LEFT_HIP, self.RIGHT_HIP]

    def compute_visibility_ratio(self, kpt_conf):
        """Compute ratio of visible keypoints"""
        conf = np.array(kpt_conf).reshape(-1)
        valid = (conf >= self.kp_conf_thresh).sum()
        total = conf.size if conf.size > 0 else 1
        return valid / total

    def body_core_visible(self, kpt_conf):
        """Check if core body parts are visible"""
        conf = np.array(kpt_conf).reshape(-1)
        core_confs = conf[self.CORE]
        return (core_confs >= self.kp_conf_thresh).sum() >= 3

    def bbox_in_roi(self, box_xyxy, roi_polygon):
        """Check if bounding box center is in ROI"""
        if roi_polygon is None:
            return True

        x1, y1, x2, y2 = box_xyxy
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        return cv2.pointPolygonTest(roi_polygon, (center_x, center_y), False) >= 0

    def is_valid_fighter(self, kpt_xy, kpt_conf, box_xyxy, frame_w, frame_h, roi_polygon=None):
        """Enhanced fighter validation with MMA-specific checks"""
        # Basic visibility check
        vis_ratio = self.compute_visibility_ratio(kpt_conf)
        if vis_ratio < self.required_ratio:
            return False, vis_ratio, "low_keypoint_ratio"

        # Core visibility check
        if not self.body_core_visible(kpt_conf):
            return False, vis_ratio, "core_not_visible"

        # ROI check (ring/cage area)
        if not self.bbox_in_roi(box_xyxy, roi_polygon):
            return False, vis_ratio, "outside_roi"

        # Upper/lower body completeness
        conf = np.array(kpt_conf).reshape(-1)
        upper_ok = (conf[self.UPPER_BODY] >= self.kp_conf_thresh).sum() >= 3
        lower_ok = (conf[self.LOWER_BODY] >= self.kp_conf_thresh).sum() >= 2

        if not (upper_ok and lower_ok):
            return False, vis_ratio, "incomplete_body"

        return True, vis_ratio, "valid_fighter"


class AttireAnalyzer:
    """Analyzes fighter attire for identification and referee exclusion"""

    def __init__(self):
        self.color_history = {}  # track_id -> color signature

    def extract_shorts_color(self, frame, kpt_xy, kpt_conf, box_xyxy):
        """Extract dominant color from shorts region"""
        try:
            # Get hip and knee keypoints for shorts region
            conf = np.array(kpt_conf).reshape(-1)
            pts = np.array(kpt_xy)

            left_hip_conf = conf[11] if len(conf) > 11 else 0
            right_hip_conf = conf[12] if len(conf) > 12 else 0
            left_knee_conf = conf[13] if len(conf) > 13 else 0
            right_knee_conf = conf[14] if len(conf) > 14 else 0

            # If we have good hip/knee points, use them
            if (left_hip_conf > 0.5 and left_knee_conf > 0.5) or \
               (right_hip_conf > 0.5 and right_knee_conf > 0.5):
                # Create shorts region mask
                hip_y = int((pts[11][1] + pts[12][1]) / 2) if len(pts) > 12 else int(box_xyxy[1] + (box_xyxy[3] - box_xyxy[1]) * 0.6)
                knee_y = int((pts[13][1] + pts[14][1]) / 2) if len(pts) > 14 else int(box_xyxy[3] - (box_xyxy[3] - box_xyxy[1]) * 0.2)

                x1, y1, x2, y2 = map(int, box_xyxy)
                shorts_region = frame[max(0, hip_y):min(frame.shape[0], knee_y),
                                    max(0, x1):min(frame.shape[1], x2)]

                if shorts_region.size > 0:
                    # Convert to HSV and get dominant color
                    hsv = cv2.cvtColor(shorts_region, cv2.COLOR_BGR2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
                    dominant_color = np.unravel_index(hist.argmax(), hist.shape)
                    return dominant_color

            # Fallback: use lower portion of bounding box
            x1, y1, x2, y2 = map(int, box_xyxy)
            lower_region = frame[int(y1 + (y2-y1)*0.6):int(y2-10), x1:x2]

            if lower_region.size > 0:
                hsv = cv2.cvtColor(lower_region, cv2.COLOR_BGR2HSV)
                hist = cv2.calcHist([hsv], [0, 1], None, [50, 60], [0, 180, 0, 256])
                dominant_color = np.unravel_index(hist.argmax(), hist.shape)
                return dominant_color

        except Exception as e:
            print(f"Color extraction error: {e}")

        return (0, 0)  # Default color signature

    def detect_clothing_coverage(self, frame, kpt_xy, kpt_conf, box_xyxy):
        """Enhanced referee detection with stricter thresholds"""
        try:
            x1, y1, x2, y2 = map(int, box_xyxy)
            person_region = frame[y1:y2, x1:x2]

            if person_region.size == 0:
                return False

            # Convert to HSV for better skin detection
            hsv = cv2.cvtColor(person_region, cv2.COLOR_BGR2HSV)

            # Enhanced skin color ranges
            lower_skin1 = np.array([0, 20, 70])
            upper_skin1 = np.array([20, 255, 255])
            lower_skin2 = np.array([160, 20, 70])  # Additional range for different skin tones
            upper_skin2 = np.array([180, 255, 255])

            skin_mask1 = cv2.inRange(hsv, lower_skin1, upper_skin1)
            skin_mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
            skin_mask = cv2.bitwise_or(skin_mask1, skin_mask2)

            # Calculate skin percentage
            skin_pixels = np.sum(skin_mask > 0)
            total_pixels = skin_mask.size
            skin_percentage = skin_pixels / total_pixels if total_pixels > 0 else 0

            # More conservative threshold for referee detection
            # Referees typically have < 15% skin showing (stricter than original 30%)
            return skin_percentage < 0.15

        except Exception as e:
            print(f"Clothing coverage error: {e}")
            return False

    def update_color_signature(self, track_id, color_signature):
        """Update color history for track"""
        if track_id not in self.color_history:
            self.color_history[track_id] = []

        self.color_history[track_id].append(color_signature)

        # Keep only recent colors (last 30 frames)
        if len(self.color_history[track_id]) > 30:
            self.color_history[track_id].pop(0)

    def get_stable_color(self, track_id):
        """Get most consistent color for a track"""
        if track_id not in self.color_history or not self.color_history[track_id]:
            return (0, 0)

        # Return most common color signature
        colors = self.color_history[track_id]
        if len(colors) >= 5:
            # Use median of recent colors for stability
            h_values = [c[0] for c in colors[-10:]]
            s_values = [c[1] for c in colors[-10:]]
            return (int(np.median(h_values)), int(np.median(s_values)))

        return colors[-1]


class FighterTracker:
    """Enhanced fighter tracking with exactly 2 fighters"""

    def __init__(self, min_detection_seconds=0.5, fps=25):
        self.min_detection_seconds = min_detection_seconds
        self.fps = fps
        self.track_info = {}  # track_id -> track data
        self.player_mapping = {}  # track_id -> "Player 1" or "Player 2"
        self.assigned_players = set()  # Keep track of assigned player slots
        self.max_missed_frames = int(fps * 3)  # 3 seconds tolerance
        self.player_color = {"Player 1": None, "Player 2": None}  # HSV tuples
        self.color_owner = {}  # track_id -> player label

    def update_track(self, track_id, current_frame, is_valid_fighter, color_signature, is_referee=False):
        """Update tracking information with referee handling"""
        if track_id not in self.track_info:
            self.track_info[track_id] = {
                "first_frame": current_frame,
                "last_frame": current_frame,
                "eligible": False,
                "valid_count": 0,
                "color_signature": color_signature,
                "activity_score": 0,
                "is_referee": is_referee  # Track referee status
            }

        info = self.track_info[track_id]
        info["last_frame"] = current_frame
        info["color_signature"] = color_signature

        # Mark as referee if detected (permanent)
        if is_referee:
            info["is_referee"] = True
            info["eligible"] = False  # Referees can never be eligible
            return

        # Only update fighter stats if not a referee
        if not info.get("is_referee", False) and is_valid_fighter:
            info["valid_count"] += 1
            info["activity_score"] += 1

        # Check eligibility
        elapsed_seconds = (current_frame - info["first_frame"]) / max(self.fps, 1)
        if not info["eligible"] and elapsed_seconds >= self.min_detection_seconds and info["valid_count"] >= 10:
            info["eligible"] = True

    def assign_player_labels(self):
        """FIXED: Assign Player 1 and Player 2 labels to top 2 eligible tracks"""
        # Get eligible tracks sorted by activity
        eligible_tracks = [
            (track_id, info) for track_id, info in self.track_info.items()
            if info["eligible"] and not info.get("is_referee", False)
        ]
        
        # Sort by activity score (most active fighters)
        eligible_tracks.sort(key=lambda x: x[1]["activity_score"], reverse=True)
        
        # FIXED: Only reassign if we have exactly 2 eligible tracks
        if len(eligible_tracks) >= 2:
            top_two_tracks = [t[0] for t in eligible_tracks[:2]]
            
            # CASE 1: No assignments yet - assign top 2
            if len(self.player_mapping) == 0:
                self.player_mapping[top_two_tracks[0]] = "Player 1"
                self.player_mapping[top_two_tracks[1]] = "Player 2"
                self.assigned_players = {"Player 1", "Player 2"}
                
            # CASE 2: Only one assignment - add second with different label
            elif len(self.player_mapping) == 1:
                existing_track = list(self.player_mapping.keys())[0]
                existing_label = self.player_mapping[existing_track]
                other_track = [t for t in top_two_tracks if t != existing_track][0]
                new_label = "Player 2" if existing_label == "Player 1" else "Player 1"
                self.player_mapping[other_track] = new_label
                self.assigned_players.add(new_label)
                
            # CASE 3: Check for duplicate assignments and fix
            elif len(self.player_mapping) >= 2:
                assigned_labels = list(self.player_mapping.values())
                if len(set(assigned_labels)) < len(assigned_labels):
                    # We have duplicates - force reassignment
                    self.force_separate_assignments()

    def force_separate_assignments(self):
        """Force exactly 2 different players to be assigned"""
        eligible_tracks = [
            (track_id, info) for track_id, info in self.track_info.items()
            if info["eligible"] and not info.get("is_referee", False)
        ]
        
        if len(eligible_tracks) < 2:
            return
        
        # Sort by activity and take top 2
        eligible_tracks.sort(key=lambda x: x[1]["activity_score"], reverse=True)
        track1, track2 = eligible_tracks[0][0], eligible_tracks[1][0]
        
        # Clear and reassign
        self.player_mapping.clear()
        self.assigned_players.clear()
        
        self.player_mapping[track1] = "Player 1"
        self.player_mapping[track2] = "Player 2" 
        self.assigned_players = {"Player 1", "Player 2"}
        
        print(f"Forced separation: Track {track1} -> Player 1, Track {track2} -> Player 2")


    def get_player_label(self, track_id):
        """Get player label with priority: color-based > activity-based"""
        # Priority 1: Color-based (more reliable for MMA)
        color_label = self.color_owner.get(track_id, None)
        if color_label and color_label in ["Player 1", "Player 2"]:
            return color_label
        
        # Priority 2: Activity-based  
        activity_label = self.player_mapping.get(track_id, None)
        return activity_label


    def is_eligible_fighter(self, track_id):
        """Enhanced check that excludes referees"""
        info = self.track_info.get(track_id, {})
        return info.get("eligible", False) and not info.get("is_referee", False)

    def cleanup_stale_tracks(self, current_frame):
        """Remove old tracks"""
        to_delete = []
        for track_id, info in self.track_info.items():
            if current_frame - info["last_frame"] > self.max_missed_frames:
                to_delete.append(track_id)

        for track_id in to_delete:
            if track_id in self.player_mapping:
                player_label = self.player_mapping[track_id]
                del self.player_mapping[track_id]
                self.assigned_players.discard(player_label)
            del self.track_info[track_id]

        return len(to_delete)

    def _hue_dist(self, h1, h2):
        """Compute circular distance between hues (0-179 range)"""
        return min(abs(h1 - h2), 180 - abs(h1 - h2))

    def _color_dist(self, c1, c2, wH=1.0, wS=0.3):
        """Compute weighted distance between HSV colors"""
        h1, s1 = c1
        h2, s2 = c2
        dH = self._hue_dist(h1, h2)
        dS = abs(s1 - s2)
        return math.sqrt((wH * dH) ** 2 + (wS * dS) ** 2)

    def bind_player_by_color(self, track_id, stable_color, eligible, seed_thresh=30, match_thresh=15):
        """FIXED: Better color-based assignment with stronger separation"""
        if not eligible or stable_color == (0, 0):
            if track_id in self.color_owner:
                self.color_owner.pop(track_id)
            return
        
        def color_distance(c1, c2):
            h1, s1 = c1
            h2, s2 = c2
            # Better hue distance calculation (circular)
            h_diff = min(abs(h1 - h2), 180 - abs(h1 - h2))
            s_diff = abs(s1 - s2)
            return np.sqrt((h_diff * 2.0) ** 2 + (s_diff * 0.8) ** 2)
        
        # If no colors assigned yet
        if self.player_color["Player 1"] is None:
            self.player_color["Player 1"] = stable_color
            self.color_owner[track_id] = "Player 1"
            return
        
        # If only Player 1 has color
        if self.player_color["Player 2"] is None:
            dist_to_p1 = color_distance(stable_color, self.player_color["Player 1"])
            
            # STRONGER separation requirement
            if dist_to_p1 >= seed_thresh:
                self.player_color["Player 2"] = stable_color
                self.color_owner[track_id] = "Player 2"
            else:
                self.color_owner[track_id] = "Player 1"
            return
        
        # Both colors exist - assign to closest
        dist_to_p1 = color_distance(stable_color, self.player_color["Player 1"])
        dist_to_p2 = color_distance(stable_color, self.player_color["Player 2"])
        
        if dist_to_p1 < dist_to_p2 and dist_to_p1 <= match_thresh:
            self.color_owner[track_id] = "Player 1"
        elif dist_to_p2 < dist_to_p1 and dist_to_p2 <= match_thresh:
            self.color_owner[track_id] = "Player 2"


    def get_color_label(self, track_id):
        """Get color-based player label"""
        return self.color_owner.get(track_id, None)


class ROIManager:
    """Manages ring/cage region of interest"""

    def __init__(self):
        self.roi_polygon = None
        self.roi_set = False

    def set_roi_interactive(self, frame):
        """Interactive ROI selection (optional)"""
        def mouse_callback(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN:
                param['points'].append([x, y])
                cv2.circle(param['frame'], (x, y), 5, (0, 255, 0), -1)
                cv2.imshow('ROI Selection', param['frame'])

        clone = frame.copy()
        points_data = {'points': [], 'frame': clone}
        cv2.imshow('ROI Selection', clone)
        cv2.setMouseCallback('ROI Selection', mouse_callback, points_data)

        print("Click to define ring/cage area. Press 'q' when done.")
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') and len(points_data['points']) >= 3:
                break

        cv2.destroyWindow('ROI Selection')

        if len(points_data['points']) >= 3:
            self.roi_polygon = np.array(points_data['points'], dtype=np.int32)
            self.roi_set = True
            print(f"ROI set with {len(points_data['points'])} points")

        return self.roi_polygon

    def auto_detect_roi(self, frame):
        """Auto-detect ring/cage area (simple version)"""
        # Simple approach: assume center 80% of frame is fighting area
        h, w = frame.shape[:2]
        margin_x, margin_y = int(w * 0.1), int(h * 0.1)

        self.roi_polygon = np.array([
            [margin_x, margin_y],
            [w - margin_x, margin_y],
            [w - margin_x, h - margin_y],
            [margin_x, h - margin_y]
        ], dtype=np.int32)

        self.roi_set = True
        return self.roi_polygon

    def get_roi(self):
        """Get current ROI polygon"""
        return self.roi_polygon if self.roi_set else None


class Visualizer:
    """Handles all drawing and visualization"""

    def __init__(self):
        self.colors = {
            "Player 1": (0, 255, 0),      # Green
            "Player 2": (255, 0, 0),      # Blue
            "Pending": (0, 165, 255),     # Orange
            "Referee": (0, 0, 255),       # Red
            "Invalid": (128, 128, 128)    # Gray
        }

    def draw_keypoints(self, frame, kpt_xy, kpt_conf, color, conf_thresh=0.5):
        """Draw pose keypoints"""
        conf = np.array(kpt_conf).reshape(-1)
        pts = np.array(kpt_xy)

        for i in range(min(len(conf), len(pts))):
            if conf[i] >= conf_thresh:
                px, py = int(pts[i][0]), int(pts[i][1])
                cv2.circle(frame, (px, py), 3, color, -1)

    def draw_detection(self, frame, box_xyxy, kpt_xy, kpt_conf, label, status, visibility_ratio, punch_stats=None):
        """Draw detection with appropriate styling and punch stats"""
        x1, y1, x2, y2 = map(int, box_xyxy)

        # Choose color based on status
        if "Player" in label:
            color = self.colors[label]
            thickness = 3
        elif status == "pending":
            color = self.colors["Pending"]
            thickness = 2
        elif status == "referee":
            color = self.colors["Referee"]
            thickness = 2
        else:
            color = self.colors["Invalid"]
            thickness = 1

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Draw label with visibility
        label_text = f"Player ({visibility_ratio*100:.0f}%)"
        cv2.putText(frame, label_text, (x1, y1-8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Draw punch stats if available and is a player
        if punch_stats and "Player" in label:
            stats_y = y1 - 30
            stats_text = f"Punches: {punch_stats['total']} (J:{punch_stats['jab']} C:{punch_stats['cross']} H:{punch_stats['hook']} U:{punch_stats['uppercut']})"
            cv2.putText(frame, stats_text, (x1, stats_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Draw keypoints
        self.draw_keypoints(frame, kpt_xy, kpt_conf, color)

    def draw_roi(self, frame, roi_polygon):
        """Draw ROI polygon"""
        if roi_polygon is not None:
            cv2.polylines(frame, [roi_polygon], True, (255, 255, 0), 2)

    def draw_stats(self, frame, frame_count, total_frames, fps, fighter_count, tracker_stats):
        """Draw frame statistics"""
        stats_text = [
            f"FPS: {fps:.1f}",
            f"Frame: {frame_count}/{total_frames}",
            f"Active Fighters: {fighter_count}",
            f"Tracked Objects: {len(tracker_stats)}"
        ]

        for i, text in enumerate(stats_text):
            cv2.putText(frame, text, (10, 30 + i*30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)


class MMAFighterPipeline:
    """Main pipeline coordinator with punch detection integration"""

    def __init__(self, model_path='yolo11n-pose.pt', conf_thresh=0.5):
        # Initialize all components
        self.detector = MMAFighterDetector(conf_thresh=conf_thresh)
        self.attire_analyzer = AttireAnalyzer()
        self.tracker = FighterTracker()
        self.roi_manager = ROIManager()
        self.visualizer = Visualizer()

        # Load model
        self.model = YOLO(model_path)
        print(f"Loaded model: {model_path}")

        # Performance tracking
        self.fps_history = deque(maxlen=30)
        self.last_time = time.time()

        # Initialize punch detector
        self.punch_detector = RobustPunchDetector(fps=25)

    def setup_roi(self, frame, auto_detect=True):
        """Setup region of interest"""
        if auto_detect:
            return self.roi_manager.auto_detect_roi(frame)
        else:
            return self.roi_manager.set_roi_interactive(frame)

    def process_frame(self, frame, frame_count):
        """Process single frame with proper referee handling and punch detection"""
        H, W = frame.shape[:2]

        # Run YOLO tracking
        try:
            results = self.model.track(
                frame,
                conf=self.detector.conf_thresh,
                classes=[0],  # person class only
                verbose=False,
                persist=True,
                tracker='bytetrack.yaml'
            )
        except Exception as e:
            print(f"Tracking error: {e}")
            results = self.model.predict(frame, conf=self.detector.conf_thresh, classes=[0], verbose=False)

        # Process detections
        detections = []
        active_track_ids = []

        if results and len(results) > 0:
            r = results[0]
            if hasattr(r, 'boxes') and r.boxes is not None and hasattr(r, 'keypoints'):
                boxes_xyxy = r.boxes.xyxy.cpu().numpy() if r.boxes.xyxy is not None else []
                kpt_xy = r.keypoints.xy.cpu().numpy() if r.keypoints.xy is not None else []
                kpt_conf = r.keypoints.conf.cpu().numpy() if r.keypoints.conf is not None else []
                track_ids = r.boxes.id.cpu().numpy() if getattr(r.boxes, 'id', None) is not None else []

                # Handle missing track IDs
                if len(track_ids) == 0:
                    track_ids = list(range(len(boxes_xyxy)))

                # Process each detection
                for i in range(min(len(boxes_xyxy), len(kpt_xy), len(kpt_conf), len(track_ids))):
                    track_id = int(track_ids[i])
                    active_track_ids.append(track_id)
                    box = boxes_xyxy[i]
                    kxy = kpt_xy[i]
                    kcf = kpt_conf[i]

                    # ALWAYS extract color first (before any conditions)
                    color_sig = self.attire_analyzer.extract_shorts_color(frame, kxy, kcf, box)

                    # Check for referee FIRST
                    is_clothed = self.attire_analyzer.detect_clothing_coverage(frame, kxy, kcf, box)

                    if is_clothed:
                        # Person is a referee - mark as invalid
                        is_valid = False
                        vis_ratio = 0.0
                        reason = "referee_detected"
                        # Don't update color signature for referees
                    else:
                        # Validate as potential fighter
                        is_valid, vis_ratio, reason = self.detector.is_valid_fighter(
                            kxy, kcf, box, W, H, self.roi_manager.get_roi()
                        )

                        # Update attire history only for non-referees
                        self.attire_analyzer.update_color_signature(track_id, color_sig)

                        # Update punch detector with pose data for valid fighters
                        if is_valid:
                            self.punch_detector.update_pose(track_id, kxy, kcf, frame_count)

                    # Update tracker with referee status
                    self.tracker.update_track(track_id, frame_count, is_valid, color_sig, is_referee=is_clothed)

                    # Color-based player binding only for valid fighters
                    if not is_clothed:  # Only bind colors for non-referees
                        stable_color = self.attire_analyzer.get_stable_color(track_id)
                        self.tracker.bind_player_by_color(track_id, stable_color,
                                                        is_valid and self.tracker.is_eligible_fighter(track_id))

                    detections.append({
                        'track_id': track_id,
                        'box': box,
                        'keypoints': (kxy, kcf),
                        'is_valid': is_valid,
                        'vis_ratio': vis_ratio,
                        'reason': reason,
                        'is_clothed': is_clothed
                    })

        # Run punch detection for eligible fighters
        punch_detections = {}
        for track_id in active_track_ids:
            if self.tracker.is_eligible_fighter(track_id):
                punches = self.punch_detector.detect_punches(track_id, frame_count)
                if punches:
                    punch_detections[track_id] = punches

        # Assign player labels
        self.tracker.assign_player_labels()

        # VALIDATION: Check for duplicate assignments
        if len(self.tracker.player_mapping) >= 2:
            assigned_labels = list(self.tracker.player_mapping.values())
            if len(set(assigned_labels)) < len(assigned_labels):
                print(f"Frame {frame_count}: Fixing duplicate player assignments...")
                self.tracker.force_separate_assignments()

        # Force separation every 150 frames as safety measure
        if frame_count % 150 == 0:
            eligible_count = sum(1 for info in self.tracker.track_info.values() 
                                if info["eligible"] and not info.get("is_referee", False))
            if eligible_count >= 2 and len(set(self.tracker.player_mapping.values())) < 2:
                self.tracker.force_separate_assignments()


        # Cleanup stale tracks
        self.tracker.cleanup_stale_tracks(frame_count)
        self.punch_detector.cleanup_history(active_track_ids)

        return detections, punch_detections

    def draw_frame(self, frame, detections, punch_detections, frame_count, total_frames):
        """Draw all annotations on frame including punch information"""
        vis_frame = frame.copy()

        # Draw ROI
        self.visualizer.draw_roi(vis_frame, self.roi_manager.get_roi())

        # Draw detections
        fighter_count = 0

        for det in detections:
            track_id = det['track_id']

            # Get punch stats for this fighter
            punch_stats = None
            if self.tracker.is_eligible_fighter(track_id):
                punch_stats = self.punch_detector.get_punch_stats(track_id)

            # Determine status and label
            if self.tracker.is_eligible_fighter(track_id):
                # Try color-based label first, fallback to activity-based
                player_label = self.tracker.get_color_label(track_id) or self.tracker.get_player_label(track_id)
                if player_label:
                    label = player_label
                    status = "fighter"
                    fighter_count += 1
                else:
                    label = f"Fighter ID:{track_id}"
                    status = "pending"
            elif det['is_clothed']:
                label = f"Referee ID:{track_id}"
                status = "referee"
            elif det['is_valid']:
                label = f"Pending ID:{track_id}"
                status = "pending"
            else:
                label = f"Invalid ({det['reason']}) ID:{track_id}"
                status = "invalid"

            # Draw detection with punch stats
            kxy, kcf = det['keypoints']
            self.visualizer.draw_detection(
                vis_frame, det['box'], kxy, kcf,
                label, status, det['vis_ratio'], punch_stats
            )

        # Draw punch detection highlights
        for track_id, punches in punch_detections.items():
            for punch in punches:
                # Get fighter's bounding box
                for det in detections:
                    if det['track_id'] == track_id:
                        x1, y1, x2, y2 = map(int, det['box'])
                        # Draw punch detection indicator
                        cv2.putText(vis_frame, f"PUNCH: {punch['type'].upper()}", 
                                  (x1, y2 + 25),
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        break

        # Update FPS
        current_time = time.time()
        self.fps_history.append(1.0 / max(current_time - self.last_time, 1e-6))
        self.last_time = current_time
        avg_fps = np.mean(self.fps_history) if self.fps_history else 0

        # Draw stats
        self.visualizer.draw_stats(
            vis_frame, frame_count, total_frames, avg_fps,
            fighter_count, self.tracker.track_info
        )

        return vis_frame


def setup_video_writer(output_dir, W, H, fps=25):
    """Setup video writer with codec fallbacks"""
    codecs_to_try = [
        ('mp4v', 'mma_fighters_tracked.mp4'),
        ('XVID', 'mma_fighters_tracked.avi'),
        ('MJPG', 'mma_fighters_tracked.avi')
    ]

    for codec_name, filename in codecs_to_try:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec_name)
            output_path = os.path.join(output_dir, filename)
            writer = cv2.VideoWriter(output_path, fourcc, fps, (W, H))

            if writer.isOpened():
                print(f"✓ Video writer initialized with {codec_name}")
                return writer, output_path
            else:
                writer.release()
        except Exception as e:
            print(f"✗ Error with {codec_name}: {e}")

    return None, None


def main():
    parser = argparse.ArgumentParser(description="MMA Fighter Detection Pipeline with Punch Detection")
    parser.add_argument('--model', type=str, default='yolo11n-pose.pt', help='YOLO model path')
    parser.add_argument('--source', type=str, default='fight_video.mp4', help='Video source')
    parser.add_argument('--conf', type=float, default=0.25, help='Detection confidence')
    parser.add_argument('--show', action='store_true', help='Display video')
    parser.add_argument('--save_video', action='store_true', help='Save output video')
    parser.add_argument('--save_dir', type=str, default='mma_output', help='Output directory')
    parser.add_argument('--interactive_roi', action='store_true', help='Interactive ROI selection')

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Output directory: {os.path.abspath(args.save_dir)}")

    # Initialize pipeline
    pipeline = MMAFighterPipeline(model_path=args.model, conf_thresh=args.conf)

    # Open video
    source = 0 if args.source == '0' else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")

    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Setup ROI
    ret, first_frame = cap.read()
    if not ret:
        raise RuntimeError("Cannot read first frame")

    H, W = first_frame.shape[:2]
    pipeline.setup_roi(first_frame, auto_detect=not args.interactive_roi)

    # Setup video writer
    writer = None
    output_path = None
    if args.save_video:
        writer, output_path = setup_video_writer(args.save_dir, W, H, fps)

    # Reset video to start
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_count = 0

    print("Starting MMA fighter detection with punch analysis...")
    print("=" * 60)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Process frame
            detections, punch_detections = pipeline.process_frame(frame, frame_count)

            # Draw annotations
            vis_frame = pipeline.draw_frame(frame, detections, punch_detections, frame_count, total_frames)

            # Save video frame
            if writer is not None:
                writer.write(vis_frame)

            # Display
            if args.show:
                cv2.imshow("MMA Fighter Detection with Punch Analysis", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):  # ESC or 'q'
                    break

            # Progress update
            if frame_count % 100 == 0:
                active_fighters = sum(1 for d in detections if pipeline.tracker.is_eligible_fighter(d['track_id']))
                player_assignments = len(pipeline.tracker.player_mapping)
                total_punches = sum(pipeline.punch_detector.get_punch_stats(tid)['total'] 
                                  for tid in pipeline.tracker.player_mapping.keys())
                print(f"Frame {frame_count}/{total_frames} - Active Fighters: {active_fighters}, Players: {player_assignments}, Total Punches: {total_punches}")

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    finally:
        # Cleanup
        cap.release()
        if writer is not None:
            writer.release()
            print(f"✓ Video saved to: {output_path}")

        if args.show:
            cv2.destroyAllWindows()

        # Final statistics
        print(f"\n✓ Processing complete!")
        print(f"✓ Frames processed: {frame_count}")
        print(f"✓ Final player assignments: {dict(pipeline.tracker.player_mapping)}")

        # Print punch statistics
        for track_id, player_label in pipeline.tracker.player_mapping.items():
            punch_stats = pipeline.punch_detector.get_punch_stats(track_id)
            print(f"✓ {player_label} punch stats: {punch_stats}")


if __name__ == "__main__":
    main()
