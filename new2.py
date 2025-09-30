#!/usr/bin/env python3
"""
Enhanced MMA Fighter Detection with Professional Broadcast-Style Visualization - FIXED VERSION
Features:
- Player detection with referee exclusion and shorts color analysis
- Robust punch detection using biomechanical patterns
- Professional side panels with comprehensive fighter stats
- Rolling PPM metrics and activity sparklines
- Minimal on-frame overlay with punch toast notifications
- Clean HUD design for broadcast quality
"""

import argparse
import time
from collections import deque, defaultdict
import os
import cv2
import numpy as np
from ultralytics import YOLO
import math
from scipy import signal
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PunchValidator:
    """Validates that detected patterns are actual punches"""
    
    def __init__(self):
        self.false_positive_threshold = 0.3

    def validate(self, punch_candidate, track_id, poses):
        """Multi-stage validation"""
        if punch_candidate['confidence'] < 0.1:
            return False
        if not self._validate_movement_magnitude(punch_candidate):
            return False
        if not self._validate_direction_consistency(punch_candidate):
            return False
        if not self._validate_biomechanics(punch_candidate):
            return False
        return True

    def _validate_movement_magnitude(self, candidate):
        """Check if movement magnitude is sufficient for a punch"""
        features = candidate['features']
        punch_type = candidate['type']
        hand = candidate['hand']
        
        if f'{hand}_velocity' in features and len(features[f'{hand}_velocity']) > 0:
            max_velocity = np.max(features[f'{hand}_velocity'])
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
            mean_direction = np.mean(directions, axis=0)
            
            if punch_type == 'jab':
                return abs(mean_direction[0]) > 0.3
            elif punch_type == 'hook':
                return abs(mean_direction[0]) > 0.5
            elif punch_type == 'uppercut':
                return mean_direction[1] < -0.3
            return True
        except Exception:
            return False

    def _validate_biomechanics(self, candidate):
        """Check biomechanical plausibility"""
        features = candidate['features']
        hand = candidate['hand']
        
        try:
            if f'{hand}_elbow_angle' in features:
                elbow_angles = features[f'{hand}_elbow_angle']
                if len(elbow_angles) > 0:
                    angle_change = np.max(elbow_angles) - np.min(elbow_angles)
                    return angle_change > 0.3
            return True
        except Exception:
            return False

class RobustPunchDetector:
    """Enhanced punch detector with rolling windows for PPM and activity tracking"""
    
    def __init__(self, fps=25, history_window=30):
        self.fps = fps
        self.history_window = history_window
        
        # Pose tracking with proper filtering
        self.pose_sequences = defaultdict(lambda: deque(maxlen=history_window))
        self.filtered_poses = defaultdict(lambda: deque(maxlen=history_window))
        
        # Enhanced punch counting with left/right breakdown
        self.punch_counts = defaultdict(lambda: {
            "jab": 0, "hook": 0, "uppercut": 0, "cross": 0, 
            "left": 0, "right": 0, "total": 0
        })
        self.last_punch_frame = defaultdict(int)
        self.punch_cooldown = int(fps * 0.5)
        
        # Rolling windows for PPM and timeline
        self.punch_timestamps = defaultdict(lambda: deque(maxlen=fps*60))  # Last 60s
        self.punch_types = defaultdict(lambda: deque(maxlen=fps*60))
        
        # Combo tracking
        self.last_punch_time = defaultdict(float)
        self.combo_count = defaultdict(int)
        self.combo_timeout = 1.2  # seconds
        
        # Punch models and validation
        self.punch_models = self._initialize_punch_models()
        self.fighter_baselines = defaultdict(dict)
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
                'min_velocity': 15, 'min_extension': 1.2
            },
            'cross': {
                'velocity_pattern': np.array([0, 0.2, 0.6, 1.0, 0.8, 0.4, 0.1]),
                'extension_pattern': np.array([0.3, 0.5, 0.7, 1.0, 0.9, 0.6, 0.4]),
                'min_velocity': 20, 'min_extension': 1.4
            },
            'hook': {
                'velocity_pattern': np.array([0, 0.2, 0.6, 1.0, 0.8, 0.3, 0]),
                'extension_pattern': np.array([0.3, 0.4, 0.6, 0.8, 0.9, 0.7, 0.4]),
                'min_velocity': 18, 'min_extension': 0.8
            },
            'uppercut': {
                'velocity_pattern': np.array([0, 0.1, 0.4, 0.8, 1.0, 0.5, 0.1]),
                'extension_pattern': np.array([0.2, 0.3, 0.5, 0.8, 1.0, 0.8, 0.5]),
                'min_velocity': 12, 'min_extension': 1.0
            }
        }
    
    def update_pose(self, track_id, pose_data, confidence_data, frame_idx):
        """Add pose data with proper filtering"""
        try:
            pose_array = np.array(pose_data)
            if pose_array.ndim == 1 and len(pose_array) == 34:
                pose_array = pose_array.reshape(17, 2)
            elif pose_array.ndim == 2 and pose_array.shape[0] == 17:
                pose_array = pose_array[:, :2]
            else:
                logger.warning(f"Invalid pose shape: {pose_array.shape}")
                return
                
            if confidence_data is None:
                confidence_data = np.ones(17) * 0.5
            
            filtered_pose = self._filter_pose(track_id, pose_array, confidence_data)
            
            self.pose_sequences[track_id].append({
                'pose': pose_array,
                'filtered': filtered_pose,
                'confidence': confidence_data,
                'frame': frame_idx,
                'timestamp': frame_idx / self.fps
            })
            self.filtered_poses[track_id].append(filtered_pose)
            
            if len(self.pose_sequences[track_id]) > 20:
                self._update_baseline(track_id)
                
        except Exception as e:
            logger.warning(f"Failed to update pose for track {track_id}: {e}")
    
    def _filter_pose(self, track_id, pose_array, confidence_data):
        """Apply temporal filtering with confidence weighting"""
        conf_array = np.array(confidence_data)
        if pose_array.shape != (17, 2):
            return np.zeros((17, 2))
            
        if len(self.filtered_poses[track_id]) < 1:
            return pose_array
            
        prev_filtered = self.filtered_poses[track_id][-1]
        alpha = conf_array.reshape(-1, 1)
        filtered = alpha * pose_array + (1 - alpha) * prev_filtered
        
        low_conf_mask = conf_array < 0.5
        if np.any(low_conf_mask):
            filtered[low_conf_mask] = prev_filtered[low_conf_mask]
            
        return filtered
    
    def _update_baseline(self, track_id):
        """Learn fighter's baseline movement patterns"""
        if len(self.pose_sequences[track_id]) < 20:
            return
        try:
            poses = [p['filtered'] for p in list(self.pose_sequences[track_id])[-20:]]
            left_wrist = np.array([p[self.keypoint_indices['left_wrist']] for p in poses])
            right_wrist = np.array([p[self.keypoint_indices['right_wrist']] for p in poses])
            
            left_velocities = self._calculate_velocity_sequence(left_wrist)
            right_velocities = self._calculate_velocity_sequence(right_wrist)
            
            self.fighter_baselines[track_id] = {
                'left_avg_velocity': np.mean(left_velocities) if len(left_velocities) > 0 else 0,
                'right_avg_velocity': np.mean(right_velocities) if len(right_velocities) > 0 else 0,
                'updated_frame': list(self.pose_sequences[track_id])[-1]['frame']
            }
        except Exception as e:
            logger.warning(f"Baseline update failed for track {track_id}: {e}")
    
    def detect_punches(self, track_id, current_frame):
        """Main punch detection with proper validation"""
        if len(self.pose_sequences[track_id]) < 15:
            return []
        
        if current_frame - self.last_punch_frame[track_id] < self.punch_cooldown:
            return []
        
        try:
            recent_data = list(self.pose_sequences[track_id])[-20:]
            poses = [p['filtered'] for p in recent_data]
            confidences = [p['confidence'] for p in recent_data]
            
            features = self._extract_comprehensive_features(poses, confidences)
            if not features:
                return []
            
            punch_candidates = []
            for punch_type, model in self.punch_models.items():
                score, hand = self._match_pattern_advanced(features, model, track_id)
                if score > 0.35:
                    punch_candidates.append({
                        'type': punch_type,
                        'confidence': score,
                        'hand': hand,
                        'features': features,
                        'frame': current_frame
                    })
            
            validated_punches = []
            for candidate in punch_candidates:
                if self.punch_validator.validate(candidate, track_id, poses):
                    validated_punches.append(candidate)
            
            for punch in validated_punches:
                self._register_punch(track_id, punch['type'], punch['hand'], current_frame)
            
            return validated_punches
            
        except Exception as e:
            logger.warning(f"Punch detection failed for track {track_id}: {e}")
            return []
    
    def _extract_comprehensive_features(self, poses, confidences):
        """Extract comprehensive biomechanical features"""
        if len(poses) < 10:
            return None
        try:
            valid_poses = [p for p in poses if isinstance(p, np.ndarray) and p.shape == (17, 2)]
            if len(valid_poses) < 5:
                return None
            
            features = {}
            left_wrist = np.array([p[self.keypoint_indices['left_wrist']] for p in valid_poses])
            right_wrist = np.array([p[self.keypoint_indices['right_wrist']] for p in valid_poses])
            
            features['left_velocity'] = self._calculate_velocity_sequence(left_wrist)
            features['right_velocity'] = self._calculate_velocity_sequence(right_wrist)
            features['left_extension'] = self._calculate_extension_sequence(valid_poses, 'left')
            features['right_extension'] = self._calculate_extension_sequence(valid_poses, 'right')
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
    
    def _calculate_extension_sequence(self, poses, side):
        """Calculate arm extension sequence"""
        if side == 'left':
            shoulder_idx = self.keypoint_indices['left_shoulder']
            elbow_idx = self.keypoint_indices['left_elbow']
            wrist_idx = self.keypoint_indices['left_wrist']
        else:
            shoulder_idx = self.keypoint_indices['right_shoulder']
            elbow_idx = self.keypoint_indices['right_elbow']
            wrist_idx = self.keypoint_indices['right_wrist']
        
        extensions = []
        for pose in poses:
            try:
                shoulder = pose[shoulder_idx]
                elbow = pose[elbow_idx]
                wrist = pose[wrist_idx]
                
                shoulder_wrist_dist = np.linalg.norm(shoulder - wrist)
                shoulder_elbow_dist = np.linalg.norm(shoulder - elbow)
                extension = shoulder_wrist_dist / shoulder_elbow_dist if shoulder_elbow_dist > 0 else 0
                extensions.append(extension)
            except Exception:
                extensions.append(0)
        return np.array(extensions)
    
    def _analyze_movement_direction(self, positions):
        """Analyze movement direction pattern"""
        if len(positions) < 3:
            return np.array([])
        directions = []
        for i in range(2, len(positions)):
            try:
                movement = positions[i] - positions[i-2]
                direction = movement / np.linalg.norm(movement) if np.linalg.norm(movement) > 0 else np.array([0, 0])
                directions.append(direction)
            except Exception:
                directions.append(np.array([0, 0]))
        return np.array(directions)
    
    def _match_pattern_advanced(self, features, model, track_id):
        """Advanced pattern matching using correlation"""
        scores = []
        best_hand = 'unknown'
        
        for hand in ['left', 'right']:
            hand_scores = []
            
            if f'{hand}_velocity' in features and len(features[f'{hand}_velocity']) > 0:
                velocity_norm = self._normalize_sequence(features[f'{hand}_velocity'])
                velocity_score = self._dtw_similarity(velocity_norm, model['velocity_pattern'])
                hand_scores.append(velocity_score * 0.4)
            
            if f'{hand}_extension' in features and len(features[f'{hand}_extension']) > 0:
                extension_norm = self._normalize_sequence(features[f'{hand}_extension'])
                extension_score = self._dtw_similarity(extension_norm, model['extension_pattern'])
                hand_scores.append(extension_score * 0.3)
            
            if f'{hand}_velocity' in features:
                max_velocity = np.max(features[f'{hand}_velocity']) if len(features[f'{hand}_velocity']) > 0 else 0
                if max_velocity > model['min_velocity']:
                    hand_scores.append(0.2)
            
            hand_total = sum(hand_scores) if hand_scores else 0
            scores.append((hand_total, hand))
        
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
        return np.zeros_like(sequence)
    
    def _dtw_similarity(self, seq1, seq2):
        """Dynamic Time Warping similarity (simplified)"""
        if len(seq1) == 0 or len(seq2) == 0:
            return 0.0
        try:
            target_len = min(max(len(seq1), len(seq2)), 20)
            if len(seq1) != target_len:
                seq1 = signal.resample(seq1, target_len)
            if len(seq2) != target_len:
                seq2 = signal.resample(seq2, target_len)
            
            correlation = np.corrcoef(seq1, seq2)[0, 1]
            return max(0, correlation) if not np.isnan(correlation) else 0
        except Exception:
            return 0.0
    
    def _register_punch(self, track_id, punch_type, hand, frame_idx):
        """Register a confirmed punch with left/right tracking"""
        current_time = frame_idx / self.fps
        
        self.last_punch_frame[track_id] = frame_idx
        self.punch_counts[track_id][punch_type.lower()] += 1
        self.punch_counts[track_id][hand.lower()] += 1
        self.punch_counts[track_id]["total"] += 1
        
        # Update rolling windows
        self.punch_timestamps[track_id].append(current_time)
        self.punch_types[track_id].append(punch_type)
        
        # Update combo tracking
        if current_time - self.last_punch_time[track_id] < self.combo_timeout:
            self.combo_count[track_id] += 1
        else:
            self.combo_count[track_id] = 1
        self.last_punch_time[track_id] = current_time
    
    def get_punch_stats(self, track_id):
        """Get comprehensive punch statistics - FIXED VERSION"""
        base_stats = dict(self.punch_counts[track_id])
        
        # Get timestamps for calculations
        timestamps = list(self.punch_timestamps[track_id])
        
        if not timestamps:
            base_stats.update({
                'ppm_10s': 0.0,
                'ppm_overall': 0.0,
                'combo_count': 0,
                'last_punch_time': 0
            })
            return base_stats
        
        # Use most recent timestamp as reference
        current_time = max(timestamps) if timestamps else 0
        
        # 10s window PPM
        recent_10s = [t for t in timestamps if current_time - t <= 10]
        ppm_10s = len(recent_10s) * 6.0  # Convert to per minute
        
        # Overall PPM - more conservative calculation
        if len(timestamps) > 1:
            total_time_span = max(timestamps) - min(timestamps)
            if total_time_span > 0:
                ppm_overall = len(timestamps) * 60.0 / total_time_span
            else:
                ppm_overall = 0.0
        else:
            ppm_overall = 0.0
        
        base_stats.update({
            'ppm_10s': round(max(0, ppm_10s), 1),
            'ppm_overall': round(max(0, ppm_overall), 1),
            'combo_count': max(0, self.combo_count[track_id]),
            'last_punch_time': max(0, self.last_punch_time.get(track_id, 0))
        })
        
        return base_stats
    
    def get_combo_count(self, track_id):
        """Get current combo count"""
        return self.combo_count.get(track_id, 0)
    
    def cleanup_history(self, active_track_ids):
        """Remove history for inactive tracks"""
        all_keys = set(self.pose_sequences.keys()) | set(self.punch_counts.keys())
        inactive_tracks = all_keys - set(active_track_ids)
        
        for track_id in inactive_tracks:
            for attr in ['pose_sequences', 'filtered_poses', 'punch_counts', 
                        'last_punch_frame', 'fighter_baselines', 'punch_timestamps', 
                        'punch_types', 'last_punch_time', 'combo_count']:
                if hasattr(self, attr) and track_id in getattr(self, attr):
                    del getattr(self, attr)[track_id]

class MMAFighterDetector:
    """Handles fighter detection and validation logic"""
    
    def __init__(self, conf_thresh=0.5, kp_conf_thresh=0.5, required_ratio=0.5):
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

class GloveDetector:
    """Detects gloves based on hand region color analysis."""
    def __init__(self):
        self.glove_history = {}  # track_id -> glove detection history

    def detect_gloves(self, frame, kpt_xy, kpt_conf, box_xyxy):
        try:
            conf = np.array(kpt_conf).reshape(-1)
            pts = np.array(kpt_xy)
            has_gloves = False
            for wrist_idx in [9, 10]:  # left and right wrist
                if wrist_idx < len(conf) and conf[wrist_idx] > 0.5 and wrist_idx < len(pts):
                    wrist_x, wrist_y = int(pts[wrist_idx][0]), int(pts[wrist_idx][1])
                    hand_size = 40
                    x1 = max(0, wrist_x - hand_size)
                    y1 = max(0, wrist_y - hand_size)
                    x2 = min(frame.shape[1], wrist_x + hand_size)
                    y2 = min(frame.shape[0], wrist_y + hand_size)
                    if x2 > x1 and y2 > y1:
                        hand_region = frame[y1:y2, x1:x2]
                        if self._analyze_hand_region(hand_region):
                            has_gloves = True
                            break
            return has_gloves
        except Exception as e:
            logger.warning(f"Glove detection error: {e}")
            return False

    def _analyze_hand_region(self, hand_region):
        try:
            if hand_region.size == 0:
                return False
            hsv = cv2.cvtColor(hand_region, cv2.COLOR_BGR2HSV)
            red_lower1 = np.array([0, 50, 50])
            red_upper1 = np.array([10, 255, 255])
            red_lower2 = np.array([170, 50, 50])
            red_upper2 = np.array([180, 255, 255])
            blue_lower = np.array([100, 50, 50])
            blue_upper = np.array([130, 255, 255])
            black_lower = np.array([0, 0, 0])
            black_upper = np.array([180, 255, 50])
            white_lower = np.array([0, 0, 200])
            white_upper = np.array([180, 30, 255])
            masks = [
                cv2.inRange(hsv, red_lower1, red_upper1),
                cv2.inRange(hsv, red_lower2, red_upper2),
                cv2.inRange(hsv, blue_lower, blue_upper),
                cv2.inRange(hsv, black_lower, black_upper),
                cv2.inRange(hsv, white_lower, white_upper)
            ]
            glove_mask = np.zeros_like(masks[0])
            for m in masks:
                glove_mask = cv2.bitwise_or(glove_mask, m)
            glove_pixels = np.sum(glove_mask > 0)
            total_pixels = glove_mask.size
            if total_pixels == 0:
                return False
            glove_percentage = glove_pixels / total_pixels
            return glove_percentage > 0.30
        except Exception as e:
            logger.warning(f"Hand region analysis error: {e}")
            return False

    def update_glove_history(self, track_id, has_gloves):
        if track_id not in self.glove_history:
            self.glove_history[track_id] = []
        self.glove_history[track_id].append(has_gloves)
        if len(self.glove_history[track_id]) > 30:
            self.glove_history[track_id].pop(0)

    def is_consistent_glove_wearer(self, track_id):
        if track_id not in self.glove_history:
            return False
        window = self.glove_history[track_id]
        return sum(window) / len(window) >= 0.5 if len(window) >= 5 else False

class MMAFighterDetector:
    """Validates MMA-specific pose detection (unchanged from original)."""
    def __init__(self, conf_thresh=0.5, kp_conf_thresh=0.5, required_ratio=0.5):
        self.conf_thresh = conf_thresh
        self.kp_conf_thresh = kp_conf_thresh
        self.required_ratio = required_ratio
        self.NOSE = 0
        self.LEFT_SHOULDER = 5
        self.RIGHT_SHOULDER = 6
        self.LEFT_ELBOW = 7
        self.RIGHT_ELBOW = 8
        self.LEFT_WRIST = 9
        self.RIGHT_WRIST = 10
        self.LEFT_HIP = 11
        self.RIGHT_HIP = 12
        self.LEFT_KNEE = 13
        self.RIGHT_KNEE = 14
        self.LEFT_ANKLE = 15
        self.RIGHT_ANKLE = 16
        self.UPPER_BODY = [5, 6, 7, 8, 9, 10, 0]
        self.LOWER_BODY = [11, 12, 13, 14, 15, 16]
        self.CORE = [5, 6, 11, 12]

    def compute_visibility_ratio(self, kpt_conf):
        conf = np.array(kpt_conf).reshape(-1)
        valid = (conf >= self.kp_conf_thresh).sum()
        total = conf.size if conf.size > 0 else 1
        return valid / total

    def body_core_visible(self, kpt_conf):
        conf = np.array(kpt_conf).reshape(-1)
        core_confs = conf[self.CORE]
        return (core_confs >= self.kp_conf_thresh).sum() >= 3

    def is_valid_fighter(self, kpt_xy, kpt_conf, box_xyxy, frame_w, frame_h, roi_polygon=None):
        vis_ratio = self.compute_visibility_ratio(kpt_conf)
        if vis_ratio < self.required_ratio:
            return False, vis_ratio, "low_keypoint_ratio"
        if not self.body_core_visible(kpt_conf):
            return False, vis_ratio, "core_not_visible"
        # ROI and other advanced checks can go here
        conf = np.array(kpt_conf).reshape(-1)
        upper_ok = (conf[self.UPPER_BODY] >= self.kp_conf_thresh).sum() >= 3
        lower_ok = (conf[self.LOWER_BODY] >= self.kp_conf_thresh).sum() >= 2
        if not (upper_ok and lower_ok):
            return False, vis_ratio, "incomplete_body"
        return True, vis_ratio, "valid_fighter"

class FighterTracker:
    """Tracks consistent glove-wearers, assigns Player 1 and 2."""
    def __init__(self, min_detection_seconds=0.5, fps=25):
        self.min_detection_seconds = min_detection_seconds
        self.fps = fps
        self.track_info = {}
        self.player_mapping = {}
        self.assigned_players = set()
        self.max_missed_frames = int(fps * 3)

    def update_track(self, track_id, current_frame, is_valid_fighter, has_gloves):
        if track_id not in self.track_info:
            self.track_info[track_id] = {
                "first_frame": current_frame,
                "last_frame": current_frame,
                "eligible": False,
                "valid_count": 0,
                "activity_score": 0,
                "has_gloves": has_gloves,
            }
        info = self.track_info[track_id]
        info["last_frame"] = current_frame
        info["has_gloves"] = has_gloves
        if is_valid_fighter:
            info["valid_count"] += 1
            info["activity_score"] += 1
        elapsed_seconds = (current_frame - info["first_frame"]) / max(self.fps, 1)
        if not info["eligible"] and elapsed_seconds >= self.min_detection_seconds:
            if info["valid_count"] >= 10 and has_gloves:
                info["eligible"] = True

    def assign_player_labels(self):
        eligible_tracks = [
            (track_id, info)
            for track_id, info in self.track_info.items()
            if info["eligible"] and info["has_gloves"]
        ]
        eligible_tracks.sort(key=lambda x: x[1]["activity_score"], reverse=True)
        current_assigned = set(self.player_mapping.keys())
        active_tracks = set([t[0] for t in eligible_tracks[:2]])
        for track_id in current_assigned - active_tracks:
            if track_id in self.player_mapping:
                player_label = self.player_mapping[track_id]
                del self.player_mapping[track_id]
                self.assigned_players.discard(player_label)
        for i, (track_id, info) in enumerate(eligible_tracks[:2]):
            if track_id not in self.player_mapping:
                if "Player 1" not in self.assigned_players:
                    self.player_mapping[track_id] = "Player 1"
                    self.assigned_players.add("Player 1")
                elif "Player 2" not in self.assigned_players:
                    self.player_mapping[track_id] = "Player 2"
                    self.assigned_players.add("Player 2")

    def get_player_label(self, track_id):
        return self.player_mapping.get(track_id, None)

    def is_eligible_fighter(self, track_id):
        info = self.track_info.get(track_id, {})
        return info.get("eligible", False) and info.get("has_gloves", False)

    def cleanup_stale_tracks(self, current_frame):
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
            
class ROIManager:
    """Manages ring/cage region of interest"""
    
    def __init__(self):
        self.roi_polygon = None
        self.roi_set = False

    def auto_detect_roi(self, frame):
        """Auto-detect ring/cage area (simple version)"""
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

class ProfessionalVisualizer:
    """Professional broadcast-style visualizer with side panels - FIXED VERSION"""
    
    def __init__(self):
        # Professional color scheme
        self.professional_colors = {
            "text_primary": (255, 255, 255),
            "text_secondary": (200, 200, 200), 
            "panel_bg": (0, 0, 0, 180),
            "accent_blue": (255, 165, 0),
            "accent_red": (0, 69, 255),
            "success": (0, 255, 0),
            "warning": (0, 165, 255)
        }
        
        # Strike type colors
        self.strike_config = {
            'jab': {'color': (0, 255, 255), 'letter': 'J'},
            'cross': {'color': (255, 0, 255), 'letter': 'C'},
            'hook': {'color': (0, 255, 0), 'letter': 'H'},
            'uppercut': {'color': (255, 165, 0), 'letter': 'U'},
            'left': {'color': (255, 100, 100), 'letter': 'L'},
            'right': {'color': (100, 100, 255), 'letter': 'R'}
        }
        
        # Punch toast tracking
        self.punch_toasts = {}
        self.activity_buffers = defaultdict(lambda: deque(maxlen=150))
        
    def draw_professional_panel(self, frame, x, y, width, height, title):
        """Draw a professional rounded panel with shadow"""
        # Draw shadow
        shadow_offset = 3
        cv2.rectangle(frame, 
                     (x + shadow_offset, y + shadow_offset), 
                     (x + width + shadow_offset, y + height + shadow_offset),
                     (0, 0, 0), -1)
        
        # Draw main panel
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + width, y + height), 
                     self.professional_colors["panel_bg"][:3], -1)
        
        # Apply transparency
        alpha = 0.7
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # Draw title bar
        title_height = 35
        cv2.rectangle(frame, (x, y), (x + width, y + title_height),
                     self.professional_colors["accent_blue"], -1)
        
        # Title text
        cv2.putText(frame, title, (x + 15, y + 25),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        return y + title_height + 10
    
    def draw_professional_stats_panel(self, frame, track_id, player_label, punch_stats, x, y):
        """Draw comprehensive fighter statistics panel"""
        panel_width = 320  # Increased width for full text
        panel_height = 220
        # Draw panel background
        content_y = self.draw_professional_panel(frame, x, y, panel_width, panel_height, player_label)
        # Fighter stats section
        stats_y = content_y
        line_height = 18
        # Total punches (prominent)
        total_text = f"Total: {punch_stats.get('total', 0)}"
        cv2.putText(frame, total_text, (x + 15, stats_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.professional_colors["text_primary"], 2)
        stats_y += line_height + 5
        # PPM metrics
        ppm_10s = punch_stats.get('ppm_10s', 0.0)
        ppm_overall = punch_stats.get('ppm_overall', 0.0)
        ppm_text = f"PPM: {ppm_10s} (10s) | {ppm_overall} (overall)"
        cv2.putText(frame, ppm_text, (x + 15, stats_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.professional_colors["text_secondary"], 1)
        stats_y += line_height
        # Combo count
        combo_count = punch_stats.get('combo_count', 0)
        if combo_count > 1:
            combo_text = f"Combo: {combo_count}x"
            cv2.putText(frame, combo_text, (x + 15, stats_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.strike_config['jab']['color'], 2)
            stats_y += line_height
        # Punch type breakdown with rectangles instead of circles
        stats_y += 10
        punch_types = [
            ('jab', 'JAB'), ('cross', 'CROSS'), ('hook', 'HOOK'),
            ('uppercut', 'UPPERCUT'), ('left', 'LEFT'), ('right', 'RIGHT')
        ]
        # Use 2 rows with 3 columns for better spacing
        row_height = 22
        col_width = 95  # Increased for full text
        for i, (punch_type, label) in enumerate(punch_types):
            count = punch_stats.get(punch_type, 0)
            color = self.strike_config.get(punch_type, {}).get('color', (255, 255, 255))
            row = i // 3
            col = i % 3
            badge_x = x + 15 + (col * col_width)
            badge_y = stats_y + (row * row_height)
            # Draw colored rectangle badge instead of circle
            badge_width = 55  # Width for full text
            badge_height = 16
            # Background rectangle
            cv2.rectangle(frame, (badge_x, badge_y - badge_height + 2),
                        (badge_x + badge_width, badge_y + 2), color, -1)
            # Text label (centered in rectangle)
            text_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)[0]
            text_x = badge_x + (badge_width - text_size[0]) // 2
            text_y = badge_y - 2
            cv2.putText(frame, label, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
            # Count text (to the right of rectangle)
            cv2.putText(frame, f"{count:2d}", (badge_x + badge_width + 5, badge_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        # Activity sparkline (adjust position for new layout)
        sparkline_y = stats_y + 55
        self.draw_activity_sparkline(frame, track_id, punch_stats,
                                x + 15, sparkline_y, panel_width - 30, 25)
        # Last punch info
        last_punch_time = punch_stats.get('last_punch_time', 0)
        if last_punch_time > 0:
            time_ago = time.time() - last_punch_time
            if time_ago < 10:
                last_text = f"Last: {time_ago:.1f}s ago"
                cv2.putText(frame, last_text, (x + 15, sparkline_y + 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, self.professional_colors["text_secondary"], 1)
    
    def draw_activity_sparkline(self, frame, track_id, punch_stats, x, y, width, height):
        """Draw activity sparkline showing recent punch activity - COMPLETELY FIXED VERSION"""
        # Always draw background first
        cv2.rectangle(frame, (x, y), (x + width, y + height), (40, 40, 40), 1)
        
        try:
            timeline_data = list(self.activity_buffers[track_id])
            
            # Handle empty or insufficient data
            if len(timeline_data) < 2:
                cv2.putText(frame, "No Activity", (x + 5, y + height//2 + 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (100, 100, 100), 1)
                return
            
            # Calculate max value safely
            max_val = max(timeline_data) if timeline_data else 0
            
            # Handle zero or negative max values
            if max_val <= 0:
                # Draw flat baseline
                baseline_y = y + height - 3
                cv2.line(frame, (x + 2, baseline_y), (x + width - 2, baseline_y), (80, 80, 80), 1)
                cv2.putText(frame, "0", (x + 2, y + height - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1)
                return
            
            # Calculate points for line graph with safe bounds
            points = []
            for i, value in enumerate(timeline_data):
                # Safe x calculation
                if len(timeline_data) > 1:
                    plot_x = x + 2 + int((i / (len(timeline_data) - 1)) * (width - 4))
                else:
                    plot_x = x + width // 2
                
                # Safe y calculation with clamping
                try:
                    normalized_value = min(max(value / max_val, 0.0), 1.0)  # Clamp to [0,1]
                    plot_y = y + height - 3 - int(normalized_value * (height - 6))
                    plot_y = max(y + 1, min(plot_y, y + height - 1))  # Ensure within bounds
                    points.append((plot_x, plot_y))
                except (ZeroDivisionError, ValueError):
                    # Fallback to baseline
                    plot_y = y + height - 3
                    points.append((plot_x, plot_y))
            
            # Draw sparkline safely
            if len(points) > 1:
                for i in range(len(points) - 1):
                    try:
                        cv2.line(frame, points[i], points[i + 1], (0, 255, 255), 1)
                    except Exception:
                        pass  # Skip problematic line segments
            
            # Draw points for better visibility
            for point in points:
                try:
                    cv2.circle(frame, point, 1, (0, 255, 255), -1)
                except Exception:
                    pass  # Skip problematic points
            
            # Add max value label safely
            try:
                cv2.putText(frame, f"{int(max_val)}", (x + width - 25, y + 12), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (150, 150, 150), 1)
            except Exception:
                pass  # Skip if text rendering fails
                
        except Exception as e:
            # Complete fallback - draw error message
            cv2.putText(frame, "Error", (x + 5, y + height//2 + 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
    
    def draw_minimal_detection(self, frame, box_xyxy, kpt_xy, kpt_conf, player_label, 
                             punch_stats=None, combo_count=0):
        """Draw minimal on-frame detection with clean styling"""
        x1, y1, x2, y2 = map(int, box_xyxy)
        
        # Choose player color
        if player_label == "Player 1":
            color = self.professional_colors["accent_blue"]
        elif player_label == "Player 2":  
            color = self.professional_colors["accent_red"]
        else:
            color = self.professional_colors["warning"]
        
        # Thin bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Minimal label
        label_text = player_label if player_label else "Fighter"
        cv2.putText(frame, label_text, (x1, y1 - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # Draw punch toast if active
        self.draw_punch_toast(frame, x1, y1, x2, y2, player_label)
        
        # Draw keypoints (minimal, high confidence only)
        self.draw_minimal_keypoints(frame, kpt_xy, kpt_conf, color)
    
    def draw_minimal_keypoints(self, frame, kpt_xy, kpt_conf, color, conf_thresh=0.7):
        """Draw minimal keypoints for clean visualization"""
        conf = np.array(kpt_conf).reshape(-1)
        pts = np.array(kpt_xy)
        
        # Key joints only (reduce clutter)
        key_joints = [5, 6, 7, 8, 9, 10]  # Shoulders, elbows, wrists
        
        for i in key_joints:
            if i < len(conf) and i < len(pts) and conf[i] >= conf_thresh:
                px, py = int(pts[i][0]), int(pts[i][1])
                cv2.circle(frame, (px, py), 2, color, -1)
        
        # Minimal skeleton (arms only)
        connections = [(5, 7), (7, 9), (6, 8), (8, 10)]  # Arm connections
        for start_idx, end_idx in connections:
            if (start_idx < len(conf) and end_idx < len(conf) and 
                conf[start_idx] >= conf_thresh and conf[end_idx] >= conf_thresh):
                start_point = (int(pts[start_idx][0]), int(pts[start_idx][1]))
                end_point = (int(pts[end_idx][0]), int(pts[end_idx][1]))
                cv2.line(frame, start_point, end_point, color, 1)
    
    def update_punch_toast(self, track_id, punch_type, hand):
        """Update punch toast notification"""
        self.punch_toasts[track_id] = {
            'type': punch_type,
            'hand': hand,
            'end_time': time.time() + 0.7
        }
    
    def draw_punch_toast(self, frame, x1, y1, x2, y2, player_label):
        """Draw short-lived punch notification badge"""
        if player_label not in self.punch_toasts:
            return
        
        toast = self.punch_toasts[player_label]
        if time.time() > toast['end_time']:
            del self.punch_toasts[player_label]
            return
        
        punch_type = toast['type']
        hand = toast['hand']
        config = self.strike_config.get(punch_type, {'color': (255, 255, 255), 'letter': '?'})
        
        # Draw toast badge at top of bbox
        badge_x = x1 + 10
        badge_y = y1 - 25
        badge_size = 20
        
        # Background circle
        cv2.circle(frame, (badge_x + badge_size//2, badge_y + badge_size//2), 
                  badge_size//2, config['color'], -1)
        
        # Letter
        cv2.putText(frame, config['letter'], (badge_x + 5, badge_y + 15),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        # Hand indicator (small L/R)
        hand_color = self.strike_config['left']['color'] if hand == 'left' else self.strike_config['right']['color']
        cv2.putText(frame, hand[0].upper(), (badge_x + badge_size + 5, badge_y + 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, hand_color, 1)
    
    def draw_professional_hud(self, frame, frame_count, total_frames, fps, fighter_count):
        """Draw top HUD bar with essential info"""
        hud_height = 50
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], hud_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Progress bar
        if total_frames > 0:
            progress = frame_count / total_frames
            bar_width = 300
            bar_x = frame.shape[1] - bar_width - 20
            cv2.rectangle(frame, (bar_x, 15), (bar_x + bar_width, 35), (100, 100, 100), 1)
            cv2.rectangle(frame, (bar_x, 15), (bar_x + int(bar_width * progress), 35), 
                         self.professional_colors["accent_blue"], -1)
        
        # Stats text
        hud_text = f"FPS: {fps:.1f} | Frame: {frame_count:,}/{total_frames:,} | Fighters: {fighter_count}"
        cv2.putText(frame, hud_text, (20, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.professional_colors["text_primary"], 2)
    
    def update_activity_buffer(self, track_id, punch_count):
        """Update activity buffer for sparklines"""
        # Ensure punch_count is non-negative
        safe_punch_count = max(0, punch_count)
        self.activity_buffers[track_id].append(safe_punch_count)

class MMAFighterPipeline:
    """Main pipeline coordinator with professional visualization"""
    
    def __init__(self, model_path='yolo11n-pose.pt', conf_thresh=0.5):
        self.detector = MMAFighterDetector(conf_thresh=conf_thresh)
        self.attire_analyzer = GloveDetector()
        self.tracker = FighterTracker()
        self.roi_manager = ROIManager()
        self.visualizer = ProfessionalVisualizer()
        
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
                classes=[0],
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
                
                if len(track_ids) == 0:
                    track_ids = list(range(len(boxes_xyxy)))
                
                # Process each detection
                for i in range(min(len(boxes_xyxy), len(kpt_xy), len(kpt_conf), len(track_ids))):
                    track_id = int(track_ids[i])
                    active_track_ids.append(track_id)
                    
                    box = boxes_xyxy[i]
                    kxy = kpt_xy[i]
                    kcf = kpt_conf[i]
                    
                    # Extract color first
                    color_sig = self.attire_analyzer.extract_shorts_color(frame, kxy, kcf, box)
                    
                    # Check for referee FIRST
                    is_clothed = self.attire_analyzer.detect_clothing_coverage(frame, kxy, kcf, box)
                    
                    if is_clothed:
                        is_valid = False
                        vis_ratio = 0.0
                        reason = "referee_detected"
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
                    # Update punch toast for visualization
                    for punch in punches:
                        self.visualizer.update_punch_toast(track_id, punch['type'], punch['hand'])
        
        # Assign player labels
        self.tracker.assign_player_labels()
        
        # Cleanup stale tracks
        self.tracker.cleanup_stale_tracks(frame_count)
        self.punch_detector.cleanup_history(active_track_ids)
        
        return detections, punch_detections

    def draw_frame(self, frame, detections, punch_detections, frame_count, total_frames):
        """Draw frame with professional visualization"""
        vis_frame = frame.copy()
        
        # Calculate FPS
        current_time = time.time()
        if self.last_time:
            frame_fps = 1.0 / (current_time - self.last_time + 1e-6)
            self.fps_history.append(frame_fps)
        self.last_time = current_time
        
        avg_fps = np.mean(self.fps_history) if self.fps_history else 0
        fighter_count = 0
        
        # Draw ROI
        if self.roi_manager.get_roi() is not None:
            cv2.polylines(vis_frame, [self.roi_manager.get_roi()], True, (255, 255, 0), 2)
        
        # Track player positions for side panels
        player_panels = {}
        
        # Draw detections
        for det in detections:
            track_id = det['track_id']
            box = det['box']
            kxy, kcf = det['keypoints']
            is_valid = det['is_valid']
            is_clothed = det['is_clothed']
            
            player_label = self.tracker.get_player_label(track_id)
            
            if player_label and is_valid:
                # This is an active fighter
                fighter_count += 1
                color = self.visualizer.professional_colors["accent_blue"] if player_label == "Player 1" else self.visualizer.professional_colors["accent_red"]
                
                # Draw minimal detection
                self.visualizer.draw_minimal_detection(vis_frame, box, kxy, kcf, player_label)
                
                # Store for side panel
                punch_stats = self.punch_detector.get_punch_stats(track_id)
                self.visualizer.update_activity_buffer(track_id, punch_stats.get('total', 0))
                player_panels[player_label] = (track_id, punch_stats)
                
            else:
                # Draw other detections (referees, invalid, etc.)
                x1, y1, x2, y2 = map(int, box)
                if is_clothed:
                    color = (0, 0, 255)  # Red for referee
                    label = "Referee"
                else:
                    color = (128, 128, 128)  # Gray for invalid
                    label = "Invalid"
                
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, 1)
                cv2.putText(vis_frame, label, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Draw side panels for active players
        if "Player 1" in player_panels:
            track_id, punch_stats = player_panels["Player 1"]
            self.visualizer.draw_professional_stats_panel(vis_frame, track_id, "Player 1", punch_stats, 20, 100)
        
        if "Player 2" in player_panels:
            track_id, punch_stats = player_panels["Player 2"]
            panel_x = vis_frame.shape[1] - 300
            self.visualizer.draw_professional_stats_panel(vis_frame, track_id, "Player 2", punch_stats, panel_x, 100)
        
        # Draw professional HUD
        self.visualizer.draw_professional_hud(vis_frame, frame_count, total_frames, avg_fps, fighter_count)
        
        return vis_frame

def setup_video_writer(output_dir, W, H, fps=25):
    """Setup video writer with codec fallbacks"""
    codecs_to_try = [
        ('mp4v', 'mma_fighters_professional.mp4'),
        ('XVID', 'mma_fighters_professional.avi'),
        ('MJPG', 'mma_fighters_professional.avi')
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
    parser = argparse.ArgumentParser(description="Professional MMA Fighter Detection with Enhanced Visualization")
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
    print("Starting Professional MMA Fighter Detection...")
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
                cv2.imshow("Professional MMA Fighter Analysis", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):
                    break
            
            # Progress update
            if frame_count % 100 == 0:
                active_fighters = sum(1 for d in detections if pipeline.tracker.is_eligible_fighter(d['track_id']))
                player_assignments = len(pipeline.tracker.player_mapping)
                total_punches = sum(pipeline.punch_detector.get_punch_stats(tid)['total']
                                  for tid in pipeline.tracker.player_mapping.keys())
                print(f"Frame {frame_count}/{total_frames} - Active: {active_fighters}, Players: {player_assignments}, Punches: {total_punches}")
    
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
            print(f"✓ {player_label} Final Stats: {punch_stats}")

if __name__ == "__main__":
    main()
	