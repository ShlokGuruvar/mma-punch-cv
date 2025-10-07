from collections import defaultdict, deque
import logging
import numpy as np
from scipy import signal

#modules
from punchValidator import PunchValidator

logger = logging.getLogger(__name__)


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
                if score > 0.45:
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
        
        # for track_id in inactive_tracks:
        #     for attr in ['pose_sequences', 'filtered_poses', 'punch_counts', 
        #                 'last_punch_frame', 'fighter_baselines', 'punch_timestamps', 
        #                 'punch_types', 'last_punch_time', 'combo_count']:
        #         if hasattr(self, attr) and track_id in getattr(self, attr):
        #             del getattr(self, attr)[track_id]
