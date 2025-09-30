#!/usr/bin/env python3

"""
Enhanced MMA Fighter Detector using Phase 1 Pipeline Techniques

- Confidence-aware pose validation with smoothing integration
- ROI-based spatial filtering with geometric constraints  
- Temporal consistency using tracking history
- Biomechanical plausibility checks for fighting stances
- Multi-criteria scoring with weighted validation
"""

import numpy as np
import cv2
from collections import defaultdict, deque
import logging

logger = logging.getLogger(__name__)

class MMAFighterDetector:
    """
    Advanced MMA Fighter validation using Phase 1 pipeline techniques:
    - Leverages confidence-aware smoothed keypoints from Phase 1
    - Uses tracking history for temporal consistency
    - Applies biomechanical constraints for fighting poses
    - Integrates spatial ROI validation with pose geometry
    """

    def __init__(self, 
                 conf_thresh=0.5,  # Match original default
                 kp_conf_thresh=0.5,  # Match original parameter name
                 required_ratio=0.5,  # Match original parameter name
                 temporal_window=10,  # Additional parameter
                 roi_margin=0.1,  # Additional parameter
                 stance_validation=True):  # Additional parameter

        self.conf_thresh = conf_thresh
        self.kp_conf_thresh = kp_conf_thresh  # Keep original parameter name
        self.required_ratio = required_ratio  # Keep original parameter name
        self.temporal_window = temporal_window
        self.roi_margin = roi_margin
        self.stance_validation = stance_validation

        # COCO keypoint indices (match original format)
        self.NOSE = 0; self.LEFT_EYE = 1; self.RIGHT_EYE = 2
        self.LEFT_SHOULDER = 5; self.RIGHT_SHOULDER = 6
        self.LEFT_ELBOW = 7; self.RIGHT_ELBOW = 8
        self.LEFT_WRIST = 9; self.RIGHT_WRIST = 10
        self.LEFT_HIP = 11; self.RIGHT_HIP = 12
        self.LEFT_KNEE = 13; self.RIGHT_KNEE = 14
        self.LEFT_ANKLE = 15; self.RIGHT_ANKLE = 16

        # Keep original body region definitions
        self.UPPER_BODY = [self.LEFT_SHOULDER, self.RIGHT_SHOULDER,
                          self.LEFT_ELBOW, self.RIGHT_ELBOW,
                          self.LEFT_WRIST, self.RIGHT_WRIST]

        self.LOWER_BODY = [self.LEFT_HIP, self.RIGHT_HIP,
                          self.LEFT_KNEE, self.RIGHT_KNEE,
                          self.LEFT_ANKLE, self.RIGHT_ANKLE]

        self.CORE = [self.LEFT_SHOULDER, self.RIGHT_SHOULDER,
                    self.LEFT_HIP, self.RIGHT_HIP]

        # Additional enhanced features
        self.keypoints = {
            'nose': 0, 'left_eye': 1, 'right_eye': 2, 'left_ear': 3, 'right_ear': 4,
            'left_shoulder': 5, 'right_shoulder': 6, 'left_elbow': 7, 'right_elbow': 8,
            'left_wrist': 9, 'right_wrist': 10, 'left_hip': 11, 'right_hip': 12,
            'left_knee': 13, 'right_knee': 14, 'left_ankle': 15, 'right_ankle': 16
        }

        # Define body regions for enhanced validation
        self.body_regions = {
            'head': [0, 1, 2, 3, 4],
            'upper_body': [5, 6, 7, 8, 9, 10],
            'lower_body': [11, 12, 13, 14, 15, 16],
            'core': [5, 6, 11, 12],
            'arms': [7, 8, 9, 10],
            'legs': [13, 14, 15, 16]
        }

        # Fighting stance constraints
        self.stance_constraints = {
            'min_shoulder_width': 0.15,
            'max_shoulder_width': 0.8,
            'min_hip_width': 0.1,
            'max_aspect_ratio': 4.0,
            'min_aspect_ratio': 1.2,
            'wrist_shoulder_ratio': 2.0,
            'stance_symmetry_thresh': 0.3
        }

        # Track validation history for temporal consistency
        self.track_history = defaultdict(lambda: deque(maxlen=temporal_window))
        self.validation_scores = defaultdict(lambda: deque(maxlen=temporal_window))

        logger.info("Enhanced MMA Fighter Detector initialized")

    def compute_visibility_ratio(self, keyPointConfidence):
        """Compute ratio of visible keypoints (keep original method)"""
        conf = np.array(keyPointConfidence).reshape(-1)
        valid = (conf >= self.kp_conf_thresh).sum()
        total = conf.size if conf.size > 0 else 1
        return valid / total

    def body_core_visible(self, keyPointConfidence):
        """Check if core body parts are visible (keep original method)"""
        conf = np.array(keyPointConfidence).reshape(-1)
        core_confs = conf[self.CORE]
        return (core_confs >= self.kp_conf_thresh).sum() >= 3

    def is_valid_fighter(self, kpt_xy, keyPointConfidence, box_xyxy, frame_w, frame_h, roi_polygon=None):
        """
        Enhanced fighter validation with MMA-specific checks

        EXACT SAME INTERFACE AS ORIGINAL:
        Args:
            kpt_xy: Keypoint coordinates
            keyPointConfidence: Keypoint confidence scores
            box_xyxy: Bounding box [x1, y1, x2, y2]
            frame_w: Frame width
            frame_h: Frame height
            roi_polygon: Ring/cage boundary polygon (optional)

        Returns:
            (is_valid, confidence, reason_string)
        """

        if kpt_xy is None or keyPointConfidence is None:
            return False, 0.0, "no_pose_data"

        # Convert parameters to internal format
        smoothed_keypoints = np.array(kpt_xy)
        keypoint_scores = np.array(keyPointConfidence)
        bbox = np.array(box_xyxy)
        frame_shape = (frame_h, frame_w)

        # Use a dummy track_id for internal processing (FIXED - make hashable)
        try:
            bbox_tuple = tuple(float(x) for x in box_xyxy)  # Convert to tuple of floats
            track_id = abs(hash(bbox_tuple)) % 10000  # Generate consistent track_id from bbox tuple
        except:
            # Fallback if hashing fails
            track_id = int((box_xyxy[0] * 1000 + box_xyxy[1]) % 10000)

        # Multi-stage validation with weighted scoring
        validation_results = {}
        total_score = 0.0
        max_score = 0.0

        # 1. Basic pose quality validation (25% weight)
        pose_score, pose_details = self._validate_pose_quality(
            smoothed_keypoints, keypoint_scores
        )
        validation_results['pose_quality'] = pose_details
        total_score += pose_score * 0.25
        max_score += 0.25

        # 2. Spatial constraints validation (20% weight)
        spatial_score, spatial_details = self._validate_spatial_constraints(
            smoothed_keypoints, keypoint_scores, bbox, frame_shape, roi_polygon
        )
        validation_results['spatial'] = spatial_details
        total_score += spatial_score * 0.20
        max_score += 0.20

        # 3. Fighting stance validation (25% weight)
        if self.stance_validation:
            stance_score, stance_details = self._validate_fighting_stance(
                smoothed_keypoints, keypoint_scores, bbox
            )
            validation_results['stance'] = stance_details
            total_score += stance_score * 0.25
            max_score += 0.25
        else:
            max_score += 0.25  # Skip this validation but adjust max score

        # 4. Temporal consistency validation (20% weight)
        temporal_score, temporal_details = self._validate_temporal_consistency(
            track_id, smoothed_keypoints, keypoint_scores, 1.0
        )
        validation_results['temporal'] = temporal_details
        total_score += temporal_score * 0.20
        max_score += 0.20

        # 5. Biomechanical plausibility (10% weight)
        biomech_score, biomech_details = self._validate_biomechanics(
            smoothed_keypoints, keypoint_scores
        )
        validation_results['biomechanics'] = biomech_details
        total_score += biomech_score * 0.10
        max_score += 0.10

        # Calculate final confidence
        final_confidence = total_score / max_score if max_score > 0 else 0.0

        # Determine if valid based on confidence threshold
        is_valid = final_confidence >= self.conf_thresh

        # Store validation history for temporal analysis
        try:
            self.validation_scores[track_id].append(final_confidence)
            self.track_history[track_id].append({
                'keypoints': smoothed_keypoints.copy(),
                'scores': keypoint_scores.copy(),
                'bbox': bbox.copy(),
                'confidence': final_confidence,
                'valid': is_valid
            })
        except Exception as e:
            logger.warning(f"Failed to store validation history: {e}")

        # Create reason string based on validation results
        if is_valid:
            reason = "valid_fighter"
        else:
            # Find primary failure reason
            if pose_score < 0.5:
                reason = "poor_pose_quality"
            elif spatial_score < 0.5:
                reason = "spatial_constraints_failed"
            elif self.stance_validation and stance_score < 0.5:
                reason = "invalid_fighting_stance"
            elif temporal_score < 0.5:
                reason = "temporal_inconsistency"
            else:
                reason = "low_overall_confidence"

        # Return in original format: (bool, float, str)
        return is_valid, final_confidence, reason
    
    def _validate_pose_quality(self, keypoints, scores):
        """Validate basic pose quality using confidence-aware metrics"""
        try:
            # Calculate visibility ratio with confidence weighting
            high_conf_mask = scores >= self.kp_conf_thresh
            visibility_ratio = high_conf_mask.sum() / len(scores)
            
            # Check core body visibility (shoulders + hips must be visible)
            core_indices = self.body_regions['core']
            core_visible = all(scores[i] >= self.kp_conf_thresh for i in core_indices)
            
            # Weighted confidence score
            weighted_confidence = np.mean(scores[high_conf_mask]) if high_conf_mask.any() else 0.0
            
            # Overall upper/lower body coverage
            upper_coverage = np.mean([scores[i] for i in self.body_regions['upper_body']])
            lower_coverage = np.mean([scores[i] for i in self.body_regions['lower_body']])
            
            # Scoring
            score = 0.0
            details = {}
            
            if visibility_ratio >= self.required_ratio:
                score += 0.3
            details['visibility_ratio'] = visibility_ratio
            
            if core_visible:
                score += 0.3
            details['core_visible'] = core_visible
            
            if weighted_confidence >= 0.5:
                score += 0.2
            details['weighted_confidence'] = weighted_confidence
            
            if upper_coverage >= 0.4 and lower_coverage >= 0.4:
                score += 0.2
            details['upper_coverage'] = upper_coverage
            details['lower_coverage'] = lower_coverage
            
            return score, details
            
        except Exception as e:
            logger.error(f"Pose quality validation failed: {e}")
            return 0.0, {"error": str(e)}
    
    def _validate_spatial_constraints(self, keypoints, scores, bbox, frame_shape, roi_polygon):
        """Validate spatial constraints including ROI and geometric plausibility"""
        try:
            frame_height, frame_width = frame_shape
            x1, y1, x2, y2 = bbox
            
            score = 0.0
            details = {}
            
            # 1. Bounding box size validation
            bbox_width = x2 - x1
            bbox_height = y2 - y1
            bbox_area = bbox_width * bbox_height
            frame_area = frame_width * frame_height
            
            # Check reasonable size (not too small/large)
            size_ratio = bbox_area / frame_area
            if 0.01 <= size_ratio <= 0.8:  # 1% to 80% of frame
                score += 0.3
            details['size_ratio'] = size_ratio
            
            # 2. Aspect ratio validation
            aspect_ratio = bbox_height / max(bbox_width, 1e-6)
            if self.stance_constraints['min_aspect_ratio'] <= aspect_ratio <= self.stance_constraints['max_aspect_ratio']:
                score += 0.2
            details['aspect_ratio'] = aspect_ratio
            
            # 3. ROI validation if available
            if roi_polygon is not None:
                roi_score = self._validate_roi_constraint(keypoints, scores, roi_polygon)
                score += roi_score * 0.3
                details['roi_compliance'] = roi_score
            else:
                score += 0.3  # Full score if no ROI constraint
                details['roi_compliance'] = 1.0
            
            # 4. Keypoints within frame bounds
            valid_kpts = 0
            total_kpts = 0
            for i, (kpt, conf) in enumerate(zip(keypoints, scores)):
                if conf >= self.kp_conf_thresh:
                    total_kpts += 1
                    x, y = kpt
                    if 0 <= x < frame_width and 0 <= y < frame_height:
                        valid_kpts += 1
            
            bounds_ratio = valid_kpts / max(total_kpts, 1)
            if bounds_ratio >= 0.9:
                score += 0.2
            details['bounds_compliance'] = bounds_ratio
            
            return score, details
            
        except Exception as e:
            logger.error(f"Spatial validation failed: {e}")
            return 0.0, {"error": str(e)}
    
    def _validate_roi_constraint(self, keypoints, scores, roi_polygon):
        """Check if fighter is within ring/cage ROI"""
        try:
            # Check key body points (shoulders, hips, feet) against ROI
            key_points_indices = [5, 6, 11, 12, 15, 16]  # shoulders, hips, ankles
            
            inside_count = 0
            total_count = 0
            
            for idx in key_points_indices:
                if scores[idx] >= self.kp_conf_thresh:
                    total_count += 1
                    x, y = keypoints[idx]
                    
                    # Check if point is inside ROI polygon
                    if cv2.pointPolygonTest(roi_polygon, (float(x), float(y)), False) >= 0:
                        inside_count += 1
            
            if total_count == 0:
                return 0.5  # Neutral score if no key points visible
            
            return inside_count / total_count
            
        except Exception as e:
            logger.warning(f"ROI validation failed: {e}")
            return 0.5  # Neutral score on error
    
    def _validate_fighting_stance(self, keypoints, scores, bbox):
        """Validate biomechanical plausibility of fighting stance"""
        try:
            score = 0.0
            details = {}
            
            # Extract key joint positions with confidence check
            def get_joint_pos(joint_name):
                idx = self.keypoints[joint_name]
                if scores[idx] >= self.kp_conf_thresh:
                    return keypoints[idx]
                return None
            
            # Get critical joints for stance analysis
            left_shoulder = get_joint_pos('left_shoulder')
            right_shoulder = get_joint_pos('right_shoulder')
            left_hip = get_joint_pos('left_hip')
            right_hip = get_joint_pos('right_hip')
            left_wrist = get_joint_pos('left_wrist')
            right_wrist = get_joint_pos('right_wrist')
            
            # 1. Shoulder width validation
            if left_shoulder is not None and right_shoulder is not None:
                shoulder_width = np.linalg.norm(left_shoulder - right_shoulder)
                bbox_width = bbox[2] - bbox[0]
                shoulder_ratio = shoulder_width / max(bbox_width, 1e-6)
                
                if self.stance_constraints['min_shoulder_width'] <= shoulder_ratio <= self.stance_constraints['max_shoulder_width']:
                    score += 0.2
                details['shoulder_ratio'] = shoulder_ratio
            
            # 2. Hip width validation
            if left_hip is not None and right_hip is not None:
                hip_width = np.linalg.norm(left_hip - right_hip)
                bbox_width = bbox[2] - bbox[0]
                hip_ratio = hip_width / max(bbox_width, 1e-6)
                
                if self.stance_constraints['min_hip_width'] <= hip_ratio <= self.stance_constraints['max_shoulder_width']:
                    score += 0.2
                details['hip_ratio'] = hip_ratio
            
            # 3. Fighting guard position (wrists relative to shoulders)
            guard_score = self._validate_guard_position(
                left_shoulder, right_shoulder, left_wrist, right_wrist
            )
            score += guard_score * 0.3
            details['guard_score'] = guard_score
            
            # 4. Stance symmetry (fighting stance is typically asymmetric)
            if left_shoulder is not None and right_shoulder is not None and left_hip is not None and right_hip is not None:
                symmetry_score = self._calculate_stance_asymmetry(
                    left_shoulder, right_shoulder, left_hip, right_hip
                )
                score += symmetry_score * 0.3
                details['stance_asymmetry'] = symmetry_score
            
            return score, details
            
        except Exception as e:
            logger.error(f"Fighting stance validation failed: {e}")
            return 0.0, {"error": str(e)}
    
    def _validate_guard_position(self, left_shoulder, right_shoulder, left_wrist, right_wrist):
        """Validate if wrists are in plausible guard position"""
        try:
            if any(joint is None for joint in [left_shoulder, right_shoulder, left_wrist, right_wrist]):
                return 0.5  # Neutral if joints not visible
            
            # Calculate shoulder line
            shoulder_center = (left_shoulder + right_shoulder) / 2
            shoulder_line_vec = right_shoulder - left_shoulder
            shoulder_width = np.linalg.norm(shoulder_line_vec)
            
            # Check wrist positions relative to shoulder line
            guard_score = 0.0
            
            for wrist in [left_wrist, right_wrist]:
                # Distance from wrist to shoulder center
                wrist_to_center = np.linalg.norm(wrist - shoulder_center)
                
                # Normalize by shoulder width
                relative_distance = wrist_to_center / max(shoulder_width, 1e-6)
                
                # Good guard position: wrists should be within reasonable distance of shoulders
                if relative_distance <= self.stance_constraints['wrist_shoulder_ratio']:
                    guard_score += 0.5
            
            return guard_score
            
        except Exception as e:
            logger.warning(f"Guard position validation failed: {e}")
            return 0.5
    
    def _calculate_stance_asymmetry(self, left_shoulder, right_shoulder, left_hip, right_hip):
        """Calculate stance asymmetry score (fighting stances are typically asymmetric)"""
        try:
            # Calculate body orientation
            shoulder_vec = right_shoulder - left_shoulder
            hip_vec = right_hip - left_hip
            
            # Calculate torso twist angle
            cos_angle = np.dot(shoulder_vec, hip_vec) / (np.linalg.norm(shoulder_vec) * np.linalg.norm(hip_vec) + 1e-6)
            angle_diff = np.arccos(np.clip(cos_angle, -1, 1))
            
            # Convert to asymmetry score (some twist indicates fighting stance)
            asymmetry = angle_diff / np.pi  # Normalize to [0, 1]
            
            # Optimal asymmetry for fighting stance
            if self.stance_constraints['stance_symmetry_thresh'] <= asymmetry <= 0.7:
                return 1.0
            elif asymmetry < self.stance_constraints['stance_symmetry_thresh']:
                return asymmetry / self.stance_constraints['stance_symmetry_thresh']
            else:
                return max(0.0, 1.0 - (asymmetry - 0.7) / 0.3)
            
        except Exception as e:
            logger.warning(f"Stance asymmetry calculation failed: {e}")
            return 0.5
    
    def _validate_temporal_consistency(self, track_id, keypoints, scores, tracking_confidence):
        """Validate temporal consistency using tracking history"""
        try:
            history = self.track_history[track_id]
            
            if len(history) < 2:
                return tracking_confidence, {"reason": "insufficient_history"}
            
            score = 0.0
            details = {}
            
            # 1. Tracking confidence contribution
            score += min(tracking_confidence, 1.0) * 0.4
            details['tracking_confidence'] = tracking_confidence
            
            # 2. Pose stability over time
            recent_poses = [h['keypoints'] for h in list(history)[-3:]]  # Last 3 frames
            if len(recent_poses) >= 2:
                stability_score = self._calculate_pose_stability(recent_poses, scores)
                score += stability_score * 0.3
                details['pose_stability'] = stability_score
            
            # 3. Validation consistency
            recent_validations = [h['valid'] for h in list(history)[-5:]]  # Last 5 frames
            if recent_validations:
                consistency_ratio = sum(recent_validations) / len(recent_validations)
                score += consistency_ratio * 0.3
                details['validation_consistency'] = consistency_ratio
            
            return score, details
            
        except Exception as e:
            logger.error(f"Temporal validation failed: {e}")
            return 0.0, {"error": str(e)}
    
    def _calculate_pose_stability(self, recent_poses, current_scores):
        """Calculate pose stability across recent frames"""
        try:
            if len(recent_poses) < 2:
                return 0.5
            
            # Calculate movement magnitude for stable joints
            stable_joints = self.body_regions['core']  # Use core joints for stability
            
            total_stability = 0.0
            valid_joints = 0
            
            for joint_idx in stable_joints:
                if current_scores[joint_idx] >= self.kp_conf_thresh:
                    valid_joints += 1
                    
                    # Calculate movement across recent frames
                    joint_positions = [pose[joint_idx] for pose in recent_poses]
                    movements = [np.linalg.norm(joint_positions[i] - joint_positions[i-1]) 
                               for i in range(1, len(joint_positions))]
                    
                    avg_movement = np.mean(movements)
                    
                    # Stability score (less movement = higher stability)
                    # Normalize by reasonable movement threshold (e.g., 10 pixels)
                    stability = max(0.0, 1.0 - avg_movement / 10.0)
                    total_stability += stability
            
            return total_stability / max(valid_joints, 1)
            
        except Exception as e:
            logger.warning(f"Pose stability calculation failed: {e}")
            return 0.5
    
    def _validate_biomechanics(self, keypoints, scores):
        """Validate biomechanical plausibility of pose"""
        try:
            score = 0.0
            details = {}
            
            # Check joint angle constraints
            angle_score = self._validate_joint_angles(keypoints, scores)
            score += angle_score * 0.5
            details['joint_angles'] = angle_score
            
            # Check limb length ratios
            ratio_score = self._validate_limb_ratios(keypoints, scores)
            score += ratio_score * 0.3
            details['limb_ratios'] = ratio_score
            
            # Check pose symmetry constraints
            symmetry_score = self._validate_pose_symmetry(keypoints, scores)
            score += symmetry_score * 0.2
            details['pose_symmetry'] = symmetry_score
            
            return score, details
            
        except Exception as e:
            logger.error(f"Biomechanics validation failed: {e}")
            return 0.0, {"error": str(e)}
    
    def _validate_joint_angles(self, keypoints, scores):
        """Validate that joint angles are within human limits"""
        try:
            # Define joint angle constraints (in radians)
            angle_limits = {
                'elbow': (0, np.pi),        # 0 to 180 degrees
                'knee': (0, np.pi * 0.8),   # 0 to ~144 degrees  
                'shoulder': (-np.pi/4, np.pi),  # -45 to 180 degrees
                'hip': (-np.pi/6, np.pi/3)  # -30 to 60 degrees
            }
            
            # Calculate key joint angles
            angles_valid = 0
            angles_checked = 0
            
            # Left elbow angle
            if all(scores[i] >= self.kp_conf_thresh for i in [5, 7, 9]):  # shoulder, elbow, wrist
                left_elbow_angle = self._calculate_angle(keypoints[5], keypoints[7], keypoints[9])
                angles_checked += 1
                if angle_limits['elbow'][0] <= left_elbow_angle <= angle_limits['elbow'][1]:
                    angles_valid += 1
            
            # Right elbow angle
            if all(scores[i] >= self.kp_conf_thresh for i in [6, 8, 10]):
                right_elbow_angle = self._calculate_angle(keypoints[6], keypoints[8], keypoints[10])
                angles_checked += 1
                if angle_limits['elbow'][0] <= right_elbow_angle <= angle_limits['elbow'][1]:
                    angles_valid += 1
            
            # Left knee angle
            if all(scores[i] >= self.kp_conf_thresh for i in [11, 13, 15]):  # hip, knee, ankle
                left_knee_angle = self._calculate_angle(keypoints[11], keypoints[13], keypoints[15])
                angles_checked += 1
                if angle_limits['knee'][0] <= left_knee_angle <= angle_limits['knee'][1]:
                    angles_valid += 1
            
            # Right knee angle
            if all(scores[i] >= self.kp_conf_thresh for i in [12, 14, 16]):
                right_knee_angle = self._calculate_angle(keypoints[12], keypoints[14], keypoints[16])
                angles_checked += 1
                if angle_limits['knee'][0] <= right_knee_angle <= angle_limits['knee'][1]:
                    angles_valid += 1
            
            return angles_valid / max(angles_checked, 1)
            
        except Exception as e:
            logger.warning(f"Joint angle validation failed: {e}")
            return 0.5
    
    def _calculate_angle(self, p1, p2, p3):
        """Calculate angle at p2 formed by p1-p2-p3"""
        try:
            v1 = p1 - p2
            v2 = p3 - p2
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
            return np.arccos(np.clip(cos_angle, -1, 1))
        except:
            return np.pi / 2  # Return 90 degrees as default
    
    def _validate_limb_ratios(self, keypoints, scores):
        """Validate limb length ratios are within human norms"""
        try:
            # Human body proportion constraints
            proportion_ranges = {
                'upper_arm': (0.15, 0.35),     # Upper arm to total height
                'forearm': (0.12, 0.28),       # Forearm to total height
                'thigh': (0.20, 0.40),         # Thigh to total height
                'shin': (0.18, 0.35)           # Shin to total height
            }
            
            # Estimate total height from visible keypoints
            head_y = min([keypoints[i][1] for i in [0, 1, 2, 3, 4] if scores[i] >= self.kp_conf_thresh], default=0)
            foot_y = max([keypoints[i][1] for i in [15, 16] if scores[i] >= self.kp_conf_thresh], default=0)
            estimated_height = abs(foot_y - head_y) if head_y > 0 and foot_y > 0 else 1
            
            ratios_valid = 0
            ratios_checked = 0
            
            # Check left upper arm (shoulder to elbow)
            if all(scores[i] >= self.kp_conf_thresh for i in [5, 7]):
                upper_arm_length = np.linalg.norm(keypoints[5] - keypoints[7])
                ratio = upper_arm_length / estimated_height
                ratios_checked += 1
                if proportion_ranges['upper_arm'][0] <= ratio <= proportion_ranges['upper_arm'][1]:
                    ratios_valid += 1
            
            # Similar checks for other limbs...
            # (Add more limb ratio checks as needed)
            
            return ratios_valid / max(ratios_checked, 1) if ratios_checked > 0 else 0.5
            
        except Exception as e:
            logger.warning(f"Limb ratio validation failed: {e}")
            return 0.5
    
    def _validate_pose_symmetry(self, keypoints, scores):
        """Validate bilateral symmetry constraints"""
        try:
            # Check if bilateral joints are roughly symmetric
            bilateral_pairs = [
                (5, 6),   # shoulders
                (7, 8),   # elbows
                (9, 10),  # wrists
                (11, 12), # hips
                (13, 14), # knees
                (15, 16)  # ankles
            ]
            
            symmetry_score = 0.0
            valid_pairs = 0
            
            for left_idx, right_idx in bilateral_pairs:
                if scores[left_idx] >= self.kp_conf_thresh and scores[right_idx] >= self.kp_conf_thresh:
                    valid_pairs += 1
                    
                    # Calculate relative positions
                    left_pos = keypoints[left_idx]
                    right_pos = keypoints[right_idx]
                    
                    # Check if y-coordinates are similar (should be roughly at same height)
                    y_diff = abs(left_pos[1] - right_pos[1])
                    max_reasonable_diff = 50  # pixels
                    
                    if y_diff <= max_reasonable_diff:
                        symmetry_score += 1.0
                    else:
                        symmetry_score += max(0.0, 1.0 - y_diff / (2 * max_reasonable_diff))
            
            return symmetry_score / max(valid_pairs, 1)
            
        except Exception as e:
            logger.warning(f"Pose symmetry validation failed: {e}")
            return 0.5
    
    def get_validation_summary(self, track_id):
        """Get validation summary for a specific track"""
        if track_id not in self.validation_scores:
            return None
        
        scores = list(self.validation_scores[track_id])
        history = list(self.track_history[track_id])
        
        return {
            'track_id': track_id,
            'current_confidence': scores[-1] if scores else 0.0,
            'avg_confidence': np.mean(scores) if scores else 0.0,
            'min_confidence': np.min(scores) if scores else 0.0,
            'max_confidence': np.max(scores) if scores else 0.0,
            'frames_tracked': len(history),
            'validation_rate': sum(h['valid'] for h in history) / len(history) if history else 0.0,
            'temporal_stability': self._calculate_pose_stability([h['keypoints'] for h in history[-3:]], 
                                                               history[-1]['scores']) if len(history) >= 2 else 0.0
        }
    
    def cleanup_inactive_tracks(self, active_track_ids, max_age_frames=150):
        """Remove data for inactive tracks"""
        all_track_ids = set(self.track_history.keys()) | set(self.validation_scores.keys())
        inactive_ids = all_track_ids - set(active_track_ids)
        
        for track_id in inactive_ids:
            if track_id in self.track_history:
                del self.track_history[track_id]
            if track_id in self.validation_scores:
                del self.validation_scores[track_id]
        
        if inactive_ids:
            logger.info(f"Cleaned up validation data for {len(inactive_ids)} inactive tracks")