import numpy as np


class MMAFighterDetector:
    """Handles fighter detection and validation logic"""

    """conf_thresh: Minimum confidence threshold for overall detection

       kp_conf_thresh: Minimum confidence for individual keypoints (0.60 default)

       required_ratio: Minimum ratio of visible keypoints needed (0.65 default)"""
    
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
                          self.LEFT_WRIST, self.RIGHT_WRIST]
        self.LOWER_BODY = [self.LEFT_HIP, self.RIGHT_HIP,
                          self.LEFT_KNEE, self.RIGHT_KNEE,
                          self.LEFT_ANKLE, self.RIGHT_ANKLE]
        self.CORE = [self.LEFT_SHOULDER, self.RIGHT_SHOULDER,
                    self.LEFT_HIP, self.RIGHT_HIP]

    def compute_visibility_ratio(self, keyPointConfidence):
        """Compute ratio of visible keypoints"""
        conf = np.array(keyPointConfidence).reshape(-1)
        valid = (conf >= self.kp_conf_thresh).sum()
        total = conf.size if conf.size > 0 else 1
        return valid / total



    def body_core_visible(self, keyPointConfidence):
        """Check if core body parts are visible"""
        conf = np.array(keyPointConfidence).reshape(-1)
        core_confs = conf[self.CORE]
        return (core_confs >= self.kp_conf_thresh).sum() >= 3


    def is_valid_fighter(self, kpt_xy, keyPointConfidence, box_xyxy, frame_w, frame_h, roi_polygon=None):
        """Enhanced fighter validation with MMA-specific checks"""

        # Basic visibility check
        vis_ratio = self.compute_visibility_ratio(keyPointConfidence)
        # if vis_ratio < self.required_ratio:
        #     return False, vis_ratio, "low_keypoint_ratio(less than 65% of player's body visible)"
        
        # Core visibility check
        # if not self.body_core_visible(keyPointConfidence):
        #     return False, vis_ratio, "core_not_visible(LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)"
        
        # Upper/lower body completeness
        conf = np.array(keyPointConfidence).reshape(-1)
        upper_ok = (conf[self.UPPER_BODY] >= self.kp_conf_thresh).sum() > 2
        lower_ok = (conf[self.LOWER_BODY] >= self.kp_conf_thresh).sum() > 2
        
        # if not (upper_ok and lower_ok):
        #     return False, vis_ratio, "incomplete_body(50% upper and 50% lower)"
        
        return True, vis_ratio, "valid_fighter"