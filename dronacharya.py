import argparse
import time
from collections import deque
import os
import cv2
import numpy as np
from ultralytics import YOLO
import math
import json
from datetime import datetime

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
            lower_skin2 = np.array([160, 20, 70])
            upper_skin2 = np.array([180, 255, 255])
            
            skin_mask1 = cv2.inRange(hsv, lower_skin1, upper_skin1)
            skin_mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
            skin_mask = cv2.bitwise_or(skin_mask1, skin_mask2)
            
            # Calculate skin percentage
            skin_pixels = np.sum(skin_mask > 0)
            total_pixels = skin_mask.size
            skin_percentage = skin_pixels / total_pixels if total_pixels > 0 else 0
            
            # More conservative threshold for referee detection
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
                "is_referee": is_referee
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
    
    def get_identity_confidence(self, track_id):
        """Calculate confidence in identity assignment"""
        if track_id not in self.track_info:
            return 0.0
        
        info = self.track_info[track_id]
        
        # Factors for confidence
        track_duration = info.get('last_frame', 0) - info.get('first_frame', 0)
        activity_score = info.get('activity_score', 0)
        color_consistency = len(self.color_history.get(track_id, [])) >= 10 if hasattr(self, 'color_history') else False
        
        # Weighted confidence score
        duration_score = min(track_duration / (self.fps * 2), 1.0)  # 2 seconds max
        activity_score_norm = min(activity_score / 50, 1.0)  # Normalize activity
        
        confidence = (duration_score * 0.4 + 
                     activity_score_norm * 0.4 + 
                     (0.2 if color_consistency else 0))
        
        return confidence
    
    def validate_identity_assignment(self, track_id, proposed_label):
        """Validate if identity assignment is stable enough"""
        confidence = self.get_identity_confidence(track_id)
        
        # Higher threshold for identity assignment
        if confidence < 0.6:
            return False
        
        # Check for conflicts with existing assignments
        for tid, label in self.player_mapping.items():
            if label == proposed_label and tid != track_id:
                existing_confidence = self.get_identity_confidence(tid)
                # Only reassign if significantly more confident
                if confidence <= existing_confidence * 1.2:
                    return False
                else:
                    # Remove less confident assignment
                    del self.player_mapping[tid]
                    self.assigned_players.discard(label)
                    break
        
        return True
    
    def assign_player_labels(self):
        """Assign Player 1 and Player 2 labels to top 2 eligible tracks"""
        # Get eligible tracks sorted by activity
        eligible_tracks = [
            (track_id, info) for track_id, info in self.track_info.items()
            if info["eligible"] and not info.get("is_referee", False)
        ]
        
        # Sort by activity score (most active fighters)
        eligible_tracks.sort(key=lambda x: x[1]["activity_score"], reverse=True)
        
        # Clear old assignments if tracks are stale
        current_assigned = set(self.player_mapping.keys())
        active_tracks = set([t[0] for t in eligible_tracks[:2]])
        
        # Remove stale assignments
        for track_id in current_assigned - active_tracks:
            if track_id in self.player_mapping:
                player_label = self.player_mapping[track_id]
                del self.player_mapping[track_id]
                self.assigned_players.discard(player_label)
        
        # Assign new players with validation
        for i, (track_id, info) in enumerate(eligible_tracks[:2]):
            if track_id not in self.player_mapping:
                # Assign available player slot
                if "Player 1" not in self.assigned_players:
                    if self.validate_identity_assignment(track_id, "Player 1"):
                        self.player_mapping[track_id] = "Player 1"
                        self.assigned_players.add("Player 1")
                elif "Player 2" not in self.assigned_players:
                    if self.validate_identity_assignment(track_id, "Player 2"):
                        self.player_mapping[track_id] = "Player 2"
                        self.assigned_players.add("Player 2")
    
    def get_player_label(self, track_id):
        """Get player label for track"""
        return self.player_mapping.get(track_id, None)
    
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
    
    def bind_player_by_color(self, track_id, stable_color, eligible, seed_thresh=20, match_thresh=12):
        """Assign player labels based on shorts color"""
        # Only assign if eligible and color is valid
        if not eligible or stable_color == (0, 0):
            if track_id in self.color_owner:
                self.color_owner.pop(track_id)
            return
        
        # Seed first anchor
        if self.player_color["Player 1"] is None:
            self.player_color["Player 1"] = stable_color
            self.color_owner[track_id] = "Player 1"
            return
        
        # Seed second anchor if distinct enough
        if self.player_color["Player 2"] is None:
            dist1 = self._color_dist(stable_color, self.player_color["Player 1"])
            if dist1 >= seed_thresh:
                self.player_color["Player 2"] = stable_color
                self.color_owner[track_id] = "Player 2"
            else:
                # Too close to Player 1, assign to Player 1
                self.color_owner[track_id] = "Player 1"
            return
        
        # Both anchors exist, find nearest match
        dist1 = self._color_dist(stable_color, self.player_color["Player 1"])
        dist2 = self._color_dist(stable_color, self.player_color["Player 2"])
        
        # Assign to nearest player if within threshold
        if dist1 <= match_thresh and dist1 <= dist2:
            self.color_owner[track_id] = "Player 1"
        elif dist2 <= match_thresh and dist2 <= dist1:
            self.color_owner[track_id] = "Player 2"
        else:
            # No close match, remove assignment (stays pending)
            if track_id in self.color_owner:
                self.color_owner.pop(track_id)
    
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

class OptimizedDatasetExporter:
    """Export high-quality dataset with identity consistency"""
    
    def __init__(self, output_dir):
        self.output_dir = output_dir
        self.images_dir = os.path.join(output_dir, "images")
        self.labels_dir = os.path.join(output_dir, "labels")
        os.makedirs(self.images_dir, exist_ok=True)
        os.makedirs(self.labels_dir, exist_ok=True)
        
        # Track identity consistency across frames
        self.identity_history = {
            "Player 1": [],
            "Player 2": [], 
            "Referee": []
        }
        
        # Quality thresholds for export
        self.min_visibility = 0.7
        self.min_keypoints = 12  # Out of 17 COCO keypoints
        self.min_track_stability = 5  # Minimum frames to establish identity
        
        # Create dataset.yaml for YOLO training
        self.create_dataset_yaml()
    
    def create_dataset_yaml(self):
        """Create YOLO dataset configuration"""
        yaml_content = f"""# MMA Fighter Dataset Configuration
path: {os.path.abspath(self.output_dir)}
train: images
val: images

# Classes (exactly 3)
nc: 3
names: ['Player 1', 'Player 2', 'Referee']

# Pose keypoints configuration
kpt_shape: [17, 3]  # COCO format: 17 keypoints, 3 values (x,y,visibility)
flip_idx: [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
"""
        
        with open(os.path.join(self.output_dir, "dataset.yaml"), 'w') as f:
            f.write(yaml_content)
    
    def should_export_frame(self, detections, tracker, frame_count):
        """Quality control: Only export high-quality frames"""
        # Check if we have stable player assignments
        player1_count = sum(1 for d in detections if tracker.get_color_label(d['track_id']) == "Player 1")
        player2_count = sum(1 for d in detections if tracker.get_color_label(d['track_id']) == "Player 2")
        referee_count = sum(1 for d in detections if d['is_clothed'])
        
        # Ideal: Both players visible + optional referee
        has_both_players = player1_count >= 1 and player2_count >= 1
        
        # Good visibility check
        good_detections = [d for d in detections if d['vis_ratio'] >= self.min_visibility]
        
        # Export conditions:
        # 1. Both players visible with good quality
        # 2. OR single player with very high quality (> 0.8 visibility)
        # 3. Export every 10th frame regardless (for variety)
        return (
            (has_both_players and len(good_detections) >= 2) or
            (len(good_detections) >= 1 and max(d['vis_ratio'] for d in good_detections) > 0.8) or
            (frame_count % 10 == 0)  # Systematic sampling
        )
    
    def export_frame_with_pose(self, frame, detections, frame_count, tracker):
        """Export frame with pose keypoints in YOLO format"""
        if not self.should_export_frame(detections, tracker, frame_count):
            return None
        
        H, W = frame.shape[:2]
        
        # Save image
        img_filename = f"frame_{frame_count:06d}.jpg"
        img_path = os.path.join(self.images_dir, img_filename)
        cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 95])  # High quality
        
        # Create YOLO pose label file
        label_filename = f"frame_{frame_count:06d}.txt"
        label_path = os.path.join(self.labels_dir, label_filename)
        
        exported_count = 0
        with open(label_path, 'w') as f:
            for det in detections:
                track_id = det['track_id']
                x1, y1, x2, y2 = det['box']
                kxy, kcf = det['keypoints']
                
                # Determine class and ID
                class_id = None
                class_name = None
                
                if det['is_clothed']:
                    class_id = 2  # Referee
                    class_name = "Referee"
                else:
                    player_label = tracker.get_color_label(track_id)
                    if player_label == "Player 1":
                        class_id = 0
                        class_name = "Player 1"
                    elif player_label == "Player 2":
                        class_id = 1
                        class_name = "Player 2"
                
                # Only export if we have a valid class assignment
                if class_id is None or det['vis_ratio'] < 0.6:
                    continue
                
                # Normalize bbox coordinates
                x_center = ((x1 + x2) / 2) / W
                y_center = ((y1 + y2) / 2) / H
                width = (x2 - x1) / W
                height = (y2 - y1) / H
                
                # Normalize keypoints and prepare YOLO format
                keypoints_str = ""
                valid_kpts = 0
                
                for i in range(min(17, len(kxy))):  # COCO has 17 keypoints
                    if i < len(kcf) and kcf[i] >= 0.3:  # Confidence threshold
                        x_kpt = kxy[i][0] / W
                        y_kpt = kxy[i][1] / H
                        visibility = 2 if kcf[i] >= 0.5 else 1  # 2=visible, 1=occluded, 0=not labeled
                        valid_kpts += 1
                    else:
                        x_kpt = y_kpt = 0.0
                        visibility = 0
                    
                    keypoints_str += f" {x_kpt:.6f} {y_kpt:.6f} {visibility}"
                
                # Only export if enough keypoints are valid
                if valid_kpts >= self.min_keypoints:
                    # YOLO pose format: class_id x_center y_center width height [keypoints...]
                    f.write(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}{keypoints_str}\n")
                    
                    # Track identity consistency
                    self.identity_history[class_name].append({
                        'frame': frame_count,
                        'track_id': track_id,
                        'bbox': [x1, y1, x2, y2],
                        'visibility': det['vis_ratio']
                    })
                    
                    exported_count += 1
        
        return img_path if exported_count > 0 else None

class Visualizer:
    """Handles all drawing and visualization"""
    
    def __init__(self):
        self.colors = {
            "Player 1": (0, 255, 0),    # Green
            "Player 2": (255, 0, 0),    # Blue
            "Pending": (0, 165, 255),   # Orange
            "Referee": (0, 0, 255),     # Red
            "Invalid": (128, 128, 128)  # Gray
        }
    
    def draw_keypoints(self, frame, kpt_xy, kpt_conf, color, conf_thresh=0.5):
        """Draw pose keypoints"""
        conf = np.array(kpt_conf).reshape(-1)
        pts = np.array(kpt_xy)
        
        for i in range(min(len(conf), len(pts))):
            if conf[i] >= conf_thresh:
                px, py = int(pts[i][0]), int(pts[i][1])
                cv2.circle(frame, (px, py), 3, color, -1)
    
    def draw_detection(self, frame, box_xyxy, kpt_xy, kpt_conf, label, status, visibility_ratio):
        """Draw detection with appropriate styling"""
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
        label_text = f"{label} ({visibility_ratio*100:.0f}%)"
        cv2.putText(frame, label_text, (x1, y1-8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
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
    """Main pipeline coordinator"""
    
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
    
    def setup_roi(self, frame, auto_detect=True):
        """Setup region of interest"""
        if auto_detect:
            return self.roi_manager.auto_detect_roi(frame)
        else:
            return self.roi_manager.set_roi_interactive(frame)
    
    def process_frame(self, frame, frame_count):
        """Process single frame with proper referee handling"""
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
                    else:
                        # Validate as potential fighter
                        is_valid, vis_ratio, reason = self.detector.is_valid_fighter(
                            kxy, kcf, box, W, H, self.roi_manager.get_roi()
                        )
                        # Update attire history only for non-referees
                        self.attire_analyzer.update_color_signature(track_id, color_sig)
                    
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
        
        # Assign player labels
        self.tracker.assign_player_labels()
        
        # Cleanup stale tracks
        self.tracker.cleanup_stale_tracks(frame_count)
        
        return detections
    
    def draw_frame(self, frame, detections, frame_count, total_frames):
        """Draw all annotations on frame"""
        vis_frame = frame.copy()
        
        # Draw ROI
        self.visualizer.draw_roi(vis_frame, self.roi_manager.get_roi())
        
        # Draw detections
        fighter_count = 0
        for det in detections:
            track_id = det['track_id']
            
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
            
            # Draw detection
            kxy, kcf = det['keypoints']
            self.visualizer.draw_detection(
                vis_frame, det['box'], kxy, kcf,
                label, status, det['vis_ratio']
            )
        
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
    parser = argparse.ArgumentParser(description="MMA Fighter Detection & Dataset Creation Pipeline")
    parser.add_argument('--model', type=str, default='yolo11n-pose.pt', help='YOLO model path')
    parser.add_argument('--source', type=str, default='fight_video.mp4', help='Video source')
    parser.add_argument('--conf', type=float, default=0.25, help='Detection confidence')
    parser.add_argument('--show', action='store_true', help='Display video')
    parser.add_argument('--save_video', action='store_true', help='Save output video')
    parser.add_argument('--save_dir', type=str, default='dronacharya_output', help='Output directory')
    parser.add_argument('--export_dataset', action='store_true', help='Export optimized dataset')
    parser.add_argument('--dataset_dir', type=str, default='mma_dataset', help='Dataset export directory')
    parser.add_argument('--interactive_roi', action='store_true', help='Interactive ROI selection')
    args = parser.parse_args()
    
    # Create directories
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Output directory: {os.path.abspath(args.save_dir)}")
    
    # Initialize pipeline
    pipeline = MMAFighterPipeline(model_path=args.model, conf_thresh=args.conf)
    
    # Initialize dataset exporter
    dataset_exporter = None
    if args.export_dataset:
        dataset_exporter = OptimizedDatasetExporter(args.dataset_dir)
        print(f"Dataset will be exported to: {os.path.abspath(args.dataset_dir)}")
    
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
    exported_frames = 0
    print("Starting MMA fighter detection and dataset creation...")
    print("=" * 60)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame
            detections = pipeline.process_frame(frame, frame_count)
            
            # Export to dataset if enabled
            if dataset_exporter:
                export_path = dataset_exporter.export_frame_with_pose(
                    frame, detections, frame_count, pipeline.tracker
                )
                if export_path:
                    exported_frames += 1
            
            # Draw annotations
            vis_frame = pipeline.draw_frame(frame, detections, frame_count, total_frames)
            
            # Save video frame
            if writer is not None:
                writer.write(vis_frame)
            
            # Display
            if args.show:
                cv2.imshow("MMA Fighter Detection", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):  # ESC or 'q'
                    break
            
            # Progress update
            if frame_count % 100 == 0:
                active_fighters = sum(1 for d in detections if pipeline.tracker.is_eligible_fighter(d['track_id']))
                player_assignments = len(pipeline.tracker.player_mapping)
                print(f"Frame {frame_count}/{total_frames} - Fighters: {active_fighters}, Players: {player_assignments}, Exported: {exported_frames}")
    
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
        
        # Dataset statistics
        if dataset_exporter and exported_frames > 0:
            print(f"\n{'='*60}")
            print(f"✓ DATASET CREATION COMPLETE!")
            print(f"✓ Total frames exported: {exported_frames}")
            print(f"✓ Dataset location: {os.path.abspath(args.dataset_dir)}")
            print(f"✓ Classes: 3 (Player 1, Player 2, Referee)")
            print(f"✓ Format: YOLO pose with 17 COCO keypoints")
            
            # Print identity statistics
            for identity, history in dataset_exporter.identity_history.items():
                if history:
                    unique_tracks = len(set(h['track_id'] for h in history))
                    avg_visibility = np.mean([h['visibility'] for h in history])
                    print(f"✓ {identity}: {len(history)} instances, {unique_tracks} tracks, avg visibility: {avg_visibility:.2f}")
            
            print(f"✓ Ready for YOLO training!")
        
        # Final statistics
        print(f"\n✓ Processing complete!")
        print(f"✓ Frames processed: {frame_count}")
        print(f"✓ Final player assignments: {dict(pipeline.tracker.player_mapping)}")

if __name__ == "__main__":
    main()
