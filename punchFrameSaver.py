import argparse
import time
from collections import deque
import os
import cv2
import numpy as np
from ultralytics import YOLO
import math
import collections

class PunchFrameSaver:
    """Saves frames when punches are detected with combined visualization (image + bbox + skeleton)"""
    
    def __init__(self, save_dir='punch_frames', max_frames=1000):
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.max_frames = max_frames
        self.saved_count = 0
        print(f"PunchFrameSaver initialized. Saving to: {os.path.abspath(self.save_dir)}")
    
    def save_punch_frame(self, frame, detections, tracker, frame_count, punch_type, player_label):
        """Save combined frame with original image, bounding boxes, and skeleton visualization"""
        if self.saved_count >= self.max_frames:
            return  # Limit to max frames saved
        
        # Create a copy of the original frame for combined visualization
        combined_frame = frame.copy()
        
        # Draw skeleton and boxes for all eligible players only
        for det in detections:
            track_id = det['track_id']
            if tracker.is_eligible_fighter(track_id):
                current_player_label = tracker.get_player_label(track_id)
                if current_player_label:
                    kxy, kcf = det['keypoints']
                    box = det['box']
                    
                    # Choose color: Player 1 = Green, Player 2 = Blue
                    # Highlight punching player with brighter color
                    if current_player_label == player_label:
                        # Punching player - brighter color
                        color = (0, 255, 0) if current_player_label == 'Player 1' else (255, 0, 0)
                        thickness = 3
                    else:
                        # Other player - dimmer color
                        color = (0, 128, 0) if current_player_label == 'Player 1' else (128, 0, 0)
                        thickness = 2
                    
                    # Draw bounding box
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(combined_frame, (x1, y1), (x2, y2), color, thickness)
                    
                    # Draw player label
                    cv2.putText(combined_frame, current_player_label, (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                    
                    # Draw skeleton
                    pts = np.array(kxy)
                    conf = np.array(kcf).reshape(-1)
                    
                    skeleton_connections = [
                        (5, 6),   # Shoulders
                        (5, 7),   # Left shoulder-elbow
                        (7, 9),   # Left elbow-wrist
                        (6, 8),   # Right shoulder-elbow
                        (8, 10),  # Right elbow-wrist
                        (5, 11),  # Left shoulder-hip
                        (6, 12),  # Right shoulder-hip
                        (11, 12), # Hips
                        (11, 13), # Left hip-knee
                        (12, 14), # Right hip-knee
                        (13, 15), # Left knee-ankle
                        (14, 16)  # Right knee-ankle
                    ]
                    
                    # Draw skeleton lines
                    for start_idx, end_idx in skeleton_connections:
                        if (start_idx < len(pts) and end_idx < len(pts) and
                            conf[start_idx] > 0.5 and conf[end_idx] > 0.5):
                            start_pt = (int(pts[start_idx][0]), int(pts[start_idx][1]))
                            end_pt = (int(pts[end_idx][0]), int(pts[end_idx][1]))
                            cv2.line(combined_frame, start_pt, end_pt, color, thickness)
                    
                    # Draw keypoints as circles
                    for i, (px, py) in enumerate(pts):
                        if conf[i] > 0.5:
                            cv2.circle(combined_frame, (int(px), int(py)), 4, color, -1)
        
        # Add punch information overlay
        punch_info = f"Frame {frame_count}: {player_label} -> {punch_type}"
        cv2.putText(combined_frame, punch_info, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Add timestamp and frame number
        timestamp = f"Time: {frame_count//25}:{(frame_count%25)*4:02d} | Frame: {frame_count}"
        cv2.putText(combined_frame, timestamp, (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Save the combined image
        filename = f"punch_{self.saved_count:04d}_frame{frame_count}_{player_label.replace(' ', '')}_{punch_type}.png"
        filepath = os.path.join(self.save_dir, filename)
        cv2.imwrite(filepath, combined_frame)
        
        self.saved_count += 1
        
        print(f"Saved punch frame {self.saved_count}: {filename}")

class ImprovedPunchDetector:
    """More reliable punch detection with multi-frame validation and punch counting"""
    
    def __init__(self, window=20, fps=25, velocity_thresh=8, extension_thresh=1.4, confirmation_frames=3):
        self.window = window
        self.fps = fps
        self.velocity_thresh = velocity_thresh
        self.extension_thresh = extension_thresh
        self.confirmation_frames = confirmation_frames
        
        # Pose history for temporal analysis
        self.pose_history = collections.defaultdict(lambda: collections.deque(maxlen=self.window))
        self.velocity_history = collections.defaultdict(lambda: collections.deque(maxlen=10))
        
        # Punch counting and detection state
        self.punch_counts = collections.defaultdict(lambda: {"jab": 0, "hook": 0, "uppercut": 0, "total": 0})
        self.last_punch_frame = collections.defaultdict(int)
        self.punch_cooldown = int(fps * 0.5)  # 0.5 second cooldown between punches
        self.detection_buffer = collections.defaultdict(lambda: collections.deque(maxlen=confirmation_frames))
        
        # COCO keypoint indices
        self.LEFT_WRIST, self.RIGHT_WRIST = 9, 10
        self.LEFT_ELBOW, self.RIGHT_ELBOW = 7, 8
        self.LEFT_SHOULDER, self.RIGHT_SHOULDER = 5, 6
        self.LEFT_HIP, self.RIGHT_HIP = 11, 12
    
    def update_history(self, track_id, kpt_xy, frame_count):
        """Store pose keypoints for temporal analysis"""
        pose_array = np.array(kpt_xy)
        self.pose_history[track_id].append(pose_array)
        
        # Calculate and store velocity
        if len(self.pose_history[track_id]) >= 2:
            prev_pose = self.pose_history[track_id][-2]
            curr_pose = self.pose_history[track_id][-1]
            
            # Calculate wrist velocities for both hands
            left_wrist_vel = np.linalg.norm(curr_pose[self.LEFT_WRIST] - prev_pose[self.LEFT_WRIST])
            right_wrist_vel = np.linalg.norm(curr_pose[self.RIGHT_WRIST] - prev_pose[self.RIGHT_WRIST])
            max_velocity = max(left_wrist_vel, right_wrist_vel)
            
            self.velocity_history[track_id].append(max_velocity)
    
    def calculate_arm_metrics(self, poses, hand_side='right'):
        """Calculate arm extension and movement patterns"""
        if hand_side == 'right':
            wrist_idx, elbow_idx, shoulder_idx = self.RIGHT_WRIST, self.RIGHT_ELBOW, self.RIGHT_SHOULDER
        else:
            wrist_idx, elbow_idx, shoulder_idx = self.LEFT_WRIST, self.LEFT_ELBOW, self.LEFT_SHOULDER
        
        metrics = []
        for pose in poses:
            shoulder = pose[shoulder_idx]
            elbow = pose[elbow_idx]
            wrist = pose[wrist_idx]
            
            # Extension ratio (shoulder-wrist / elbow-wrist)
            shoulder_wrist_dist = np.linalg.norm(shoulder - wrist)
            elbow_wrist_dist = np.linalg.norm(elbow - wrist)
            extension = shoulder_wrist_dist / max(elbow_wrist_dist, 1e-3)
            
            # Arm angle (elbow angle)
            vec1 = shoulder - elbow
            vec2 = wrist - elbow
            cosine_angle = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-6)
            arm_angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
            
            metrics.append({
                'extension': extension,
                'arm_angle': arm_angle,
                'wrist_pos': wrist.copy()
            })
        
        return metrics
    
    def detect_punch_pattern(self, track_id, frame_count):
        """Improved punch detection with pattern recognition"""
        if len(self.pose_history[track_id]) < self.window:
            return None, 0
        
        # Skip if in cooldown period
        if frame_count - self.last_punch_frame[track_id] < self.punch_cooldown:
            return None, 0
        
        poses = list(self.pose_history[track_id])
        recent_poses = poses[-8:]  # Analyze last 8 frames
        
        # Analyze both hands
        punch_candidates = []
        for hand_side in ['right', 'left']:
            metrics = self.calculate_arm_metrics(recent_poses, hand_side)
            if len(metrics) < 4:
                continue
            
            # Calculate movement patterns
            wrist_positions = np.array([m['wrist_pos'] for m in metrics])
            extensions = [m['extension'] for m in metrics]
            
            # Velocity analysis
            velocities = []
            for i in range(1, len(wrist_positions)):
                vel = np.linalg.norm(wrist_positions[i] - wrist_positions[i-1])
                velocities.append(vel)
            
            if not velocities:
                continue
                
            max_velocity = max(velocities)
            avg_velocity = np.mean(velocities[-3:])  # Recent velocity
            max_extension = max(extensions[-4:])  # Recent extension
            
            # Movement direction analysis
            start_pos = wrist_positions[0]
            end_pos = wrist_positions[-1]
            movement_vector = end_pos - start_pos
            horizontal_movement = abs(movement_vector[0])
            vertical_movement = movement_vector[1]  # Positive = downward
            total_movement = np.linalg.norm(movement_vector)
            
            # Punch classification with stricter criteria
            punch_type = None
            confidence = 0
            
            if avg_velocity > self.velocity_thresh and max_extension > self.extension_thresh:
                # JAB/STRAIGHT: Forward extension with moderate speed
                if max_extension > 1.8 and total_movement > 15:
                    punch_type = "JAB"
                    confidence = min(avg_velocity / 15.0, 1.0)
                # HOOK: High lateral movement
                elif horizontal_movement > 30 and horizontal_movement > abs(vertical_movement):
                    punch_type = "HOOK"
                    confidence = min(horizontal_movement / 50.0, 1.0)
                # UPPERCUT: Upward movement (negative Y)
                elif vertical_movement < -15 and abs(vertical_movement) > horizontal_movement:
                    punch_type = "UPPERCUT"
                    confidence = min(abs(vertical_movement) / 25.0, 1.0)
            
            if punch_type and confidence > 0.6:
                punch_candidates.append((punch_type, confidence, hand_side, avg_velocity))
        
        # Select best punch candidate
        if punch_candidates:
            best_punch = max(punch_candidates, key=lambda x: x[1])
            punch_type, confidence, hand_side, velocity = best_punch
            
            # Add to detection buffer for confirmation
            self.detection_buffer[track_id].append(punch_type)
            
            # Confirm punch if detected consistently
            if len(self.detection_buffer[track_id]) >= self.confirmation_frames:
                recent_detections = list(self.detection_buffer[track_id])
                most_common = max(set(recent_detections), key=recent_detections.count)
                if recent_detections.count(most_common) >= 2:  # At least 2/3 agreement
                    return most_common, velocity
        
        return None, 0
    
    def register_punch(self, track_id, punch_type, frame_count):
        """Register a confirmed punch and update counters"""
        self.last_punch_frame[track_id] = frame_count
        self.punch_counts[track_id][punch_type.lower()] += 1
        self.punch_counts[track_id]["total"] += 1
        
        # Clear detection buffer after registration
        self.detection_buffer[track_id].clear()
    
    def get_punch_stats(self, track_id):
        """Get punch statistics for a fighter"""
        return dict(self.punch_counts[track_id])
    
    def cleanup_history(self, active_track_ids):
        """Remove history for inactive tracks"""
        all_keys = set(self.pose_history.keys()) | set(self.punch_counts.keys())
        inactive_tracks = set(all_keys) - set(active_track_ids)
        
        for track_id in inactive_tracks:
            if track_id in self.pose_history:
                del self.pose_history[track_id]
            if track_id in self.velocity_history:
                del self.velocity_history[track_id]
            if track_id in self.punch_counts:
                del self.punch_counts[track_id]
            if track_id in self.last_punch_frame:
                del self.last_punch_frame[track_id]
            if track_id in self.detection_buffer:
                del self.detection_buffer[track_id]

class MMAFighterDetector:
    """Handles fighter detection and validation logic"""
    
    def __init__(self, conf_thresh=0.5, kp_conf_thresh=0.55, required_ratio=0.7):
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
    """Enhanced fighter tracking with exactly 2 fighters - UNIFIED VERSION"""
    
    def __init__(self, min_detection_seconds=0.5, fps=25):
        self.min_detection_seconds = min_detection_seconds
        self.fps = fps
        self.track_info = {}  # track_id -> track data
        self.player_mapping = {}  # UNIFIED player label mapping: track_id -> "Player 1" or "Player 2"
        self.assigned_players = set()  # Keep track of assigned player slots
        self.max_missed_frames = int(fps * 3)  # 3 seconds tolerance
        self.player_color = {"Player 1": None, "Player 2": None}  # HSV tuples for color anchors
    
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
            # Remove from player mapping if referee
            if track_id in self.player_mapping:
                player_label = self.player_mapping.pop(track_id)
                self.assigned_players.discard(player_label)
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
        """Assign Player 1 and Player 2 labels to top 2 eligible tracks - FIXED VERSION"""
        # Get eligible tracks sorted by activity
        eligible_tracks = [
            (track_id, info) for track_id, info in self.track_info.items()
            if info["eligible"] and not info.get("is_referee", False)  # Exclude referees
        ]
        
        # Sort by activity score (most active fighters)
        eligible_tracks.sort(key=lambda x: x[1]["activity_score"], reverse=True)
        
        # Reset assignments completely to avoid stale mappings
        self.player_mapping.clear()
        self.assigned_players.clear()
        
        # Assign Player 1 and Player 2 (up to 2 players)
        for i, (track_id, info) in enumerate(eligible_tracks[:2]):
            if i == 0:
                self.player_mapping[track_id] = "Player 1"
                self.assigned_players.add("Player 1")
                self.player_color["Player 1"] = info["color_signature"]
            elif i == 1:
                self.player_mapping[track_id] = "Player 2"
                self.assigned_players.add("Player 2")
                self.player_color["Player 2"] = info["color_signature"]
    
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
                player_label = self.player_mapping.pop(track_id)
                self.assigned_players.discard(player_label)
            del self.track_info[track_id]
        
        return len(to_delete)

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

class EnhancedVisualizer:
    """Enhanced visualizer with punch count display - FIXED VERSION"""
    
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
            color = self.colors.get(label, (0, 255, 0))  # Get specific player color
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
    
    def draw_punch_stats(self, frame, punch_detector, player_mapping):
        """Draw punch statistics for each player - FIXED VERSION"""
        y_offset = 200
        
        # Background panel for punch stats
        cv2.rectangle(frame, (10, y_offset-20), (400, y_offset+150), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, y_offset-20), (400, y_offset+150), (255, 255, 255), 2)
        
        # Title
        cv2.putText(frame, "PUNCH STATISTICS", (20, y_offset),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        y_pos = y_offset + 25
        
        # Sort players for consistent display (Player 1 first, then Player 2)
        player_label_order = ["Player 1", "Player 2"]
        player_ids = {v: k for k, v in player_mapping.items()}  # Reverse mapping: player_label -> track_id
        
        for player_label in player_label_order:
            track_id = player_ids.get(player_label)
            if track_id is not None:
                stats = punch_detector.get_punch_stats(track_id)
                
                # Player label with specific color
                color = self.colors.get(player_label, (255, 255, 255))
                cv2.putText(frame, f"{player_label}:", (20, y_pos),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Punch counts
                stats_text = f"Total: {stats['total']} | Jab: {stats['jab']} | Hook: {stats['hook']} | Upper: {stats['uppercut']}"
                cv2.putText(frame, stats_text, (20, y_pos + 20),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                y_pos += 45

class MMAFighterPipeline:
    """Main pipeline coordinator - FIXED VERSION"""
    
    def __init__(self, model_path='yolo11n-pose.pt', conf_thresh=0.5):
        # Initialize all components
        self.detector = MMAFighterDetector(conf_thresh=conf_thresh)
        self.attire_analyzer = AttireAnalyzer()
        self.tracker = FighterTracker()
        self.roi_manager = ROIManager()
        self.visualizer = EnhancedVisualizer()
        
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
                        # Don't update color signature for referees
                    else:
                        # Validate as potential fighter
                        is_valid, vis_ratio, reason = self.detector.is_valid_fighter(
                            kxy, kcf, box, W, H, self.roi_manager.get_roi()
                        )
                        
                        # Update attire history only for non-referees
                        self.attire_analyzer.update_color_signature(track_id, color_sig)
                    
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
        
        # Assign player labels
        self.tracker.assign_player_labels()
        
        # Cleanup stale tracks
        self.tracker.cleanup_stale_tracks(frame_count)
        
        return detections
    
    def draw_frame(self, frame, detections, frame_count, total_frames, punch_detector=None):
        """Draw all annotations on frame"""
        vis_frame = frame.copy()
        
        # Draw ROI
        self.visualizer.draw_roi(vis_frame, self.roi_manager.get_roi())
        
        # Draw detections - Show Player 1 and Player 2 distinctively
        fighter_count = 0
        for det in detections:
            track_id = det['track_id']
            
            # Only draw valid fighters that are assigned as players
            if self.tracker.is_eligible_fighter(track_id):
                player_label = self.tracker.get_player_label(track_id)
                
                if player_label:
                    label = player_label  # This will be "Player 1" or "Player 2"
                    status = "fighter"
                    fighter_count += 1
                    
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
        
        # Draw punch statistics using unified player mapping
        if punch_detector:
            self.visualizer.draw_punch_stats(vis_frame, punch_detector, self.tracker.player_mapping)
        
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
    parser = argparse.ArgumentParser(description="MMA Fighter Detection with Improved Punch Detection and Frame Saving")
    parser.add_argument('--model', type=str, default='yolo11n-pose.pt', help='YOLO model path')
    parser.add_argument('--source', type=str, default='fight_video.mp4', help='Video source')
    parser.add_argument('--conf', type=float, default=0.7, help='Detection confidence')
    parser.add_argument('--show', action='store_true', help='Display video')
    parser.add_argument('--save_video', action='store_true', help='Save output video')
    parser.add_argument('--save_dir', type=str, default='mma_output', help='Output directory')
    parser.add_argument('--interactive_roi', action='store_true', help='Interactive ROI selection')
    parser.add_argument('--save_punch_frames', action='store_true', help='Save frames when punches are detected')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Output directory: {os.path.abspath(args.save_dir)}")
    
    # Initialize pipeline
    pipeline = MMAFighterPipeline(model_path=args.model, conf_thresh=args.conf)
    
    # Initialize punch frame saver if requested
    punch_frame_saver = None
    if args.save_punch_frames:
        punch_frames_dir = os.path.join(args.save_dir, 'punch_frames')
        punch_frame_saver = PunchFrameSaver(save_dir=punch_frames_dir, max_frames=1000)
    
    # Open video
    source = 0 if args.source == '0' else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # Initialize improved punch detector
    punch_detector = ImprovedPunchDetector(window=20, fps=fps, velocity_thresh=8,
                                         extension_thresh=1.4, confirmation_frames=3)
    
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
    
    print("Starting MMA fighter detection with improved punch detection...")
    if args.save_punch_frames:
        print("Punch frame saving enabled!")
    print("=" * 70)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame
            detections = pipeline.process_frame(frame, frame_count)
            
            # Enhanced punch detection and skeleton visualization
            active_tracks = []
            for det in detections:
                track_id = det['track_id']
                active_tracks.append(track_id)
                
                if pipeline.tracker.is_eligible_fighter(track_id):
                    kxy, kcf = det['keypoints']
                    
                    # Update pose history for punch detection
                    punch_detector.update_history(track_id, kxy, frame_count)
                    
                    # Detect punches with improved algorithm
                    punch_type, velocity = punch_detector.detect_punch_pattern(track_id, frame_count)
                    
                    # Register confirmed punches
                    if punch_type is not None:
                        punch_detector.register_punch(track_id, punch_type, frame_count)
                        
                        # Console output for punch detection - Show specific player
                        player_label = pipeline.tracker.get_player_label(track_id) or f'Fighter_{track_id}'
                        stats = punch_detector.get_punch_stats(track_id)
                        print(f"Frame {frame_count}: {player_label} -> {punch_type} (Total: {stats['total']})")
                        
                        # Save punch frame if enabled
                        if punch_frame_saver:
                            punch_frame_saver.save_punch_frame(frame, detections, pipeline.tracker, 
                                                             frame_count, punch_type, player_label)
            
            # Cleanup inactive tracks
            punch_detector.cleanup_history(active_tracks)
            
            # Draw enhanced annotations with punch counts
            vis_frame = pipeline.draw_frame(frame, detections, frame_count, total_frames, punch_detector)
            
            # Draw skeleton for eligible fighters
            for det in detections:
                if pipeline.tracker.is_eligible_fighter(det['track_id']):
                    kxy, kcf = det['keypoints']
                    pts = np.array(kxy)
                    conf = np.array(kcf).reshape(-1)
                    
                    # Draw skeleton connections
                    skeleton_connections = [
                        (5, 6),   # Shoulders
                        (5, 7),   # Left shoulder-elbow
                        (7, 9),   # Left elbow-wrist
                        (6, 8),   # Right shoulder-elbow
                        (8, 10),  # Right elbow-wrist
                        (5, 11),  # Left shoulder-hip
                        (6, 12),  # Right shoulder-hip
                        (11, 12), # Hips
                        (11, 13), # Left hip-knee
                        (12, 14), # Right hip-knee
                        (13, 15), # Left knee-ankle
                        (14, 16)  # Right knee-ankle
                    ]
                    
                    # Draw skeleton lines
                    for start_idx, end_idx in skeleton_connections:
                        if (start_idx < len(pts) and end_idx < len(pts) and
                            conf[start_idx] > 0.5 and conf[end_idx] > 0.5):
                            start_pt = (int(pts[start_idx][0]), int(pts[start_idx][1]))
                            end_pt = (int(pts[end_idx][0]), int(pts[end_idx][1]))
                            cv2.line(vis_frame, start_pt, end_pt, (128, 255, 128), 2)
                    
                    # Draw keypoints as circles
                    for i, (px, py) in enumerate(pts):
                        if conf[i] > 0.5:
                            cv2.circle(vis_frame, (int(px), int(py)), 4, (255, 128, 0), -1)
            
            # Save video frame
            if writer is not None:
                writer.write(vis_frame)
            
            # Display
            if args.show:
                cv2.imshow("MMA Fighter Detection with Punch Counting", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):  # ESC or 'q'
                    break
            
            # Progress update every 100 frames - FIXED VERSION
            if frame_count % 100 == 0:
                active_fighters = sum(1 for d in detections if pipeline.tracker.is_eligible_fighter(d['track_id']))
                player_assignments = len(pipeline.tracker.player_mapping)
                
                print(f"\nFrame {frame_count}/{total_frames} - Active Fighters: {active_fighters}, Players: {player_assignments}")
                
                # Show unified player assignments and punch stats
                for track_id, player_label in pipeline.tracker.player_mapping.items():
                    stats = punch_detector.get_punch_stats(track_id)
                    print(f"  {player_label}: {stats['total']} total punches (J:{stats['jab']}, H:{stats['hook']}, U:{stats['uppercut']})")
                
                if punch_frame_saver:
                    print(f"  Punch frames saved: {punch_frame_saver.saved_count}")
    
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
        
        # Final punch statistics - UNIFIED VERSION
        print(f"\n" + "="*70)
        print(f"✓ Processing complete!")
        print(f"✓ Frames processed: {frame_count}")
        print(f"✓ Final player assignments: {dict(pipeline.tracker.player_mapping)}")
        
        if punch_frame_saver:
            print(f"✓ Punch frames saved: {punch_frame_saver.saved_count}")
            print(f"✓ Punch frames directory: {punch_frame_saver.save_dir}")
        
        print(f"\nFINAL PUNCH STATISTICS:")
        print("-" * 40)
        
        # Show unified player assignments only
        for track_id, player_label in pipeline.tracker.player_mapping.items():
            stats = punch_detector.get_punch_stats(track_id)
            print(f"{player_label}:")
            print(f"  Total Punches: {stats['total']}")
            print(f"  Jabs: {stats['jab']}")
            print(f"  Hooks: {stats['hook']}")
            print(f"  Uppercuts: {stats['uppercut']}")
            print()

if __name__ == "__main__":
    main()
