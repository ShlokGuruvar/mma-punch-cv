import argparse
import time
from collections import deque
import os
import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans
import math


class MMAFighterDetector:
    """Handles fighter detection and validation logic"""
    
    def __init__(self, conf_thresh=0.5, kp_conf_thresh=0.5, required_ratio=0.7):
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



class AttireAnalyzerWithKMeans:
    """Analyzes fighter attire for identification using K-Means clustering for dominant color extraction"""
    
    def __init__(self):
        self.color_history = {}  # track_id -> color signature
    
    def extract_shorts_color_kmeans(self, frame, kpt_xy, kpt_conf, box_xyxy, k=3):
        """Extract dominant color from shorts region using K-Means clustering"""
        try:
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
                    return self._extract_dominant_color_kmeans(shorts_region, k)
            
            # Fallback: use lower portion of bounding box
            x1, y1, x2, y2 = map(int, box_xyxy)
            lower_region = frame[int(y1 + (y2-y1)*0.6):int(y2-10), x1:x2]
            
            if lower_region.size > 0:
                return self._extract_dominant_color_kmeans(lower_region, k)
                
        except Exception as e:
            print(f"K-Means color extraction error: {e}")
            
        return (0, 0)  # Default color signature
    
    def _extract_dominant_color_kmeans(self, region, k=3):
        """Apply K-Means clustering to extract dominant color from region"""
        try:
            # Reshape the image to be a list of pixels
            pixels = region.reshape(-1, 3)
            
            # Convert BGR to RGB for better clustering
            pixels_rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)
            pixels_rgb = pixels_rgb.reshape(-1, 3)
            
            # Filter out very dark pixels (likely shadows/noise)
            brightness = np.mean(pixels_rgb, axis=1)
            valid_pixels = pixels_rgb[brightness > 30]  # Remove very dark pixels
            
            if len(valid_pixels) < k:
                # Not enough valid pixels, fallback to all pixels
                valid_pixels = pixels_rgb
            
            # Use K-Means to find the 'k' most common color groups
            kmeans = KMeans(n_clusters=min(k, len(valid_pixels)), n_init=10, random_state=42)
            kmeans.fit(valid_pixels)
            
            # Get the biggest group (cluster) - most frequent color
            cluster_counts = np.bincount(kmeans.labels_)
            dominant_cluster_idx = np.argmax(cluster_counts)
            dominant_color_rgb = kmeans.cluster_centers_[dominant_cluster_idx]
            
            # Convert dominant color back to HSV for consistency with original code
            dominant_color_bgr = np.uint8([[dominant_color_rgb[::-1]]])  # RGB to BGR
            dominant_color_hsv = cv2.cvtColor(dominant_color_bgr, cv2.COLOR_BGR2HSV)[0][0]
            
            return (int(dominant_color_hsv[0]), int(dominant_color_hsv[1]))
            
        except Exception as e:
            print(f"K-Means clustering error: {e}")
            return (0, 0)
    
    def extract_color_palette_kmeans(self, region, k=5):
        """Extract full color palette using K-Means (useful for more detailed analysis)"""
        try:
            pixels_rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB).reshape(-1, 3)
            
            # Filter out very dark pixels
            brightness = np.mean(pixels_rgb, axis=1)
            valid_pixels = pixels_rgb[brightness > 30]
            
            if len(valid_pixels) < k:
                valid_pixels = pixels_rgb
            
            kmeans = KMeans(n_clusters=min(k, len(valid_pixels)), n_init=10, random_state=42)
            kmeans.fit(valid_pixels)
            
            # Get colors and their frequencies
            cluster_counts = np.bincount(kmeans.labels_)
            colors = kmeans.cluster_centers_
            
            # Sort by frequency
            sorted_indices = np.argsort(cluster_counts)[::-1]
            sorted_colors = colors[sorted_indices]
            sorted_counts = cluster_counts[sorted_indices]
            
            # Convert to HSV for consistency
            color_palette = []
            for color_rgb in sorted_colors:
                color_bgr = np.uint8([[color_rgb[::-1]]])
                color_hsv = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2HSV)[0][0]
                color_palette.append((int(color_hsv[0]), int(color_hsv[1])))
            
            return color_palette, sorted_counts
            
        except Exception as e:
            print(f"Color palette extraction error: {e}")
            return [(0, 0)], [1]
    
    def detect_clothing_coverage_kmeans(self, frame, kpt_xy, kpt_conf, box_xyxy, k=4):
        """Enhanced clothing detection using K-Means for better skin/clothing separation"""
        try:
            x1, y1, x2, y2 = map(int, box_xyxy)
            person_region = frame[y1:y2, x1:x2]
            
            if person_region.size == 0:
                return False
            
            # Use K-Means to cluster colors in the person region
            pixels_rgb = cv2.cvtColor(person_region, cv2.COLOR_BGR2RGB).reshape(-1, 3)
            
            # Apply K-Means clustering
            kmeans = KMeans(n_clusters=min(k, len(pixels_rgb)), n_init=10, random_state=42)
            kmeans.fit(pixels_rgb)
            
            # Analyze clusters to identify skin vs clothing
            cluster_centers = kmeans.cluster_centers_
            cluster_counts = np.bincount(kmeans.labels_)
            
            skin_pixels = 0
            total_pixels = len(pixels_rgb)
            
            for i, center in enumerate(cluster_centers):
                # Convert cluster center to HSV for skin detection
                center_bgr = np.uint8([[center[::-1]]])
                center_hsv = cv2.cvtColor(center_bgr, cv2.COLOR_BGR2HSV)[0][0]
                
                # Enhanced skin color detection in HSV
                h, s, v = center_hsv
                is_skin = ((0 <= h <= 20) or (160 <= h <= 180)) and (20 <= s <= 200) and (50 <= v <= 255)
                
                if is_skin:
                    skin_pixels += cluster_counts[i]
            
            skin_percentage = skin_pixels / total_pixels if total_pixels > 0 else 0
            
            # Referees typically have <25% skin showing (full clothes)
            # Fighters have >35% skin showing (shorts/sports attire)
            return skin_percentage < 0.25  # Likely fully clothed (referee)
            
        except Exception as e:
            print(f"K-Means clothing coverage error: {e}")
            return False
    
    def update_color_signature(self, track_id, color_signature):
        """Update color history for track"""
        if track_id not in self.color_history:
            self.color_history[track_id] = []
        
        self.color_history[track_id].append(color_signature)
        
        # Keep only recent colors (last 30 frames)
        if len(self.color_history[track_id]) > 30:
            self.color_history[track_id].pop(0)
    
    def get_stable_color_kmeans(self, track_id, stability_threshold=5):
        """Get most consistent color for a track using K-Means on color history"""
        if track_id not in self.color_history or not self.color_history[track_id]:
            return (0, 0)
        
        colors = self.color_history[track_id]
        if len(colors) < stability_threshold:
            return colors[-1]
        
        try:
            # Apply K-Means to recent color history to find stable color
            recent_colors = np.array(colors[-15:])  # Last 15 frames
            
            if len(recent_colors) >= 3:
                kmeans = KMeans(n_clusters=min(3, len(recent_colors)), n_init=10, random_state=42)
                kmeans.fit(recent_colors)
                
                # Find most frequent cluster
                cluster_counts = np.bincount(kmeans.labels_)
                stable_cluster_idx = np.argmax(cluster_counts)
                stable_color = kmeans.cluster_centers_[stable_cluster_idx]
                
                return (int(stable_color[0]), int(stable_color[1]))
            else:
                # Use median for small samples
                h_values = [c[0] for c in colors[-10:]]
                s_values = [c[1] for c in colors[-10:]]
                return (int(np.median(h_values)), int(np.median(s_values)))
                
        except Exception as e:
            print(f"Stable color K-Means error: {e}")
            return colors[-1]



class FighterTracker:
    """Enhanced fighter tracking with exactly 2 fighters"""
    
    def __init__(self, min_detection_seconds=3.0, fps=25):
        self.min_detection_seconds = min_detection_seconds
        self.fps = fps
        self.track_info = {}  # track_id -> track data
        self.player_mapping = {}  # track_id -> "Player 1" or "Player 2"
        self.assigned_players = set()  # Keep track of assigned player slots
        self.max_missed_frames = int(fps * 3)  # 3 seconds tolerance
    
    def update_track(self, track_id, current_frame, is_valid_fighter, color_signature):
        """Update tracking information"""
        if track_id not in self.track_info:
            self.track_info[track_id] = {
                "first_frame": current_frame,
                "last_frame": current_frame,
                "eligible": False,
                "valid_count": 0,
                "color_signature": color_signature,
                "activity_score": 0
            }
        
        info = self.track_info[track_id]
        info["last_frame"] = current_frame
        info["color_signature"] = color_signature
        
        if is_valid_fighter:
            info["valid_count"] += 1
            info["activity_score"] += 1
        
        # Check eligibility (consistent detection over time)
        elapsed_seconds = (current_frame - info["first_frame"]) / max(self.fps, 1)
        if not info["eligible"] and elapsed_seconds >= self.min_detection_seconds and info["valid_count"] >= 10:
            info["eligible"] = True
    
    def assign_player_labels(self):
        """Assign Player 1 and Player 2 labels to top 2 eligible tracks"""
        # Get eligible tracks sorted by activity
        eligible_tracks = [
            (track_id, info) for track_id, info in self.track_info.items() 
            if info["eligible"]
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
        
        # Assign new players
        for i, (track_id, info) in enumerate(eligible_tracks[:2]):
            if track_id not in self.player_mapping:
                # Assign available player slot
                if "Player 1" not in self.assigned_players:
                    self.player_mapping[track_id] = "Player 1"
                    self.assigned_players.add("Player 1")
                elif "Player 2" not in self.assigned_players:
                    self.player_mapping[track_id] = "Player 2"
                    self.assigned_players.add("Player 2")
    
    def get_player_label(self, track_id):
        """Get player label for track"""
        return self.player_mapping.get(track_id, None)
    
    def is_eligible_fighter(self, track_id):
        """Check if track is eligible fighter"""
        return self.track_info.get(track_id, {}).get("eligible", False)
    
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
            "Pending": (0, 165, 255),      # Orange
            "Referee": (0, 0, 255),       # Red
            "Invalid": (128, 128, 128)     # Gray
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
    """Main pipeline coordinator with K-Means color analysis"""
    
    def __init__(self, model_path='yolo11x-pose.pt', conf_thresh=0.5):
        # Initialize all components
        self.detector = MMAFighterDetector(conf_thresh=conf_thresh)
        self.attire_analyzer = AttireAnalyzerWithKMeans()  # K-Means version
        self.tracker = FighterTracker()
        self.roi_manager = ROIManager()
        self.visualizer = Visualizer()
        
        # Load model
        self.model = YOLO(model_path)
        print(f"Loaded model with K-Means color analysis: {model_path}")
        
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
        """Process single frame with K-Means color analysis"""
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
                
                # Process each detection with K-Means analysis
                for i in range(min(len(boxes_xyxy), len(kpt_xy), len(kpt_conf), len(track_ids))):
                    track_id = int(track_ids[i])
                    box = boxes_xyxy[i]
                    kxy = kpt_xy[i]
                    kcf = kpt_conf[i]
                    
                    # Validate fighter
                    is_valid, vis_ratio, reason = self.detector.is_valid_fighter(
                        kxy, kcf, box, W, H, self.roi_manager.get_roi()
                    )
                    
                    # Analyze attire using K-Means clustering
                    color_sig = self.attire_analyzer.extract_shorts_color_kmeans(frame, kxy, kcf, box, k=3)
                    is_clothed = self.attire_analyzer.detect_clothing_coverage_kmeans(frame, kxy, kcf, box, k=4)
                    
                    # Update attire history
                    self.attire_analyzer.update_color_signature(track_id, color_sig)
                    
                    # Exclude referees (fully clothed)
                    if is_clothed:
                        is_valid = False
                        reason = "referee_detected"
                    
                    # Update tracker
                    self.tracker.update_track(track_id, frame_count, is_valid, color_sig)
                    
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
                player_label = self.tracker.get_player_label(track_id)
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
    parser = argparse.ArgumentParser(description="MMA Fighter Detection Pipeline with K-Means")
    parser.add_argument('--model', type=str, default='yolo11x-pose.pt', help='YOLO model path')
    parser.add_argument('--source', type=str, default='fight_video.mp4', help='Video source')
    parser.add_argument('--conf', type=float, default=0.25, help='Detection confidence')
    parser.add_argument('--show', action='store_true', help='Display video')
    parser.add_argument('--save_video', action='store_true', help='Save output video')
    parser.add_argument('--save_dir', type=str, default='mma_output_k-means', help='Output directory')
    parser.add_argument('--interactive_roi', action='store_true', help='Interactive ROI selection')
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.save_dir, exist_ok=True)
    print(f"Output directory: {os.path.abspath(args.save_dir)}")
    
    # Initialize pipeline with K-Means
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
    if args.save_video:
        writer, output_path = setup_video_writer(args.save_dir, W, H, fps)
    
    # Reset video to start
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    frame_count = 0
    print("Starting MMA fighter detection with K-Means clustering...")
    print("=" * 60)
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process frame with K-Means analysis
            detections = pipeline.process_frame(frame, frame_count)
            
            # Draw annotations
            vis_frame = pipeline.draw_frame(frame, detections, frame_count, total_frames)
            
            # Save video frame
            if writer is not None:
                writer.write(vis_frame)
            
            # Display
            if args.show:
                cv2.imshow("MMA Fighter Detection with K-Means", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q')):  # ESC or 'q'
                    break
            
            # Progress update
            if frame_count % 100 == 0:
                active_fighters = sum(1 for d in detections if pipeline.tracker.is_eligible_fighter(d['track_id']))
                player_assignments = len(pipeline.tracker.player_mapping)
                print(f"Frame {frame_count}/{total_frames} - Active Fighters: {active_fighters}, Players: {player_assignments}")
    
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



if __name__ == "__main__":
    main()
