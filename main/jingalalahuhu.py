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

#modules
from robustPunchDetector import RobustPunchDetector
from MMAFighterDetector import MMAFighterDetector
# from MMAFighterDetector2 import MMAFighterDetector
from AttireAnalyzer import AttireAnalyzer


# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FighterTracker:
    """Enhanced fighter tracking with exactly 2 fighters"""
    
    def __init__(self, min_detection_seconds=0.5, fps=30):
        self.min_detection_seconds = min_detection_seconds
        self.fps = fps
        self.track_info = {}
        self.player_mapping = {}
        self.assigned_players = set()
        self.max_missed_frames = int(fps * 3)
        self.player_color = {"Player 1": None, "Player 2": None}
        self.color_owner = {}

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
        
        if is_referee:
            info["is_referee"] = True
            info["eligible"] = False
            return
        
        if not info.get("is_referee", False) and is_valid_fighter:
            info["valid_count"] += 1
            info["activity_score"] += 1
        
        elapsed_seconds = (current_frame - info["first_frame"]) / max(self.fps, 1)
        if not info["eligible"] and elapsed_seconds >= self.min_detection_seconds and info["valid_count"] >= 10:
            info["eligible"] = True

    def assign_player_labels(self):
        """Assign Player 1 and Player 2 labels to top 2 eligible tracks"""
        eligible_tracks = [
            (track_id, info) for track_id, info in self.track_info.items()
            if info["eligible"] and not info.get("is_referee", False)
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
        cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 0, 0), -1)  # Changed to black fill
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
    
    def draw_minimal_detection(self, frame, box_xyxy, kpt_xy, kpt_conf, player_label, track_id,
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
        label_text = f"{track_id} {player_label if player_label else "Fighter"}"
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
        self.attire_analyzer = AttireAnalyzer()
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
        self.punch_detector = RobustPunchDetector(fps=30)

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
                tracker='botsort.yaml'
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
        # if self.roi_manager.get_roi() is not None:
        #     cv2.polylines(vis_frame, [self.roi_manager.get_roi()], True, (255, 255, 0), 2)
        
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
                self.visualizer.draw_minimal_detection(vis_frame, box, kxy, kcf, player_label, track_id)
                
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
        else:
            # Empty stats for Player 1
            track_id = None
            punch_stats = {
                'total': 0,
                'ppm_10s': 0.0,
                'ppm_overall': 0.0,
                'combo_count': 0,
                'jab': 0,
                'cross': 0,
                'hook': 0,
                'uppercut': 0,
                'left': 0,
                'right': 0
            }
            self.visualizer.draw_professional_stats_panel(vis_frame, track_id, "Player 1", punch_stats, 20, 100)
        
        if "Player 2" in player_panels:
            track_id, punch_stats = player_panels["Player 2"]
            panel_x = vis_frame.shape[1] - 300
            self.visualizer.draw_professional_stats_panel(vis_frame, track_id, "Player 2", punch_stats, 20, 400)
        else:
            # Empty stats for Player 1
            track_id = None
            punch_stats = {
                'total': 0,
                'ppm_10s': 0.0,
                'ppm_overall': 0.0,
                'combo_count': 0,
                'jab': 0,
                'cross': 0,
                'hook': 0,
                'uppercut': 0,
                'left': 0,
                'right': 0
            }
            panel_x = vis_frame.shape[1] - 300
            self.visualizer.draw_professional_stats_panel(vis_frame, track_id, "Player 2", punch_stats, 20, 400)
        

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
    parser.add_argument('--conf', type=float, default=0.2, help='Detection confidence')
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

