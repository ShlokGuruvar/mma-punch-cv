import cv2
import numpy as np


class Visualizer:
    """Professional game-style visualization with broadcast quality animations"""
    
    def __init__(self):
        # Professional color scheme
        self.colors = {
            "Player 1": (0, 255, 0),     # Green
            "Player 2": (255, 0, 0),     # Blue  
            "Pending": (0, 165, 255),    # Orange
            "Referee": (0, 0, 255),      # Red
            "Invalid": (128, 128, 128)   # Gray
        }
        
        # Professional gaming palette
        self.professional_colors = {
            "background": (26, 26, 26),        # Dark background
            "primary": (0, 255, 136),          # Matrix green
            "secondary": (255, 107, 53),       # Orange accent
            "tertiary": (74, 144, 226),        # Blue highlight
            "text_primary": (255, 255, 255),   # White text
            "text_secondary": (189, 195, 199), # Gray text
            "panel_bg": (44, 62, 80, 204),     # Semi-transparent panels
            "success": (0, 212, 170),          # Success green
            "warning": (255, 217, 61),         # Warning yellow
            "danger": (255, 71, 87)            # Danger red
        }
        
        # Animation system
        self.animations = {}  # trackid -> animation_data
        self.strike_indicators = {}  # trackid -> strike_indicator_data
        self.combo_counters = {}  # trackid -> combo_data
        self.frame_count = 0
        
        # Strike type configuration
        self.strike_config = {
            "jab": {"color": (255, 165, 0), "icon": "JAB", "duration": 20},
            "cross": {"color": (220, 20, 60), "icon": "CROSS", "duration": 20},
            "hook": {"color": (255, 140, 0), "icon": "HOOK", "duration": 20},
            "uppercut": {"color": (138, 43, 226), "icon": "UPPER", "duration": 20}
        }
        
    def update_frame(self):
        """Update animation frame counter"""
        self.frame_count += 1
        self._update_animations()
    
    def _update_animations(self):
        """Update all active animations"""
        # Update strike indicators
        expired_strikes = []
        for track_id, indicator in self.strike_indicators.items():
            indicator['remaining_frames'] -= 1
            if indicator['remaining_frames'] <= 0:
                expired_strikes.append(track_id)
        
        for track_id in expired_strikes:
            del self.strike_indicators[track_id]
    
    def add_strike_indicator(self, track_id, strike_type, position):
        """Add professional strike indicator animation"""
        if strike_type.lower() in self.strike_config:
            config = self.strike_config[strike_type.lower()]
            self.strike_indicators[track_id] = {
                'type': strike_type,
                'color': config['color'],
                'icon': config['icon'],
                'position': position,
                'remaining_frames': config['duration'],
                'start_frame': self.frame_count
            }
    
    def update_combo_counter(self, track_id, combo_count):
        """Update combo counter for player"""
        self.combo_counters[track_id] = {
            'count': combo_count,
            'last_update': self.frame_count
        }
    
    def draw_professional_panel(self, frame, x, y, width, height, title="", alpha=0.8):
        """Draw professional-style semi-transparent panel"""
        # Create overlay for transparency
        overlay = frame.copy()
        
        # Draw rounded rectangle background
        cv2.rectangle(overlay, (x, y), (x + width, y + height), 
                     self.professional_colors["panel_bg"][:3], -1)
        
        # Apply transparency
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        
        # Draw border
        cv2.rectangle(frame, (x, y), (x + width, y + height), 
                     self.professional_colors["primary"], 2)
        
        # Draw title if provided
        if title:
            cv2.putText(frame, title, (x + 10, y + 25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, 
                       self.professional_colors["text_primary"], 2)
    
    def draw_strike_indicators(self, frame):
        """Draw professional strike indicators with animations"""
        for track_id, indicator in self.strike_indicators.items():
            # Calculate animation progress
            elapsed = self.frame_count - indicator['start_frame']
            progress = elapsed / self.strike_config[indicator['type'].lower()]['duration']
            
            # Smooth scale animation (bounce effect)
            if progress < 0.3:
                scale = 0.8 + (progress / 0.3) * 0.4  # 0.8 -> 1.2
            elif progress < 0.7:
                scale = 1.2 - ((progress - 0.3) / 0.4) * 0.2  # 1.2 -> 1.0
            else:
                scale = 1.0 - ((progress - 0.7) / 0.3) * 0.1  # 1.0 -> 0.9
            
            # Alpha fade
            alpha = max(0, 1.0 - progress)
            
            x, y = indicator['position']
            
            # Draw strike badge
            badge_width = int(120 * scale)
            badge_height = int(30 * scale)
            
            # Background with alpha
            overlay = frame.copy()
            cv2.rectangle(overlay, (x - badge_width//2, y - badge_height//2),
                         (x + badge_width//2, y + badge_height//2),
                         indicator['color'], -1)
            cv2.addWeighted(overlay, alpha * 0.8, frame, 1 - alpha * 0.8, 0, frame)
            
            # Border
            cv2.rectangle(frame, (x - badge_width//2, y - badge_height//2),
                         (x + badge_width//2, y + badge_height//2),
                         (255, 255, 255), 2)
            
            # Text
            text_color = tuple(int(c * alpha) for c in (255, 255, 255))
            cv2.putText(frame, indicator['icon'], (x - len(indicator['icon']) * 6, y + 8),
                       cv2.FONT_HERSHEY_DUPLEX, 0.8 * scale, text_color, 2)
    
    def draw_combo_counter(self, frame, x, y, combo_count):
        """Draw professional combo counter"""
        if combo_count <= 1:
            return
        
        # Combo multiplier colors
        if combo_count >= 5:
            color = self.professional_colors["danger"]
            prefix = "COMBO x"
        elif combo_count >= 3:
            color = self.professional_colors["warning"]
            prefix = "COMBO x"
        else:
            color = self.professional_colors["success"]
            prefix = "x"
        
        # Draw combo indicator
        combo_text = f"{prefix}{combo_count}"
        text_size = cv2.getTextSize(combo_text, cv2.FONT_HERSHEY_DUPLEX, 1.0, 2)[0]
        
        # Background panel
        panel_width = text_size[0] + 20
        panel_height = text_size[1] + 15
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (x, y), (x + panel_width, y + panel_height),
                     (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Border
        cv2.rectangle(frame, (x, y), (x + panel_width, y + panel_height), color, 2)
        
        # Text
        cv2.putText(frame, combo_text, (x + 10, y + text_size[1] + 8),
                   cv2.FONT_HERSHEY_DUPLEX, 1.0, color, 2)
    
    def draw_power_meter(self, frame, x, y, power_level, max_power=5):
        """Draw horizontal power meter for strike intensity"""
        bar_width = 150
        bar_height = 15
        
        # Background
        cv2.rectangle(frame, (x, y), (x + bar_width, y + bar_height),
                     (50, 50, 50), -1)
        
        # Fill based on power level
        fill_width = int((power_level / max_power) * bar_width)
        
        # Gradient color based on power
        if power_level <= 2:
            color = self.professional_colors["success"]
        elif power_level <= 3:
            color = self.professional_colors["warning"]
        else:
            color = self.professional_colors["danger"]
        
        cv2.rectangle(frame, (x, y), (x + fill_width, y + bar_height), color, -1)
        
        # Border
        cv2.rectangle(frame, (x, y), (x + bar_width, y + bar_height),
                     self.professional_colors["text_primary"], 1)
        
        # Power level text
        cv2.putText(frame, f"PWR: {power_level:.1f}", (x + bar_width + 10, y + 12),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                   self.professional_colors["text_primary"], 1)
    
    def draw_professional_stats_panel(self, frame, track_id, punch_stats, x, y):
        """Draw comprehensive stats panel for a fighter"""
        panel_width = 250
        panel_height = 120
        
        # Draw main panel
        self.draw_professional_panel(frame, x, y, panel_width, panel_height, 
                                   f"Fighter {track_id}")
        
        # Stats content
        stats_y = y + 45
        line_height = 18
        
        # Total punches
        total_text = f"Total: {punch_stats.get('total', 0)}"
        cv2.putText(frame, total_text, (x + 15, stats_y),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                   self.professional_colors["text_primary"], 1)
        
        # Individual punch types with color coding
        punch_types = [
            ('jab', 'J', self.strike_config['jab']['color']),
            ('cross', 'C', self.strike_config['cross']['color']),
            ('hook', 'H', self.strike_config['hook']['color']),
            ('uppercut', 'U', self.strike_config['uppercut']['color'])
        ]
        
        for i, (punch_type, letter, color) in enumerate(punch_types):
            count = punch_stats.get(punch_type, 0)
            text = f"{letter}: {count}"
            text_x = x + 15 + (i * 55)
            text_y = stats_y + line_height
            
            cv2.putText(frame, text, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    def draw_keypoints(self, frame, kpt_xy, kpt_conf, color, conf_thresh=0.5):
        """Draw pose keypoints with enhanced styling"""
        conf = np.array(kpt_conf).reshape(-1)
        pts = np.array(kpt_xy)
        
        for i in range(min(len(conf), len(pts))):
            if conf[i] > conf_thresh:
                px, py = int(pts[i][0]), int(pts[i][1])
                # Larger, more visible keypoints
                cv2.circle(frame, (px, py), 4, color, -1)
                cv2.circle(frame, (px, py), 5, (255, 255, 255), 1)  # White border
    
    def draw_detection(self, frame, box_xyxy, kpt_xy, kpt_conf, label, status, 
                      visibility_ratio, punch_stats=None):
        """Enhanced detection drawing with professional gaming style"""
        x1, y1, x2, y2 = map(int, box_xyxy)
        
        # Color and thickness based on status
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
        
        # Enhanced bounding box with corner accents
        # Main box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
        
        # Corner accents for players
        if "Player" in label:
            corner_length = 20
            corner_thickness = 4
            
            # Top-left corner
            cv2.line(frame, (x1, y1), (x1 + corner_length, y1), color, corner_thickness)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_length), color, corner_thickness)
            
            # Top-right corner  
            cv2.line(frame, (x2 - corner_length, y1), (x2, y1), color, corner_thickness)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_length), color, corner_thickness)
            
            # Bottom corners
            cv2.line(frame, (x1, y2 - corner_length), (x1, y2), color, corner_thickness)
            cv2.line(frame, (x1, y2), (x1 + corner_length, y2), color, corner_thickness)
            
            cv2.line(frame, (x2 - corner_length, y2), (x2, y2), color, corner_thickness)
            cv2.line(frame, (x2, y2 - corner_length), (x2, y2), color, corner_thickness)
        
        # Professional label background
        label_text = f"{label} ({visibility_ratio*100:.0f}%)"
        text_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 2)[0]
        
        # Label background
        label_bg_height = text_size[1] + 10
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1 - label_bg_height), 
                     (x1 + text_size[0] + 15, y1), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame)
        
        # Label text
        cv2.putText(frame, label_text, (x1 + 8, y1 - 8), 
                   cv2.FONT_HERSHEY_DUPLEX, 0.6, color, 2)
        
        # Professional stats panel for players
        if punch_stats and "Player" in label:
            stats_x = x2 + 10
            stats_y = y1
            self.draw_professional_stats_panel(frame, label.split()[-1], 
                                             punch_stats, stats_x, stats_y)
        
        # Enhanced keypoints
        self.draw_keypoints(frame, kpt_xy, kpt_conf, color)
    
    def draw_roi(self, frame, roi_polygon):
        """Draw ROI with enhanced styling"""
        if roi_polygon is not None:
            # Thicker, more visible ROI
            cv2.polylines(frame, [roi_polygon], True, (255, 255, 0), 3)
            
            # Add corner markers
            for point in roi_polygon:
                cv2.circle(frame, tuple(point), 8, (255, 255, 0), -1)
                cv2.circle(frame, tuple(point), 10, (0, 0, 0), 2)
    
    def draw_stats(self, frame, frame_count, total_frames, fps, fighter_count, tracker_stats):
        """Enhanced stats display with professional gaming HUD"""
        # Main HUD panel
        hud_width = 400
        hud_height = 100
        hud_x = frame.shape[1] - hud_width - 20
        hud_y = 20
        
        self.draw_professional_panel(frame, hud_x, hud_y, hud_width, hud_height, "FIGHT ANALYTICS")
        
        # Stats content with better formatting
        stats_content = [
            f"FPS: {fps:.1f}",
            f"Frame: {frame_count}/{total_frames}",
            f"Active Fighters: {fighter_count}",
            f"Tracked Objects: {len(tracker_stats)}"
        ]
        
        # Progress bar for video progress
        progress = frame_count / max(total_frames, 1)
        progress_width = hud_width - 40
        progress_x = hud_x + 20
        progress_y = hud_y + 70
        
        # Progress background
        cv2.rectangle(frame, (progress_x, progress_y), 
                     (progress_x + progress_width, progress_y + 8),
                     (50, 50, 50), -1)
        
        # Progress fill
        fill_width = int(progress * progress_width)
        cv2.rectangle(frame, (progress_x, progress_y),
                     (progress_x + fill_width, progress_y + 8),
                     self.professional_colors["primary"], -1)
        
        # Stats text
        for i, text in enumerate(stats_content):
            text_x = hud_x + 20 + (i % 2) * 180
            text_y = hud_y + 35 + (i // 2) * 20
            cv2.putText(frame, text, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                       self.professional_colors["text_primary"], 1)
