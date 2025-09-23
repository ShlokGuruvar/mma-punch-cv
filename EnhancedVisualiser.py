
# Enhanced Visualizer Class with Professional Animations and Effects
import cv2
import numpy as np
import math
import random
from collections import deque, defaultdict
import time

class ParticleSystem:
    """Particle system for impact effects and visual flair"""
    def __init__(self):
        self.particles = []

    def add_explosion(self, center, intensity=10, particle_type='punch'):
        """Add explosive particle effect for punch impacts"""
        for _ in range(intensity):
            angle = random.uniform(0, 2 * math.pi)
            speed = random.uniform(2, 8)

            if particle_type == 'punch':
                color = (random.randint(200, 255), random.randint(100, 200), 0)
                life = random.uniform(15, 30)
            elif particle_type == 'spark':
                color = (255, 255, random.randint(100, 255))
                life = random.uniform(10, 20)
            else:
                color = (random.randint(100, 255), random.randint(100, 255), random.randint(100, 255))
                life = random.uniform(20, 40)

            self.particles.append({
                'pos': list(center),
                'vel': [math.cos(angle) * speed, math.sin(angle) * speed],
                'life': life,
                'max_life': life,
                'color': color,
                'size': random.uniform(1, 3)
            })

    def update_and_draw(self, frame):
        """Update particle physics and render"""
        for particle in self.particles[:]:
            # Update position
            particle['pos'][0] += particle['vel'][0]
            particle['pos'][1] += particle['vel'][1]

            # Apply gravity and friction
            particle['vel'][1] += 0.2  # Gravity
            particle['vel'][0] *= 0.98  # Air resistance
            particle['vel'][1] *= 0.98

            # Fade out
            particle['life'] -= 1
            if particle['life'] <= 0:
                self.particles.remove(particle)
                continue

            # Draw particle with alpha
            alpha = particle['life'] / particle['max_life']
            color = tuple(int(c * alpha) for c in particle['color'])
            size = int(particle['size'] * alpha)

            if size > 0:
                cv2.circle(frame, tuple(map(int, particle['pos'])), size, color, -1)

class EnhancedVisualizer:
    """Professional broadcast-quality visualizer with animations"""

    def __init__(self):
        # Base colors
        self.colors = {
            "Player 1": (0, 255, 0),      # Green
            "Player 2": (255, 0, 0),      # Blue  
            "Pending": (0, 165, 255),     # Orange
            "Referee": (0, 0, 255),       # Red
            "Invalid": (128, 128, 128)    # Gray
        }

        # Animation states
        self.animation_frames = {}
        self.pulse_counter = 0
        self.trail_history = defaultdict(lambda: deque(maxlen=20))
        self.particle_system = ParticleSystem()
        self.punch_effects = {}  # track_id -> effect data
        self.hud_alpha = 0.0
        self.hud_target_alpha = 1.0
        self.transition_progress = 0.0

        # Performance metrics
        self.performance_data = defaultdict(lambda: deque(maxlen=100))

        # Activity heatmap
        self.activity_heatmap = None
        self.heatmap_decay = 0.95

        # UI animations
        self.ui_elements = {}
        self.text_animations = {}

        # Fighter-specific trails
        self.fighter_trails = defaultdict(lambda: deque(maxlen=30))

    def update_animation_state(self, frame_count):
        """Update global animation state"""
        self.pulse_counter += 1

        # Smooth HUD alpha transition
        self.hud_alpha += (self.hud_target_alpha - self.hud_alpha) * 0.1

        # Update text animations
        for key, anim in list(self.text_animations.items()):
            anim['progress'] += anim['speed']
            if anim['progress'] >= 1.0:
                del self.text_animations[key]

        # Update particle system
        self.particle_system.update_and_draw(frame_count if isinstance(frame_count, np.ndarray) else None)

    def draw_gradient_rect(self, frame, pt1, pt2, color1, color2, alpha=1.0):
        """Draw rectangle with gradient fill"""
        x1, y1 = pt1
        x2, y2 = pt2

        overlay = frame.copy()

        # Create gradient
        height = y2 - y1
        for i in range(height):
            ratio = i / max(height - 1, 1)
            color = tuple(int(c1 * (1 - ratio) + c2 * ratio) for c1, c2 in zip(color1, color2))
            cv2.line(overlay, (x1, y1 + i), (x2, y1 + i), color, 1)

        # Blend with original
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    def draw_glowing_border(self, frame, region, color, intensity=3):
        """Draw glowing border effect"""
        x1, y1, x2, y2 = region

        # Multiple border layers for glow
        for i in range(intensity, 0, -1):
            alpha = 0.3 * (intensity - i + 1) / intensity
            thickness = i
            glow_color = tuple(int(c * alpha) for c in color)
            cv2.rectangle(frame, (x1-i, y1-i), (x2+i, y2+i), glow_color, thickness)

    def draw_animated_bbox(self, frame, box, color, status, confidence=1.0, track_id=None):
        """Enhanced animated bounding boxes with multiple effects"""
        x1, y1, x2, y2 = map(int, box)

        # Pulsing effect based on status
        if status == "fighter":
            pulse = abs(math.sin(self.pulse_counter * 0.15)) * 0.5 + 0.5
            thickness = int(3 + pulse * 2)

            # Glow effect for active fighters
            self.draw_glowing_border(frame, (x1, y1, x2, y2), color, intensity=4)

        elif status == "pending":
            # Breathing effect for pending fighters
            pulse = abs(math.sin(self.pulse_counter * 0.1)) * 0.3 + 0.7
            thickness = int(2 + pulse)
            color = tuple(int(c * pulse) for c in color)

        else:
            thickness = 2

        # Main bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # Animated corner brackets for fighters
        if status == "fighter":
            corner_len = 20
            corner_thickness = thickness + 1

            # Top-left
            cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, corner_thickness)
            cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, corner_thickness)

            # Top-right  
            cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, corner_thickness)
            cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, corner_thickness)

            # Bottom-left
            cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, corner_thickness)
            cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, corner_thickness)

            # Bottom-right
            cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, corner_thickness)
            cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, corner_thickness)

    def draw_motion_trails(self, frame, track_id, current_pos, fighter_color):
        """Draw smooth motion trails with fade effect"""
        self.fighter_trails[track_id].append(current_pos)

        if len(self.fighter_trails[track_id]) > 1:
            trail_points = list(self.fighter_trails[track_id])

            # Create gradient trail
            for i in range(1, len(trail_points)):
                alpha = i / len(trail_points)
                thickness = max(1, int(alpha * 4))

                trail_color = tuple(int(c * alpha * 0.7) for c in fighter_color)

                cv2.line(frame, tuple(map(int, trail_points[i-1])), 
                        tuple(map(int, trail_points[i])), trail_color, thickness)

    def draw_punch_impact_effect(self, frame, punch_location, punch_type, track_id):
        """Advanced animated impact effects for different punch types"""

        # Add particles based on punch type
        if punch_type in ['jab', 'cross']:
            self.particle_system.add_explosion(punch_location, 12, 'punch')
            self.draw_speed_lines(frame, punch_location, 'horizontal', punch_type)
        elif punch_type == 'hook':
            self.particle_system.add_explosion(punch_location, 15, 'punch')
            self.draw_speed_lines(frame, punch_location, 'curved', punch_type)
        elif punch_type == 'uppercut':
            self.particle_system.add_explosion(punch_location, 18, 'spark')
            self.draw_speed_lines(frame, punch_location, 'vertical', punch_type)

        # Draw expanding rings
        for radius in range(5, 35, 5):
            alpha = 1.0 - (radius / 35.0)
            ring_color = (0, int(255 * alpha), int(200 * alpha))
            cv2.circle(frame, punch_location, radius, ring_color, 2)

    def draw_speed_lines(self, frame, center, direction, punch_type):
        """Draw speed lines for punch effects"""
        cx, cy = center

        if direction == 'horizontal':
            # Forward motion lines
            for i in range(5):
                length = 20 + i * 5
                offset_y = (i - 2) * 8
                start_point = (cx - length, cy + offset_y)
                end_point = (cx, cy + offset_y)
                cv2.line(frame, start_point, end_point, (255, 255, 0), 2)

        elif direction == 'curved':
            # Curved hook lines
            for i in range(6):
                angle = math.pi/3 + i * math.pi/12
                length = 25
                end_x = cx + int(length * math.cos(angle))
                end_y = cy + int(length * math.sin(angle))
                cv2.line(frame, center, (end_x, end_y), (255, 180, 0), 2)

        elif direction == 'vertical':
            # Upward motion lines
            for i in range(4):
                length = 15 + i * 8
                offset_x = (i - 1.5) * 6
                start_point = (cx + int(offset_x), cy + length)
                end_point = (cx + int(offset_x), cy)
                cv2.line(frame, start_point, end_point, (0, 255, 255), 3)

    def draw_professional_hud(self, frame, fighter_stats, match_info, frame_count):
        """Professional broadcast-style HUD overlay"""
        h, w = frame.shape[:2]

        # Animated HUD appearance
        if self.hud_alpha < 0.1:
            self.hud_target_alpha = 1.0

        # Semi-transparent overlay panels
        overlay = frame.copy()

        # Top stats bar with gradient
        self.draw_gradient_rect(overlay, (0, 0), (w, 80), (0, 0, 0), (40, 40, 40))

        # Fighter comparison cards
        if 'Player 1' in fighter_stats:
            self.draw_fighter_card(overlay, fighter_stats['Player 1'], (50, 20), 'left', 'Player 1')
        if 'Player 2' in fighter_stats:
            self.draw_fighter_card(overlay, fighter_stats['Player 2'], (w-350, 20), 'right', 'Player 2')

        # Center match timer and info
        self.draw_match_center_info(overlay, match_info, (w//2, 40))

        # Blend overlay
        cv2.addWeighted(overlay, self.hud_alpha * 0.8, frame, 1 - self.hud_alpha * 0.8, 0, frame)

    def draw_fighter_card(self, frame, stats, pos, alignment, player_name):
        """Animated fighter stat cards with professional styling"""
        x, y = pos
        card_w, card_h = 300, 50

        # Card background with gradient and glow
        self.draw_gradient_rect(frame, (x, y), (x + card_w, y + card_h), (60, 60, 60), (20, 20, 20))
        self.draw_glowing_border(frame, (x, y, x + card_w, y + card_h), self.colors[player_name], 2)

        # Player name with 3D effect
        name_pos = (x + 10, y + 25)
        self.draw_3d_text_effect(frame, player_name, name_pos, self.colors[player_name], 0.8)

        # Punch stats with icons
        stats_x = x + 150
        punch_types = ['jab', 'cross', 'hook', 'uppercut']
        punch_icons = ['J', 'C', 'H', 'U']

        for i, (punch_type, icon) in enumerate(zip(punch_types, punch_icons)):
            count = stats.get(punch_type, 0)
            icon_x = stats_x + i * 35

            # Animated counter with bounce effect
            if f"{player_name}_{punch_type}" in self.text_animations:
                bounce = abs(math.sin(self.text_animations[f"{player_name}_{punch_type}"]['progress'] * math.pi))
                scale = 1.0 + bounce * 0.3
            else:
                scale = 1.0

            # Draw icon background
            cv2.circle(frame, (icon_x, y + 30), 12, (100, 100, 100), -1)
            cv2.circle(frame, (icon_x, y + 30), 12, self.colors[player_name], 2)

            # Draw icon and count
            cv2.putText(frame, icon, (icon_x - 5, y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, str(count), (icon_x - 8, y + 50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, self.colors[player_name], 1)

    def add_punch_animation(self, player_name, punch_type):
        """Trigger animation for punch counter"""
        self.text_animations[f"{player_name}_{punch_type}"] = {
            'progress': 0.0,
            'speed': 0.15,
            'type': 'bounce'
        }

    def draw_match_center_info(self, frame, match_info, center_pos):
        """Draw central match information"""
        cx, cy = center_pos

        # Time display with digital style
        time_text = match_info.get('time', '00:00')
        round_text = f"ROUND {match_info.get('round', 1)}"

        # Background for time
        time_bg_w, time_bg_h = 120, 30
        time_bg = (cx - time_bg_w//2, cy - 15, cx + time_bg_w//2, cy + 15)
        self.draw_gradient_rect(frame, (time_bg[0], time_bg[1]), (time_bg[2], time_bg[3]), (0, 0, 0), (80, 80, 80))

        # Digital time display
        self.draw_digital_text(frame, time_text, (cx, cy), (0, 255, 0), 0.8)

        # Round info above
        cv2.putText(frame, round_text, (cx - 40, cy - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def draw_3d_text_effect(self, frame, text, pos, color, size=1.0):
        """3D text with shadow and depth"""
        x, y = pos
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Shadow layers for depth
        for offset in range(3, 0, -1):
            shadow_color = (20, 20, 20)
            cv2.putText(frame, text, (x + offset, y + offset), font, size, shadow_color, 2)

        # Main text with outline
        cv2.putText(frame, text, (x, y), font, size, (255, 255, 255), int(size * 3))
        cv2.putText(frame, text, (x, y), font, size, color, int(size * 2))

    def draw_digital_text(self, frame, text, pos, color, size=1.0):
        """Digital/LED style text display"""
        x, y = pos
        font = cv2.FONT_HERSHEY_SIMPLEX

        # Glow effect
        for i in range(3):
            alpha = 0.3 + i * 0.2
            glow_color = tuple(int(c * alpha) for c in color)
            thickness = 3 - i
            cv2.putText(frame, text, (x - len(text) * 10, y), font, size, glow_color, thickness)

    def draw_live_performance_graph(self, frame, performance_data, graph_type='fps'):
        """Live updating performance visualization"""
        if not performance_data:
            return

        graph_area = (50, frame.shape[0] - 150, 250, 80)
        x, y, w, h = graph_area

        # Graph background with gradient
        self.draw_gradient_rect(frame, (x, y), (x + w, y + h), (20, 20, 20), (40, 40, 40))
        cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 100, 100), 1)

        # Graph title
        title = f"{graph_type.upper()}"
        cv2.putText(frame, title, (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Plot data
        if len(performance_data) > 1:
            points = []
            data_list = list(performance_data)
            max_val = max(data_list) if data_list else 1
            min_val = min(data_list) if data_list else 0
            range_val = max_val - min_val if max_val != min_val else 1

            for i, value in enumerate(data_list[-w:]):
                px = x + i * (w / len(data_list[-w:]))
                py = y + h - int(((value - min_val) / range_val) * h)
                points.append((int(px), int(py)))

            # Draw smooth curve
            for i in range(1, len(points)):
                cv2.line(frame, points[i-1], points[i], (0, 255, 100), 2)

            # Current value indicator
            if points:
                current_val = data_list[-1]
                cv2.circle(frame, points[-1], 3, (0, 255, 255), -1)
                cv2.putText(frame, f"{current_val:.1f}", (points[-1][0] + 5, points[-1][1] - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

    def update_activity_heatmap(self, frame, activity_positions):
        """Update and draw activity heatmap"""
        h, w = frame.shape[:2]

        # Initialize heatmap if needed
        if self.activity_heatmap is None:
            self.activity_heatmap = np.zeros((h//4, w//4), dtype=np.float32)

        # Decay existing heat
        self.activity_heatmap *= self.heatmap_decay

        # Add new activity
        for pos in activity_positions:
            x, y = int(pos[0]//4), int(pos[1]//4)
            if 0 <= x < self.activity_heatmap.shape[1] and 0 <= y < self.activity_heatmap.shape[0]:
                cv2.circle(self.activity_heatmap, (x, y), 8, 1.0, -1)

        # Apply gaussian blur
        blurred = cv2.GaussianBlur(self.activity_heatmap, (15, 15), 0)

        # Convert to color and resize
        heatmap_colored = cv2.applyColorMap((blurred * 255).astype(np.uint8), cv2.COLORMAP_JET)
        heatmap_resized = cv2.resize(heatmap_colored, (w, h))

        # Blend with frame
        cv2.addWeighted(frame, 0.7, heatmap_resized, 0.3, 0, frame)

    def draw_enhanced_keypoints(self, frame, kpt_xy, kpt_conf, color, conf_thresh=0.5):
        """Enhanced keypoint visualization with connections and effects"""
        conf = np.array(kpt_conf).reshape(-1)
        pts = np.array(kpt_xy)

        # COCO skeleton connections
        skeleton = [
            [16, 14], [14, 12], [17, 15], [15, 13], [12, 13],  # legs
            [6, 12], [7, 13], [6, 7], [6, 8], [7, 9],         # torso and arms
            [8, 10], [9, 11], [2, 3], [1, 2], [1, 3],         # arms and face
            [2, 4], [3, 5], [4, 6], [5, 7]                    # face to shoulders
        ]

        # Draw skeleton connections first
        for connection in skeleton:
            pt1_idx, pt2_idx = connection[0] - 1, connection[1] - 1  # Convert to 0-based
            if (pt1_idx < len(conf) and pt2_idx < len(conf) and 
                conf[pt1_idx] >= conf_thresh and conf[pt2_idx] >= conf_thresh):
                pt1 = tuple(map(int, pts[pt1_idx]))
                pt2 = tuple(map(int, pts[pt2_idx]))

                # Draw connection with transparency
                alpha = min(conf[pt1_idx], conf[pt2_idx])
                line_color = tuple(int(c * alpha) for c in color)
                cv2.line(frame, pt1, pt2, line_color, 2)

        # Draw keypoints with enhanced styling
        for i in range(min(len(conf), len(pts))):
            if conf[i] >= conf_thresh:
                px, py = int(pts[i][0]), int(pts[i][1])

                # Pulsing effect based on confidence
                pulse = abs(math.sin(self.pulse_counter * 0.2)) * 0.3 + 0.7
                radius = int(4 * conf[i] * pulse)

                # Draw keypoint with glow
                cv2.circle(frame, (px, py), radius + 2, (0, 0, 0), -1)  # Shadow
                cv2.circle(frame, (px, py), radius, color, -1)          # Main point
                cv2.circle(frame, (px, py), radius, (255, 255, 255), 1) # Highlight

    def draw_enhanced_frame(self, frame, detections, punch_detections, frame_count, fighter_tracker, punch_detector):
        """Main enhanced drawing function that replaces your current draw_frame"""

        # Update animation state
        self.update_animation_state(frame_count)

        # Update particle system
        self.particle_system.update_and_draw(frame)

        # Collect activity positions for heatmap
        activity_positions = []

        # Enhanced fighter detection rendering
        for det in detections:
            track_id = det['track_id']

            # Get fighter info
            player_label = fighter_tracker.get_color_label(track_id) or fighter_tracker.get_player_label(track_id)
            is_eligible = fighter_tracker.is_eligible_fighter(track_id)

            # Determine status and styling
            if det['is_clothed']:
                status = "referee"
                color = self.colors["Referee"]
                label = f"Referee ID:{track_id}"
            elif is_eligible and player_label:
                status = "fighter"
                color = self.colors[player_label]
                label = player_label
            elif det['is_valid']:
                status = "pending"
                color = self.colors["Pending"]
                label = f"Pending ID:{track_id}"
            else:
                status = "invalid"
                color = self.colors["Invalid"]
                label = f"Invalid ID:{track_id}"

            # Motion trails for fighters
            if status == "fighter":
                center = ((det['box'][0] + det['box'][2]) / 2, (det['box'][1] + det['box'][3]) / 2)
                self.draw_motion_trails(frame, track_id, center, color)
                activity_positions.append(center)

            # Enhanced bounding boxes
            self.draw_animated_bbox(frame, det['box'], color, status, det['vis_ratio'], track_id)

            # Enhanced keypoints
            kxy, kcf = det['keypoints']
            self.draw_enhanced_keypoints(frame, kxy, kcf, color)

            # Professional stat overlays for fighters
            if status == "fighter":
                stats = punch_detector.get_punch_stats(track_id)
                self.draw_fighter_stats_overlay(frame, stats, det['box'], color, label)

        # Punch impact effects
        for track_id, punches in punch_detections.items():
            for punch in punches:
                # Calculate impact position (could be enhanced with actual hand tracking)
                impact_pos = self.calculate_impact_position(track_id, punch, detections)
                self.draw_punch_impact_effect(frame, impact_pos, punch['type'], track_id)

                # Add punch animation to HUD
                player_label = fighter_tracker.get_color_label(track_id) or fighter_tracker.get_player_label(track_id)
                if player_label:
                    self.add_punch_animation(player_label, punch['type'])

        # Professional HUD overlay
        fighter_stats = {}
        for track_id, player_label in fighter_tracker.player_mapping.items():
            fighter_stats[player_label] = punch_detector.get_punch_stats(track_id)

        match_info = {
            'time': self.format_time(frame_count),
            'round': 1,  # You can enhance this with actual round tracking
            'fps': len(self.performance_data['fps']) and self.performance_data['fps'][-1] or 0
        }

        self.draw_professional_hud(frame, fighter_stats, match_info, frame_count)

        # Activity heatmap
        if activity_positions:
            self.update_activity_heatmap(frame, activity_positions)

        # Performance graphs
        if self.performance_data['fps']:
            self.draw_live_performance_graph(frame, self.performance_data['fps'], 'fps')

        return frame

    def draw_fighter_stats_overlay(self, frame, stats, box, color, label):
        """Draw detailed stats overlay for individual fighters"""
        x1, y1, x2, y2 = map(int, box)

        # Label with visibility
        label_text = f"{label}"
        cv2.putText(frame, label_text, (x1, y1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Punch stats in compact format
        if stats and stats['total'] > 0:
            stats_y = y1 - 30
            stats_text = f"Punches: {stats['total']} (J:{stats['jab']} C:{stats['cross']} H:{stats['hook']} U:{stats['uppercut']})"

            # Background for better readability
            text_size = cv2.getTextSize(stats_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
            cv2.rectangle(frame, (x1-2, stats_y-15), (x1+text_size[0]+4, stats_y+5), (0, 0, 0), -1)
            cv2.putText(frame, stats_text, (x1, stats_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    def calculate_impact_position(self, track_id, punch, detections):
        """Calculate punch impact position based on hand tracking"""
        # Find the detection for this track_id
        for det in detections:
            if det['track_id'] == track_id:
                # Use hand keypoint if available, otherwise use bbox center
                kxy, kcf = det['keypoints']

                # COCO keypoint indices for wrists
                left_wrist_idx, right_wrist_idx = 9, 10

                if len(kcf) > max(left_wrist_idx, right_wrist_idx):
                    # Use the hand with higher confidence
                    left_conf = kcf[left_wrist_idx] if len(kcf) > left_wrist_idx else 0
                    right_conf = kcf[right_wrist_idx] if len(kcf) > right_wrist_idx else 0

                    if left_conf > right_conf and left_conf > 0.5:
                        return tuple(map(int, kxy[left_wrist_idx]))
                    elif right_conf > 0.5:
                        return tuple(map(int, kxy[right_wrist_idx]))

                # Fallback to bbox center
                box = det['box']
                return (int((box[0] + box[2]) / 2), int((box[1] + box[3]) / 2))

        # Default fallback
        return (100, 100)

    def format_time(self, frame_count, fps=25):
        """Format frame count as MM:SS"""
        total_seconds = frame_count // fps
        minutes = total_seconds // 60
        seconds = total_seconds % 60
        return f"{minutes:02d}:{seconds:02d}"

    def update_performance_data(self, fps_value):
        """Update performance tracking data"""
        self.performance_data['fps'].append(fps_value)

    # Legacy compatibility methods - these maintain compatibility with your existing code
    def draw_keypoints(self, frame, kpt_xy, kpt_conf, color, conf_thresh=0.5):
        """Legacy keypoint drawing - redirects to enhanced version"""
        self.draw_enhanced_keypoints(frame, kpt_xy, kpt_conf, color, conf_thresh)

    def draw_detection(self, frame, box_xyxy, kpt_xy, kpt_conf, label, status, visibility_ratio, punch_stats=None):
        """Legacy detection drawing - now uses enhanced styling"""
        color = self.colors.get(label, self.colors["Invalid"])

        # Use enhanced bbox
        self.draw_animated_bbox(frame, box_xyxy, color, status, visibility_ratio)

        # Enhanced keypoints
        self.draw_enhanced_keypoints(frame, kxt_xy, kpt_conf, color)

        # Enhanced stats overlay
        if punch_stats:
            self.draw_fighter_stats_overlay(frame, punch_stats, box_xyxy, color, label)

    def draw_roi(self, frame, roi_polygon):
        """Enhanced ROI visualization"""
        if roi_polygon is not None:
            # Animated ROI border
            pulse = abs(math.sin(self.pulse_counter * 0.05)) * 0.3 + 0.7
            color = (int(255 * pulse), int(255 * pulse), 0)

            cv2.polylines(frame, [roi_polygon], True, color, 2)

            # Semi-transparent fill
            overlay = frame.copy()
            cv2.fillPoly(overlay, [roi_polygon], (255, 255, 0))
            cv2.addWeighted(overlay, 0.1, frame, 0.9, 0, frame)

    def draw_stats(self, frame, frame_count, total_frames, fps, fighter_count, tracker_stats):
        """Enhanced statistics display"""
        # Update performance data
        self.update_performance_data(fps)

        # Stats with better styling
        stats_text = [
            f"FPS: {fps:.1f}",
            f"Frame: {frame_count}/{total_frames}",
            f"Active Fighters: {fighter_count}",
            f"Tracked Objects: {len(tracker_stats)}"
        ]

        # Background panel for stats
        panel_h = len(stats_text) * 30 + 20
        self.draw_gradient_rect(frame, (5, 5), (250, panel_h), (0, 0, 0), (40, 40, 40), 0.7)

        for i, text in enumerate(stats_text):
            y_pos = 30 + i * 30
            # Add shadow for better readability
            cv2.putText(frame, text, (12, y_pos + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            cv2.putText(frame, text, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
