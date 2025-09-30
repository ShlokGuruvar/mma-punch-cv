import cv2
import numpy as np


class AttireAnalyzer:
    """Analyzes fighter attire for identification and referee exclusion"""
    
    def __init__(self):
        self.color_history = {}  # track_id -> color signature

    def extract_shorts_color(self, frame, kpt_xy, kpt_conf, box_xyxy):
        """Extract dominant color from shorts region"""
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
                
                hip_y = int((pts[11][1] + pts[12][1]) / 2) if len(pts) > 12 else int(box_xyxy[1] + (box_xyxy[3] - box_xyxy[1]) * 0.6)
                knee_y = int((pts[13][1] + pts[14][1]) / 2) if len(pts) > 14 else int(box_xyxy[3] - (box_xyxy[3] - box_xyxy[1]) * 0.2)
                
                x1, y1, x2, y2 = map(int, box_xyxy)
                shorts_region = frame[max(0, hip_y):min(frame.shape[0], knee_y),
                                   max(0, x1):min(frame.shape[1], x2)]
                
                if shorts_region.size > 0:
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
        return (0, 0)

    def detect_clothing_coverage(self, frame, kpt_xy, kpt_conf, box_xyxy):
        """Enhanced referee detection with stricter thresholds"""
        try:
            x1, y1, x2, y2 = map(int, box_xyxy)
            person_region = frame[y1:y2, x1:x2]
            
            if person_region.size == 0:
                return False
            
            hsv = cv2.cvtColor(person_region, cv2.COLOR_BGR2HSV)
            
            # Enhanced skin color ranges
            lower_skin1 = np.array([0, 20, 70])
            upper_skin1 = np.array([20, 255, 255])
            lower_skin2 = np.array([160, 20, 70])
            upper_skin2 = np.array([180, 255, 255])
            
            skin_mask1 = cv2.inRange(hsv, lower_skin1, upper_skin1)
            skin_mask2 = cv2.inRange(hsv, lower_skin2, upper_skin2)
            skin_mask = cv2.bitwise_or(skin_mask1, skin_mask2)
            
            skin_pixels = np.sum(skin_mask > 0)
            total_pixels = skin_mask.size
            skin_percentage = skin_pixels / total_pixels if total_pixels > 0 else 0
            
            # Referees typically have < 15% skin showing
            return skin_percentage < 0.15
            
        except Exception as e:
            print(f"Clothing coverage error: {e}")
            return False

    def update_color_signature(self, track_id, color_signature):
        """Update color history for track"""
        if track_id not in self.color_history:
            self.color_history[track_id] = []
        self.color_history[track_id].append(color_signature)
        
        if len(self.color_history[track_id]) > 10:
            self.color_history[track_id].pop(0)

    def get_stable_color(self, track_id):
        """Get most consistent color for a track"""
        if track_id not in self.color_history or not self.color_history[track_id]:
            return (0, 0)
        
        colors = self.color_history[track_id]
        if len(colors) >= 5:
            h_values = [c[0] for c in colors[-10:]]
            s_values = [c[1] for c in colors[-10:]]
            return (int(np.median(h_values)), int(np.median(s_values)))
        return colors[-1]
    
"""
Below are three self-contained patterns with code and detailed explanations for stabilizing a fighter’s color signature: a dual-window strategy, a weighted-recency estimator, and a hybrid that fuses both. All snippets assume color_signature is a tuple like (h_bin, s_bin) or a small vector; examples treat hue and saturation separately to handle circular hue correctly.

Dual-window strategy (short + long buffers)
Purpose: React quickly to real changes (short window) while keeping a stable anchor for identity and re-ID (long window).

Code:

python
from collections import deque
import numpy as np

class ColorMemoryDualWindow:
    def __init__(self, short_len=30, long_len=300):
        self.short_hist = {}  # track_id -> deque of recent colors
        self.long_hist = {}   # track_id -> deque of long-term colors
        self.short_len = short_len
        self.long_len = long_len

    def _get_deque(self, store, track_id, maxlen):
        if track_id not in store:
            store[track_id] = deque(maxlen=maxlen)
        return store[track_id]

    def update(self, track_id, color_signature):
        dq_s = self._get_deque(self.short_hist, track_id, self.short_len)
        dq_l = self._get_deque(self.long_hist, track_id, self.long_len)
        dq_s.append(color_signature)
        dq_l.append(color_signature)

    @staticmethod
    def circular_median_hue(h_list, bins=60):
        # Build histogram over hue bins (0..bins-1), return argmax bin as robust “median-like” mode
        if len(h_list) == 0:
            return None
        hist = np.bincount(np.asarray(h_list) % bins, minlength=bins)
        return int(np.argmax(hist))

    @staticmethod
    def median_s(s_list):
        if len(s_list) == 0:
            return None
        return int(np.median(s_list))

    def short_estimate(self, track_id):
        dq = self.short_hist.get(track_id, [])
        if not dq:
            return None
        h_vals = [c[0] for c in dq]
        s_vals = [c[1] for c in dq]
        h_mode = self.circular_median_hue(h_vals)  # fast adaptation
        s_med = self.median_s(s_vals)
        return (h_mode, s_med)

    def long_estimate(self, track_id):
        dq = self.long_hist.get(track_id, [])
        if not dq:
            return None
        h_vals = [c[0] for c in dq]
        s_vals = [c[1] for c in dq]
        h_mode = self.circular_median_hue(h_vals)  # stable identity
        s_med = self.median_s(s_vals)
        return (h_mode, s_med)

    def fused_decision(self, track_id, alpha=0.7, bins=60):
        "
        Fuse short and long estimates; alpha biases toward short for responsiveness.
        For hue (circular), blend by picking the hue closer to short and within a delta.
        "
        s_est = self.short_estimate(track_id)
        l_est = self.long_estimate(track_id)
        if s_est is None:
            return l_est
        if l_est is None:
            return s_est
        h_s, s_s = s_est
        h_l, s_l = l_est

        # For hue, prefer short if disagreement is moderate; otherwise long acts as sanity check
        def circular_dist(a, b):
            d = abs(a - b) % bins
            return min(d, bins - d)

        if circular_dist(h_s, h_l) <= 5:  # close agreement
            h_fused = h_s
        else:
            # pick the one with higher saturation (often more reliable) or bias by alpha
            h_fused = h_s if alpha >= 0.5 else h_l

        s_fused = int(alpha * s_s + (1 - alpha) * s_l)
        return (h_fused, s_fused)
How it works:

Maintains two bounded deques per track: short (e.g., 30) and long (e.g., 300).

Short estimate uses a hue mode (histogram argmax) and saturation median for quick adaptation.

Long estimate provides stability for re-identification and drift resistance.

fused_decision uses the short estimate when both are close; otherwise, falls back to rules favoring reliability.

When to use:

Real-time tracking where camera lighting changes and partial occlusions occur, but stable identity across angle changes is important.

Weighted recency (exponential smoothing)
Purpose: Allow new observations to influence the estimate quickly without discarding long-term memory. Uses exponential smoothing on hue (circular) and saturation.

Code:

python
import math

class ColorMemoryEWMA:
    def __init__(self, alpha_h=0.3, alpha_s=0.3, hue_bins=60):
        self.alpha_h = alpha_h  # higher => faster adaptation
        self.alpha_s = alpha_s
        self.hue_bins = hue_bins
        # State per track_id
        self.h_cos = {}  # EWMA of cos(theta)
        self.h_sin = {}  # EWMA of sin(theta)
        self.s_ewm = {}  # EWMA of saturation

    def _angle_from_bin(self, h_bin):
        # Map bin in [0..bins-1] to angle in radians on circle [0..2π)
        return 2.0 * math.pi * (h_bin % self.hue_bins) / self.hue_bins

    def _bin_from_angle(self, angle):
        # Map angle back to bin
        angle = angle % (2.0 * math.pi)
        return int(round((angle / (2.0 * math.pi)) * self.hue_bins)) % self.hue_bins

    def update(self, track_id, color_signature):
        h_bin, s_val = color_signature
        theta = self._angle_from_bin(h_bin)
        c, s = math.cos(theta), math.sin(theta)

        # Hue EWMA on unit circle
        c_prev = self.h_cos.get(track_id, c)
        s_prev = self.h_sin.get(track_id, s)
        c_new = (1 - self.alpha_h) * c_prev + self.alpha_h * c
        s_new = (1 - self.alpha_h) * s_prev + self.alpha_h * s
        self.h_cos[track_id], self.h_sin[track_id] = c_new, s_new

        # Saturation EWMA
        s_prev_lin = self.s_ewm.get(track_id, s_val)
        s_new_lin = (1 - self.alpha_s) * s_prev_lin + self.alpha_s * s_val
        self.s_ewm[track_id] = s_new_lin

    def estimate(self, track_id):
        if track_id not in self.h_cos or track_id not in self.h_sin:
            return None
        angle = math.atan2(self.h_sin[track_id], self.h_cos[track_id])
        h_est = self._bin_from_angle(angle)
        s_est = int(round(self.s_ewm.get(track_id, 0)))
        return (h_est, s_est)
How it works:

Converts hue-bin to an angle on the unit circle; performs EWMA on cos and sin to respect circular topology.

Converts smoothed angle back to a hue-bin.

Applies a standard EWMA to saturation.

alpha_h and alpha_s control responsiveness; higher alpha = faster adaptation.

When to use:

Continuous streams where lighting drifts and the system should adapt smoothly without oscillation.

Hybrid: dual-window + weighted recency
Purpose: Get the best of both. Maintain short/long windows for robust statistics, but also keep exponentially smoothed estimates for rapid local responsiveness. Fuse them adaptively.

Code:

python
from collections import deque
import numpy as np
import math

class ColorMemoryHybrid:
    def __init__(self, short_len=30, long_len=300, alpha_h=0.25, alpha_s=0.25, hue_bins=60):
        self.short = deque(maxlen=short_len)
        self.long = deque(maxlen=long_len)
        self.hue_bins = hue_bins

        # EWMA state
        self.alpha_h = alpha_h
        self.alpha_s = alpha_s
        self.h_cos = None
        self.h_sin = None
        self.s_ewm = None

    def _angle_from_bin(self, h_bin):
        return 2.0 * math.pi * (h_bin % self.hue_bins) / self.hue_bins

    def _bin_from_angle(self, angle):
        angle = angle % (2.0 * math.pi)
        return int(round((angle / (2.0 * math.pi)) * self.hue_bins)) % self.hue_bins

    def _circular_mode(self, h_list):
        if not h_list:
            return None
        hist = np.bincount(np.asarray(h_list) % self.hue_bins, minlength=self.hue_bins)
        return int(np.argmax(hist))

    def _median(self, x):
        if not x:
            return None
        return int(np.median(x))

    def update(self, color_signature):
        h_bin, s_val = color_signature
        self.short.append((h_bin, s_val))
        self.long.append((h_bin, s_val))

        theta = self._angle_from_bin(h_bin)
        c, s = math.cos(theta), math.sin(theta)

        if self.h_cos is None:
            # initialize EWMA state
            self.h_cos, self.h_sin = c, s
            self.s_ewm = s_val
        else:
            self.h_cos = (1 - self.alpha_h) * self.h_cos + self.alpha_h * c
            self.h_sin = (1 - self.alpha_h) * self.h_sin + self.alpha_h * s
            self.s_ewm = (1 - self.alpha_s) * self.s_ewm + self.alpha_s * s_val

    def short_estimate(self):
        if not self.short:
            return None
        h_vals = [h for h, _ in self.short]
        s_vals = [s for _, s in self.short]
        return (self._circular_mode(h_vals), self._median(s_vals))

    def long_estimate(self):
        if not self.long:
            return None
        h_vals = [h for h, _ in self.long]
        s_vals = [s for _, s in self.long]
        return (self._circular_mode(h_vals), self._median(s_vals))

    def ewma_estimate(self):
        if self.h_cos is None:
            return None
        angle = math.atan2(self.h_sin, self.h_cos)
        h_est = self._bin_from_angle(angle)
        s_est = int(round(self.s_ewm))
        return (h_est, s_est)

    def fused_estimate(self, w_short=0.5, w_long=0.2, w_ewma=0.3, agree_thresh=5):
        "
        Fuse three estimates. If short and long agree (within agree_thresh bins),
        bias toward EWMA for quickness; otherwise let long anchor the decision.
        "
        s_est = self.short_estimate()
        l_est = self.long_estimate()
        e_est = self.ewma_estimate()

        # Fallbacks
        if s_est is None and l_est is None:
            return e_est
        if l_est is None and e_est is None:
            return s_est
        if s_est is None and e_est is None:
            return l_est

        # Use available estimates
        candidates = [x for x in [s_est, l_est, e_est] if x is not None]
        if len(candidates) == 1:
            return candidates[0]

        # Resolve hue with agreement logic
        def cdist(a, b):
            d = abs(a - b) % self.hue_bins
            return min(d, self.hue_bins - d)

        # Defaults
        h_s, s_s = s_est if s_est else (None, None)
        h_l, s_l = l_est if l_est else (None, None)
        h_e, s_e = e_est if e_est else (None, None)

        if h_s is not None and h_l is not None and cdist(h_s, h_l) <= agree_thresh:
            # Short and long agree: favor EWMA for responsiveness, but keep consensus hue
            h_final = h_s
            s_final = int(round(w_short * s_s + w_long * s_l + w_ewma * (s_e if s_e is not None else s_s)))
        else:
            # Disagreement: anchor on long, adjust toward EWMA slightly
            if h_l is not None and h_e is not None and cdist(h_l, h_e) <= agree_thresh:
                h_final = h_l
            else:
                # pick the one with higher saturation (confidence proxy)
                pick = max([(h_s, s_s), (h_l, s_l), (h_e, s_e)], key=lambda t: -1 if t[0] is None else (t[1] if t[1] is not None else -1))
                h_final = pick[0] if pick[0] is not None else (h_l if h_l is not None else h_s)

            # Saturation blend with stronger weight on long-term stability
            s_candidates = [v for v in [s_s, s_l, s_e] if v is not None]
            s_final = int(round(0.2 * (s_s if s_s is not None else 0) +
                                0.6 * (s_l if s_l is not None else 0) +
                                0.2 * (s_e if s_e is not None else 0)))

        return (h_final, s_final)
How it works:

Maintains short and long buffers for robust statistics, plus EWMA for recency.

If short and long agree, locks hue to their consensus and lets EWMA influence saturation for responsiveness.

If they disagree, anchors on long to prevent drift, nudged by EWMA if it also supports the long estimate.

Provides graceful fallbacks if some estimates are unavailable.

Integration tips

Outlier rejection: Before update, compare new hue to current estimate; if circular distance > threshold, either downweight alpha or require K consistent frames before accepting the shift.

Confidence gating: Use saturation as a proxy for confidence; downweight frames with very low saturation or very low brightness in the ROI.

Region multiplexing: Maintain separate memories for shorts_color and gloves_color and fuse them for identity; gloves often have high saturation and can disambiguate close shorts hues.

Recommended starting parameters

Dual-window: short_len=30, long_len=300; fused alpha=0.7 when close.

EWMA: alpha_h=0.25–0.35, alpha_s=0.25–0.35.

Hybrid: agree_thresh=5 hue bins when using 60 hue bins; weights w_short=0.5, w_long=0.2, w_ewma=0.3.

These three approaches can be plugged directly into the existing attire analysis: call update(...) per frame after extracting the shorts color, and query the chosen estimate (short_estimate/long_estimate/estimate/fused_estimate) wherever a stable color is needed for tracking or re-identification."""