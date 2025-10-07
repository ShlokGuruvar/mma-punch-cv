import numpy as np


class PunchValidator:
    """Validates that detected patterns are actual punches"""
    
    def __init__(self):
        self.false_positive_threshold = 0.3

    def validate(self, punch_candidate, track_id, poses):
        """Multi-stage validation"""
        if punch_candidate['confidence'] < 0.45:
            return False
        if not self._validate_movement_magnitude(punch_candidate):
            return False
        if not self._validate_direction_consistency(punch_candidate):
            return False
        if not self._validate_biomechanics(punch_candidate):
            return False
        return True

    def _validate_movement_magnitude(self, candidate):
        """Check if movement magnitude is sufficient for a punch"""
        features = candidate['features']
        punch_type = candidate['type']
        hand = candidate['hand']
        
        if f'{hand}_velocity' in features and len(features[f'{hand}_velocity']) > 0:
            max_velocity = np.max(features[f'{hand}_velocity'])
            min_velocities = {'jab': 15, 'cross': 20, 'hook': 18, 'uppercut': 12}
            return max_velocity > min_velocities.get(punch_type, 15)
        return False

    def _validate_direction_consistency(self, candidate):
        """Check if movement direction is consistent with punch type"""
        features = candidate['features']
        punch_type = candidate['type']
        hand = candidate['hand']
        
        if f'{hand}_direction' not in features or len(features[f'{hand}_direction']) == 0:
            return False
        
        try:
            directions = features[f'{hand}_direction']
            mean_direction = np.mean(directions, axis=0)
            
            if punch_type == 'jab':
                return abs(mean_direction[0]) > 0.3
            elif punch_type == 'hook':
                return abs(mean_direction[0]) > 0.5
            elif punch_type == 'uppercut':
                return mean_direction[1] < -0.3
            return True
        except Exception:
            return False

    def _validate_biomechanics(self, candidate):
        """Check biomechanical plausibility"""
        features = candidate['features']
        hand = candidate['hand']
        
        try:
            if f'{hand}_elbow_angle' in features:
                elbow_angles = features[f'{hand}_elbow_angle']
                if len(elbow_angles) > 0:
                    angle_change = np.max(elbow_angles) - np.min(elbow_angles)
                    return angle_change > 0.3
            return True
        except Exception:
            return False