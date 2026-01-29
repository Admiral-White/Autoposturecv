"""
Constants for AutoPostureCV system
"""

# MediaPipe landmark indices
JOINT_INDICES = {
    'nose': 0,
    'left_eye_inner': 1,
    'left_eye': 2,
    'left_eye_outer': 3,
    'right_eye_inner': 4,
    'right_eye': 5,
    'right_eye_outer': 6,
    'left_ear': 7,
    'right_ear': 8,
    'mouth_left': 9,
    'mouth_right': 10,
    'left_shoulder': 11,
    'right_shoulder': 12,
    'left_elbow': 13,
    'right_elbow': 14,
    'left_wrist': 15,
    'right_wrist': 16,
    'left_pinky': 17,
    'right_pinky': 18,
    'left_index': 19,
    'right_index': 20,
    'left_thumb': 21,
    'right_thumb': 22,
    'left_hip': 23,
    'right_hip': 24,
    'left_knee': 25,
    'right_knee': 26,
    'left_ankle': 27,
    'right_ankle': 28,
    'left_heel': 29,
    'right_heel': 30,
    'left_foot_index': 31,
    'right_foot_index': 32
}

# Ergonomic thresholds (degrees)
ANGLE_THRESHOLDS = {
    'neck': {
        'neutral': (0, 15),
        'moderate': (15, 30),
        'high': (30, 45),
        'extreme': (45, 180)
    },
    'trunk': {
        'neutral': (0, 20),
        'moderate': (20, 45),
        'high': (45, 60),
        'extreme': (60, 180)
    },
    'upper_arms': {
        'neutral': (0, 20),
        'moderate': (20, 45),
        'high': (45, 90),
        'extreme': (90, 180)
    }
}

# Movement speed thresholds (degrees/second)
VELOCITY_THRESHOLDS = {
    'neck': {
        'slow': (0, 15),
        'moderate': (15, 30),
        'fast': (30, 999)
    },
    'trunk': {
        'slow': (0, 20),
        'moderate': (20, 40),
        'fast': (40, 999)
    },
    'upper_arms': {
        'slow': (0, 30),
        'moderate': (30, 60),
        'fast': (60, 999)
    }
}

# RULA scoring tables (simplified)
RULA_SCORING = {
    'trunk': {
        (0, 20): 1,
        (20, 45): 2,
        (45, 60): 3,
        (60, 180): 4
    },
    'neck': {
        (0, 15): 1,
        (15, 30): 2,
        (30, 45): 3,
        (45, 180): 4
    },
    'arms': {
        (0, 45): 1,
        (45, 90): 2,
        (90, 180): 3
    }
}

# REBA scoring tables (simplified)
REBA_SCORING = {
    'trunk': {
        (0, 20): 1,
        (20, 45): 2,
        (45, 60): 3,
        (60, 180): 4
    },
    'neck': {
        (0, 20): 1,
        (20, 45): 2,
        (45, 180): 3
    },
    'legs': {
        'balanced': 1,
        'unbalanced': 2
    }
}

# RAMP-specific thresholds (independent of RULA/REBA)
RAMP_THRESHOLDS = {
    'neck_flexion': {
        'acceptable': (0, 20),      # Level 1: Green
        'low_risk': (20, 45),       # Level 2: Yellow  
        'medium_risk': (45, 60),    # Level 3: Orange
        'high_risk': (60, 90),      # Level 4: Red
        'very_high_risk': (90, 180) # Level 5: Dark Red
    },
    'trunk_flexion': {
        'acceptable': (0, 20),
        'low_risk': (20, 45),
        'medium_risk': (45, 60),
        'high_risk': (60, 90),
        'very_high_risk': (90, 180)
    },
    'arm_elevation': {
        'acceptable': (0, 45),
        'low_risk': (45, 90),
        'medium_risk': (90, 135),
        'high_risk': (135, 160),
        'very_high_risk': (160, 180)
    },
    'duration_thresholds': {
        'short': (0, 10),           # < 10% of time
        'moderate': (10, 25),       # 10-25% of time
        'long': (25, 50),           # 25-50% of time
        'very_long': (50, 100)      # > 50% of time
    },
    'frequency_thresholds': {
        'low': (0, 2),              # < 2 times per minute
        'moderate': (2, 4),         # 2-4 times per minute
        'high': (4, 999)            # > 4 times per minute
    }
}

# RAMP risk scoring matrix
RAMP_RISK_MATRIX = {
    'level_1': {'score': 1, 'name': 'Acceptable', 'color': 'green'},
    'level_2': {'score': 2, 'name': 'Low Risk', 'color': 'yellow'},
    'level_3': {'score': 3, 'name': 'Medium Risk', 'color': 'orange'},
    'level_4': {'score': 4, 'name': 'High Risk', 'color': 'red'},
    'level_5': {'score': 5, 'name': 'Very High Risk', 'color': 'darkred'}
}

# Time proportion analysis thresholds
TIME_PROPORTION_THRESHOLDS = [20, 30, 45, 60]

# Percentile levels for analysis
PERCENTILE_LEVELS = [50, 90, 95]

# Biomechanical joint pairs for angle calculation
JOINT_PAIRS = {
    'neck': ('shoulder_center', 'nose'),
    'trunk': ('hip_center', 'shoulder_center'),
    'left_arm': ('left_shoulder', 'left_elbow'),
    'right_arm': ('right_shoulder', 'right_elbow')
}