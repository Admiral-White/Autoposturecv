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
    },
    # NEW: Elbow thresholds
    'elbows': {
        'neutral': (0, 60),      # 60-100° is ideal, but <60° is flexion
        'moderate': (60, 100),    # Ideal range
        'high': (100, 150),       # Extended beyond ideal
        'extreme': (150, 180)     # Fully extended
    },
    # NEW: Wrist thresholds
    'wrists': {
        'neutral': (-15, 15),     # Neutral within 15° flexion/extension
        'moderate': (15, 45),      # Moderate flexion
        'high': (45, 75),          # High flexion
        'extreme': (75, 180)       # Extreme flexion (also handle negative for extension)
    },
    # NEW: Hip thresholds
    'hips': {
        'neutral': (0, 30),        # Slight flexion while standing
        'moderate': (30, 60),      # Moderate flexion (sitting/leaning)
        'high': (60, 90),          # High flexion (bending)
        'extreme': (90, 180)       # Extreme flexion (deep bending)
    },
    # NEW: Knee thresholds
    'knees': {
        'neutral': (0, 10),        # Near full extension
        'moderate': (10, 30),      # Slight flexion
        'high': (30, 60),          # Moderate flexion
        'extreme': (60, 180)       # Deep flexion (squatting)
    },
    # NEW: Ankle thresholds
    'ankles': {
        'neutral': (-10, 20),      # Dorsiflexion (-) to plantarflexion (+)
        'moderate': (20, 30),      # Moderate plantarflexion
        'high': (30, 45),          # High plantarflexion
        'extreme': (45, 180)       # Extreme (also handle negative dorsiflexion)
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
    },
    # NEW: Elbow velocity thresholds
    'elbows': {
        'slow': (0, 45),
        'moderate': (45, 90),
        'fast': (90, 999)
    },
    # NEW: Wrist velocity thresholds
    'wrists': {
        'slow': (0, 60),
        'moderate': (60, 120),
        'fast': (120, 999)
    },
    # NEW: Hip velocity thresholds
    'hips': {
        'slow': (0, 20),
        'moderate': (20, 40),
        'fast': (40, 999)
    },
    # NEW: Knee velocity thresholds
    'knees': {
        'slow': (0, 30),
        'moderate': (30, 60),
        'fast': (60, 999)
    },
    # NEW: Ankle velocity thresholds
    'ankles': {
        'slow': (0, 45),
        'moderate': (45, 90),
        'fast': (90, 999)
    }
}

# RULA scoring tables (comprehensive)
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
    'upper_arms': {
        (0, 20): 1,
        (20, 45): 2,
        (45, 90): 3,
        (90, 180): 4
    },
    # NEW: Elbow scoring for RULA (forearm)
    'forearms': {
        (0, 60): 1,      # Highly flexed
        (60, 100): 2,    # Ideal range
        (100, 180): 3    # Extended
    },
    # NEW: Wrist scoring for RULA
    'wrists': {
        (-15, 15): 1,    # Neutral
        (15, 45): 2,     # Flexed
        (45, 180): 3,    # Highly flexed
        # Extension (negative angles)
        (-45, -15): 2,   # Extended
        (-180, -45): 3   # Highly extended
    },
    # Leg scoring (updated to be more detailed)
    'legs': {
        'supported': 1,      # Sitting, feet supported
        'standing': 1,       # Standing, balanced
        'unsupported': 2     # Unsupported, unbalanced
    }
}

# REBA scoring tables (comprehensive)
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
    'upper_arms': {
        (0, 20): 1,
        (20, 45): 2,
        (45, 90): 3,
        (90, 180): 4
    },
    # NEW: Lower arms (elbows) for REBA
    'lower_arms': {
        (0, 60): 1,      # Flexed
        (60, 100): 2,    # Ideal range
        (100, 180): 3    # Extended
    },
    # NEW: Wrists for REBA
    'wrists': {
        (-15, 15): 1,    # Neutral
        (15, 45): 2,     # Flexed
        (45, 180): 3,    # Highly flexed
        (-45, -15): 2,   # Extended
        (-180, -45): 3   # Highly extended
    },
    # NEW: Legs detailed scoring for REBA
    'legs': {
        'bilateral_weight_bearing': 1,    # Standing on both legs, walking
        'unilateral_weight_bearing': 2,    # Standing on one leg
        'kneeling': 3,                     # Kneeling posture
        'squatting': 4                      # Deep squatting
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
    # NEW: Elbow flexion for RAMP
    'elbow_flexion': {
        'acceptable': (60, 100),    # Ideal range
        'low_risk': (100, 135),     # Slightly extended
        'medium_risk': (135, 160),  # Extended
        'high_risk': (160, 180),    # Fully extended
        'very_high_risk': (0, 60)   # Deeply flexed
    },
    # NEW: Wrist posture for RAMP
    'wrist_posture': {
        'acceptable': (-15, 15),
        'low_risk': (15, 30),
        'medium_risk': (30, 45),
        'high_risk': (45, 60),
        'very_high_risk': (60, 180)
    },
    # NEW: Hip flexion for RAMP
    'hip_flexion': {
        'acceptable': (0, 30),
        'low_risk': (30, 60),
        'medium_risk': (60, 90),
        'high_risk': (90, 120),
        'very_high_risk': (120, 180)
    },
    # NEW: Knee flexion for RAMP
    'knee_flexion': {
        'acceptable': (0, 30),
        'low_risk': (30, 60),
        'medium_risk': (60, 90),
        'high_risk': (90, 120),
        'very_high_risk': (120, 180)
    },
    # NEW: Ankle posture for RAMP
    'ankle_posture': {
        'acceptable': (-10, 20),
        'low_risk': (20, 30),
        'medium_risk': (30, 45),
        'high_risk': (45, 60),
        'very_high_risk': (60, 180)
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

# COMPLETELY REVISED: Biomechanical joint pairs for angle calculation
# Now includes 3-point angles for all major joints
JOINT_PAIRS = {
    # 2-point angles (relative to vertical/horizontal)
    'neck': ('shoulder_center', 'nose'),  # Angle from vertical
    'trunk': ('hip_center', 'shoulder_center'),  # Angle from vertical

    # 3-point angles (joint flexion/extension)
    'left_elbow': ('left_shoulder', 'left_elbow', 'left_wrist'),
    'right_elbow': ('right_shoulder', 'right_elbow', 'right_wrist'),

    'left_wrist': ('left_elbow', 'left_wrist', 'left_index'),  # Using index as hand reference
    'right_wrist': ('right_elbow', 'right_wrist', 'right_index'),

    'left_hip': ('left_shoulder', 'left_hip', 'left_knee'),
    'right_hip': ('right_shoulder', 'right_hip', 'right_knee'),

    'left_knee': ('left_hip', 'left_knee', 'left_ankle'),
    'right_knee': ('right_hip', 'right_knee', 'right_ankle'),

    'left_ankle': ('left_knee', 'left_ankle', 'left_foot_index'),
    'right_ankle': ('right_knee', 'right_ankle', 'right_foot_index'),

    # Shoulder abduction/adduction (using trunk as reference)
    'left_shoulder_abduction': ('left_hip', 'left_shoulder', 'left_elbow'),
    'right_shoulder_abduction': ('right_hip', 'right_shoulder', 'right_elbow'),

    # For backward compatibility
    'upper_arms': ('shoulder_center', 'left_shoulder', 'left_elbow'),  # Average of both arms
}

# Helper function to get joint categories
JOINT_CATEGORIES = {
    'axial': ['neck', 'trunk'],
    'upper_right': ['right_shoulder', 'right_elbow', 'right_wrist'],
    'upper_left': ['left_shoulder', 'left_elbow', 'left_wrist'],
    'lower_right': ['right_hip', 'right_knee', 'right_ankle'],
    'lower_left': ['left_hip', 'left_knee', 'left_ankle']
}

# Joints that require 3-point angle calculation
THREE_POINT_JOINTS = [
    'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist',
    'left_hip', 'right_hip',
    'left_knee', 'right_knee',
    'left_ankle', 'right_ankle',
    'left_shoulder_abduction', 'right_shoulder_abduction'
]

# Joints that require 2-point angle calculation (relative to reference)
TWO_POINT_JOINTS = ['neck', 'trunk', 'upper_arms']

# Default reference vectors for 2-point angles
REFERENCE_VECTORS = {
    'neck': (0, 1, 0),  # Upward vertical
    'trunk': (0, 1, 0),  # Upward vertical
    'upper_arms': (0, -1, 0)  # Downward vertical
}