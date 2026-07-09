# src/constants.py
# AutoPostureCV - Constants and Configuration
# Version: 1.1.2
# Last Updated: 2026-03-18
# ----------------------------------------------------------------------
# FIXED: Removed circular import of logger from src
# FIXED: Added local logging setup
# ----------------------------------------------------------------------

import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import warnings
import logging

# Setup local logger instead of importing from src
_logger = logging.getLogger(__name__)

# ======================================================================
# MEDIAPIPE LANDMARK INDICES (Original - Unchanged)
# ======================================================================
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

# ======================================================================
# Bilateral joint definitions for consistent naming
# ======================================================================
BILATERAL_JOINTS = {
    'elbow': 'elbows',
    'wrist': 'wrists',
    'hip': 'hips',
    'knee': 'knees',
    'ankle': 'ankles',
    'shoulder': 'shoulders'
}

# Map for converting plural to singular
PLURAL_TO_SINGULAR = {v: k for k, v in BILATERAL_JOINTS.items()}

# ======================================================================
# ORIGINAL ERGONOMIC THRESHOLDS (Unchanged)
# ======================================================================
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
    'elbows': {
        'neutral': (0, 60),
        'moderate': (60, 100),
        'high': (100, 150),
        'extreme': (150, 180)
    },
    'wrists': {
        'neutral': (-15, 15),
        'moderate': (15, 45),
        'high': (45, 75),
        'extreme': (75, 180)
    },
    'hips': {
        'neutral': (0, 30),
        'moderate': (30, 60),
        'high': (60, 90),
        'extreme': (90, 180)
    },
    'knees': {
        'neutral': (0, 10),
        'moderate': (10, 30),
        'high': (30, 60),
        'extreme': (60, 180)
    },
    'ankles': {
        'neutral': (-10, 20),
        'moderate': (20, 30),
        'high': (30, 45),
        'extreme': (45, 180)
    }
}

# ======================================================================
# ORIGINAL VELOCITY THRESHOLDS (Unchanged)
# ======================================================================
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
    'elbows': {
        'slow': (0, 45),
        'moderate': (45, 90),
        'fast': (90, 999)
    },
    'wrists': {
        'slow': (0, 60),
        'moderate': (60, 120),
        'fast': (120, 999)
    },
    'hips': {
        'slow': (0, 20),
        'moderate': (20, 40),
        'fast': (40, 999)
    },
    'knees': {
        'slow': (0, 30),
        'moderate': (30, 60),
        'fast': (60, 999)
    },
    'ankles': {
        'slow': (0, 45),
        'moderate': (45, 90),
        'fast': (90, 999)
    }
}

# ======================================================================
# ORIGINAL RULA SCORING (Unchanged)
# ======================================================================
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
    'forearms': {
        (60, 100): 1,  # Ideal working range
        (0, 60): 2,    # Flexed
        (100, 180): 2  # Extended
    },
    'wrists': {
        (-15, 15): 1,
        (15, 45): 2,
        (45, 180): 3,
        (-45, -15): 2,
        (-180, -45): 3
    },
    'legs': {
        'supported': 1,
        'standing': 1,
        'unsupported': 2
    }
}

# ======================================================================
# ORIGINAL REBA SCORING (Unchanged)
# ======================================================================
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
    'lower_arms': {
        (0, 60): 1,
        (60, 100): 2,
        (100, 180): 3
    },
    'wrists': {
        (-15, 15): 1,
        (15, 45): 2,
        (45, 180): 3,
        (-45, -15): 2,
        (-180, -45): 3
    },
    'legs': {
        'bilateral_weight_bearing': 1,
        'unilateral_weight_bearing': 2,
        'kneeling': 3,
        'squatting': 4
    }
}

# ======================================================================
# ORIGINAL RAMP THRESHOLDS (Unchanged)
# ======================================================================
RAMP_THRESHOLDS = {
    'neck_flexion': {
        'acceptable': (0, 20),
        'low_risk': (20, 45),
        'medium_risk': (45, 60),
        'high_risk': (60, 90),
        'very_high_risk': (90, 180)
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
    'elbow_flexion': {
        'acceptable': (60, 100),
        'low_risk': (100, 135),
        'medium_risk': (135, 160),
        'high_risk': (160, 180),
        'very_high_risk': (0, 60)
    },
    'wrist_posture': {
        'acceptable': (-15, 15),
        'low_risk': (15, 30),
        'medium_risk': (30, 45),
        'high_risk': (45, 60),
        'very_high_risk': (60, 180)
    },
    'hip_flexion': {
        'acceptable': (0, 30),
        'low_risk': (30, 60),
        'medium_risk': (60, 90),
        'high_risk': (90, 120),
        'very_high_risk': (120, 180)
    },
    'knee_flexion': {
        'acceptable': (0, 30),
        'low_risk': (30, 60),
        'medium_risk': (60, 90),
        'high_risk': (90, 120),
        'very_high_risk': (120, 180)
    },
    'ankle_posture': {
        'acceptable': (-10, 20),
        'low_risk': (20, 30),
        'medium_risk': (30, 45),
        'high_risk': (45, 60),
        'very_high_risk': (60, 180)
    },
    'duration_thresholds': {
        'short': (0, 10),
        'moderate': (10, 25),
        'long': (25, 50),
        'very_long': (50, 100)
    },
    'frequency_thresholds': {
        'low': (0, 2),
        'moderate': (2, 4),
        'high': (4, 999)
    }
}

# ======================================================================
# ORIGINAL RAMP RISK MATRIX (Unchanged)
# ======================================================================
RAMP_RISK_MATRIX = {
    'level_1': {'score': 1, 'name': 'Acceptable', 'color': 'green'},
    'level_2': {'score': 2, 'name': 'Low Risk', 'color': 'yellow'},
    'level_3': {'score': 3, 'name': 'Medium Risk', 'color': 'orange'},
    'level_4': {'score': 4, 'name': 'High Risk', 'color': 'red'},
    'level_5': {'score': 5, 'name': 'Very High Risk', 'color': 'darkred'}
}

# ======================================================================
# ORIGINAL ANALYSIS SETTINGS (Unchanged)
# ======================================================================
TIME_PROPORTION_THRESHOLDS = [20, 30, 45, 60]
PERCENTILE_LEVELS = [50, 90, 95]

# ======================================================================
# JOINT ANGLE DEFINITIONS - MULTIPLE TYPES
# ======================================================================
# AutoPostureCV supports THREE types of angle measurements:
#
# 1. JOINT ANGLES (3-point): Measure joint flexion/extension
#    - Example: Elbow angle = shoulder→elbow→wrist
#    - Use case: RULA, REBA, joint stress analysis
#    - Range: 0-180° (0=straight, 180=fully bent)
#
# 2. SEGMENT ANGLES (2-point): Measure segment orientation from gravity
#    - Example: Arm elevation = upper arm segment angle from vertical
#    - Use case: HIPE, Wergonomics, action level compliance
#    - Range: 0-180° (0=hanging down, 90=horizontal, 180=overhead)
#
# 3. CALIBRATED ANGLES: Any angle relative to neutral reference posture
#    - Deviation from worker's natural posture
#    - Use case: Individual assessment, intervention tracking
# ======================================================================

# JOINT ANGLES - 3-point angles measuring joint flexion
JOINT_ANGLES = {
    'left_elbow': ('left_shoulder', 'left_elbow', 'left_wrist'),
    'right_elbow': ('right_shoulder', 'right_elbow', 'right_wrist'),
    'left_wrist': ('left_elbow', 'left_wrist', 'left_index'),
    'right_wrist': ('right_elbow', 'right_wrist', 'right_index'),
    'left_hip': ('left_shoulder', 'left_hip', 'left_knee'),
    'right_hip': ('right_shoulder', 'right_hip', 'right_knee'),
    'left_knee': ('left_hip', 'left_knee', 'left_ankle'),
    'right_knee': ('right_hip', 'right_knee', 'right_ankle'),
    'left_ankle': ('left_knee', 'left_ankle', 'left_foot_index'),
    'right_ankle': ('right_knee', 'right_ankle', 'right_foot_index'),
    'left_shoulder_abduction': ('left_hip', 'left_shoulder', 'left_elbow'),
    'right_shoulder_abduction': ('right_hip', 'right_shoulder', 'right_elbow'),
}

# SEGMENT ANGLES - 2-point angles measuring segment orientation
# These measure body segment angles relative to gravity/reference vectors
SEGMENT_ANGLES = {
    # Arm elevation: Upper arm segment angle from vertical (gravity-based)
    # 0° = arm hanging down, 90° = horizontal, 180° = overhead
    'left_arm_elevation': ('left_shoulder', 'left_elbow'),
    'right_arm_elevation': ('right_shoulder', 'right_elbow'),
    
    # Trunk inclination: Trunk segment angle from vertical
    # Positive = forward lean, Negative = backward lean, 0° = upright
    'trunk_inclination': ('hip_center', 'shoulder_center'),
    
    # Neck inclination: Neck segment angle from vertical
    'neck_inclination': ('shoulder_center', 'nose'),
    
    # Upper arms (legacy): For backward compatibility
    'upper_arms': ('shoulder_center', 'left_shoulder', 'left_elbow'),
}

# LEGACY JOINT_PAIRS - Maintains backward compatibility
# Combines both joint and segment angles
JOINT_PAIRS = {
    # Segment angles (2-point)
    'neck': ('shoulder_center', 'nose'),
    'trunk': ('hip_center', 'shoulder_center'),
    'upper_arms': ('shoulder_center', 'left_shoulder', 'left_elbow'),
    
    # Joint angles (3-point)
    'left_elbow': ('left_shoulder', 'left_elbow', 'left_wrist'),
    'right_elbow': ('right_shoulder', 'right_elbow', 'right_wrist'),
    'left_wrist': ('left_elbow', 'left_wrist', 'left_index'),
    'right_wrist': ('right_elbow', 'right_wrist', 'right_index'),
    'left_hip': ('left_shoulder', 'left_hip', 'left_knee'),
    'right_hip': ('right_shoulder', 'right_hip', 'right_knee'),
    'left_knee': ('left_hip', 'left_knee', 'left_ankle'),
    'right_knee': ('right_hip', 'right_knee', 'right_ankle'),
    'left_ankle': ('left_knee', 'left_ankle', 'left_foot_index'),
    'right_ankle': ('right_knee', 'right_ankle', 'right_foot_index'),
    'left_shoulder_abduction': ('left_hip', 'left_shoulder', 'left_elbow'),
    'right_shoulder_abduction': ('right_hip', 'right_shoulder', 'right_elbow'),
}

JOINT_CATEGORIES = {
    'axial': ['neck', 'trunk'],
    'upper_right': ['right_shoulder', 'right_elbow', 'right_wrist'],
    'upper_left': ['left_shoulder', 'left_elbow', 'left_wrist'],
    'lower_right': ['right_hip', 'right_knee', 'right_ankle'],
    'lower_left': ['left_hip', 'left_knee', 'left_ankle']
}

# Classification of angle types
THREE_POINT_JOINTS = [
    'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist',
    'left_hip', 'right_hip',
    'left_knee', 'right_knee',
    'left_ankle', 'right_ankle',
    'left_shoulder_abduction', 'right_shoulder_abduction',
    'upper_arms'  # 3-point for legacy
]

TWO_POINT_JOINTS = ['neck', 'trunk']

# SEGMENT ANGLE JOINTS - Use gravity-based reference
SEGMENT_ANGLE_JOINTS = [
    'left_arm_elevation',
    'right_arm_elevation',
    'trunk_inclination',
    'neck_inclination'
]

# REFERENCE VECTORS for segment angles
# These define the reference direction for 2-point angle calculations
REFERENCE_VECTORS = {
    # Legacy 2-point joints (camera-relative)
    'neck': (0, 1, 0),  # Vertical upward
    'trunk': (0, 1, 0),  # Vertical upward
    
    # Segment angles (gravity-based)
    # Note: Gravity vector is estimated from pose, not fixed
    'left_arm_elevation': 'gravity',  # Use estimated gravity vector
    'right_arm_elevation': 'gravity',
    'trunk_inclination': 'gravity',
    'neck_inclination': 'gravity',
}

# ======================================================================
# FIXED: RESEARCH-ALIGNED THRESHOLDS (HIPE Study Compliance)
# Now uses local logger instead of importing from src
# ======================================================================

# Path to thresholds configuration
CONFIG_DIR = Path(__file__).parent.parent / 'config'
THRESHOLDS_PATH = CONFIG_DIR / 'thresholds.yaml'


def load_yaml_config(path: Path) -> Dict[str, Any]:
    """Load YAML configuration file."""
    if not path.exists():
        warnings.warn(f"Thresholds file not found: {path}. Using default values.")
        return {}
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except Exception as e:
        warnings.warn(f"Error loading thresholds file: {e}. Using default values.")
        return {}


# Load thresholds config
_thresholds_config = load_yaml_config(THRESHOLDS_PATH)

# Try 'research_aligned' first, then fall back to 'research'
_research_config = _thresholds_config.get('research_aligned', {})
if not _research_config:
    _research_config = _thresholds_config.get('research', {})
    if _research_config:
        warnings.warn("Config using deprecated 'research' key. Please update to 'research_aligned'.")


# Helper function to get nested config with defaults
def _get_nested(config: Dict, keys: List[str], default: Any) -> Any:
    """Safely get nested dictionary value."""
    current = config
    for key in keys:
        if isinstance(current, dict):
            current = current.get(key, {})
        else:
            return default
    return current if current != {} else default


# Arm elevation thresholds
# Extended range: 20° (neutral limit), 30° (action level), 45° (moderate), 
# 60° (high risk), 90° (overhead), 120° (extreme overhead)
ARM_ELEVATION_THRESHOLDS: List[float] = _get_nested(
    _research_config, ['arm', 'elevation_thresholds'], [20, 30, 45, 60, 90, 120]
)

# Trunk flexion thresholds  
# Extended range: 20° (neutral limit), 30° (moderate), 45° (action level),
# 60° (high risk), 90° (extreme)
TRUNK_FLEXION_THRESHOLDS: List[float] = _get_nested(
    _research_config, ['trunk', 'flexion_thresholds'], [20, 30, 45, 60, 90]
)

# Neutral posture thresholds
ARM_NEUTRAL_MAX: float = _get_nested(
    _research_config, ['arm', 'neutral_max'], 20.0
)
TRUNK_NEUTRAL_MAX: float = _get_nested(
    _research_config, ['trunk', 'neutral_max'], 20.0
)

# Velocity thresholds
VELOCITY_LOW_MAX: float = _get_nested(
    _research_config, ['velocity', 'low_max'], 2.5
)
VELOCITY_HIGH_MIN: float = _get_nested(
    _research_config, ['velocity', 'high_min'], 45.0
)
VELOCITY_ACTION_MEDIAN: float = _get_nested(
    _research_config, ['velocity', 'action_median'], 30.0
)

# Action levels from literature
_action_levels = _get_nested(_research_config, ['action_levels'], {})
ACTION_LEVELS = {
    'arm_30_exceed': _action_levels.get('arm_30_exceed', 50.0),
    'arm_60_exceed': _action_levels.get('arm_60_exceed', 10.0),
    'arm_median_velocity_exceed': _action_levels.get('arm_median_velocity_exceed', 30.0),
    'trunk_45_exceed': _action_levels.get('trunk_45_exceed', 12.5),
}


# ======================================================================
# Velocity Conversion Utilities
# Based on Forsman et al. 2022 - "Mind the gap" conversion model
# ======================================================================

def velocity_accelerometer_to_gyroscope(velocity_acc: float) -> float:
    """
    Convert accelerometer-based velocity to gyroscope-based velocity.

    Reference: Forsman et al. 2022
    Accelerometer velocities are approximately twice gyroscope velocities.

    Args:
        velocity_acc: Velocity measured by accelerometer (°/s)

    Returns:
        Equivalent gyroscope velocity (°/s)
    """
    return velocity_acc / 2.0


def velocity_gyroscope_to_accelerometer(velocity_gyro: float) -> float:
    """
    Convert gyroscope-based velocity to accelerometer-based velocity.

    Args:
        velocity_gyro: Velocity measured by gyroscope (°/s)

    Returns:
        Equivalent accelerometer velocity (°/s)
    """
    return velocity_gyro * 2.0


# ======================================================================
# Type-safe container for research thresholds
# ======================================================================
@dataclass
class ResearchThresholds:
    """Container for all research-aligned thresholds."""
    arm_elevation: List[float]
    arm_neutral_max: float
    trunk_flexion: List[float]
    trunk_neutral_max: float
    velocity_low_max: float
    velocity_high_min: float
    velocity_action_median: float


RESEARCH_THRESHOLDS = ResearchThresholds(
    arm_elevation=ARM_ELEVATION_THRESHOLDS,
    arm_neutral_max=ARM_NEUTRAL_MAX,
    trunk_flexion=TRUNK_FLEXION_THRESHOLDS,
    trunk_neutral_max=TRUNK_NEUTRAL_MAX,
    velocity_low_max=VELOCITY_LOW_MAX,
    velocity_high_min=VELOCITY_HIGH_MIN,
    velocity_action_median=VELOCITY_ACTION_MEDIAN
)


# ======================================================================
# VALIDATION
# ======================================================================
def validate_research_thresholds() -> bool:
    """
    Validate research thresholds have sane values.
    This runs automatically on import.
    """
    errors = []

    # Arm thresholds should be increasing
    try:
        assert all(ARM_ELEVATION_THRESHOLDS[i] < ARM_ELEVATION_THRESHOLDS[i + 1]
                   for i in range(len(ARM_ELEVATION_THRESHOLDS) - 1)), \
            "Arm elevation thresholds must be strictly increasing"
    except Exception as e:
        errors.append(str(e))

    # Trunk thresholds should be increasing
    try:
        assert all(TRUNK_FLEXION_THRESHOLDS[i] < TRUNK_FLEXION_THRESHOLDS[i + 1]
                   for i in range(len(TRUNK_FLEXION_THRESHOLDS) - 1)), \
            "Trunk flexion thresholds must be strictly increasing"
    except Exception as e:
        errors.append(str(e))

    # Velocity thresholds should be positive
    if VELOCITY_LOW_MAX <= 0:
        errors.append(f"Low velocity threshold must be positive: {VELOCITY_LOW_MAX}")
    if VELOCITY_HIGH_MIN <= VELOCITY_LOW_MAX:
        errors.append(f"High velocity threshold must exceed low threshold: {VELOCITY_HIGH_MIN} <= {VELOCITY_LOW_MAX}")

    if errors:
        warnings.warn(f"Research threshold validation failed:\n" + "\n".join(errors))
        return False

    return True

# In constants.py, these should exist:
print(f"JOINT_PAIRS keys: {list(JOINT_PAIRS.keys())}")
print(f"TWO_POINT_JOINTS: {TWO_POINT_JOINTS}")


# Run validation on import
validate_research_thresholds()

# ======================================================================
# ANGLE TYPE METADATA
# ======================================================================
ANGLE_TYPE_METADATA = {
    'joint_angles': {
        'description': 'Joint flexion/extension angles (3-point)',
        'use_cases': ['RULA', 'REBA', 'joint stress analysis'],
        'range': '0-180°',
        'zero_reference': 'Anatomical straight position',
        'joints': list(JOINT_ANGLES.keys())
    },
    'segment_angles': {
        'description': 'Segment orientation angles from gravity (2-point)',
        'use_cases': ['HIPE', 'Wergonomics', 'action level compliance'],
        'range': '0-180° (elevation) or -90° to +90° (inclination)',
        'zero_reference': 'Gravity-based (vertical)',
        'joints': SEGMENT_ANGLE_JOINTS
    },
    'legacy_angles': {
        'description': 'Original angle definitions (backward compatibility)',
        'use_cases': ['Existing reports', 'legacy systems'],
        'range': 'Varies by joint',
        'zero_reference': 'Camera-relative',
        'joints': ['neck', 'trunk', 'upper_arms']
    }
}

# ======================================================================
# VALIDATION THRESHOLDS
# ======================================================================
VALIDATION_THRESHOLDS = {
    'arm_elevation': {
        'arms_at_sides': (0, 15),      # Expected range when arms hanging
        'arms_horizontal': (80, 100),   # Expected range when arms horizontal
        'arms_overhead': (160, 180),    # Expected range when arms overhead
    },
    'trunk_inclination': {
        'standing_upright': (-10, 10),  # Expected range when standing
        'bent_45_forward': (40, 50),    # Expected range when bent forward
        'leaning_backward': (-30, -10), # Expected range when leaning back
    },
    'accuracy_targets': {
        'mae_arm_elevation': 10.0,      # Mean Absolute Error target (degrees)
        'mae_trunk_inclination': 5.0,   # Mean Absolute Error target (degrees)
        'correlation_min': 0.8,         # Minimum correlation with IMU data
        'bias_max': 5.0,                # Maximum systematic bias (degrees)
        'percentile_agreement': 15.0,   # Max difference in percentiles (%)
    }
}

# ======================================================================
# COMPREHENSIVE EXPORTS
# ======================================================================
__all__ = [
    # MediaPipe indices
    'JOINT_INDICES',

    # Bilateral joint definitions
    'BILATERAL_JOINTS',
    'PLURAL_TO_SINGULAR',

    # Original thresholds
    'ANGLE_THRESHOLDS',
    'VELOCITY_THRESHOLDS',
    'RULA_SCORING',
    'REBA_SCORING',
    'RAMP_THRESHOLDS',
    'RAMP_RISK_MATRIX',
    'TIME_PROPORTION_THRESHOLDS',
    'PERCENTILE_LEVELS',

    # Joint definitions - NEW
    'JOINT_PAIRS',
    'JOINT_ANGLES',
    'SEGMENT_ANGLES',
    'JOINT_CATEGORIES',
    'THREE_POINT_JOINTS',
    'TWO_POINT_JOINTS',
    'SEGMENT_ANGLE_JOINTS',
    'REFERENCE_VECTORS',
    'ANGLE_TYPE_METADATA',

    # Research thresholds
    'ARM_ELEVATION_THRESHOLDS',
    'TRUNK_FLEXION_THRESHOLDS',
    'ARM_NEUTRAL_MAX',
    'TRUNK_NEUTRAL_MAX',
    'VELOCITY_LOW_MAX',
    'VELOCITY_HIGH_MIN',
    'VELOCITY_ACTION_MEDIAN',
    'ACTION_LEVELS',
    'RESEARCH_THRESHOLDS',

    # Validation
    'VALIDATION_THRESHOLDS',

    # Conversion utilities
    'velocity_accelerometer_to_gyroscope',
    'velocity_gyroscope_to_accelerometer',
]