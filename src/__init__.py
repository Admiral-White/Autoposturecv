"""
AutoPostureCV - Computer Vision System for Automotive Repair Posture Analysis
Version: 1.0.0
"""

__version__ = "1.0.0"
__author__ = "Mkpouto Okon & Michael Inyang"
__license__ = "MIT"

# Core modules
from .preprocessor import VideoPreprocessor, CameraCalibrator
from .pose_estimator import PoseEstimator, MultiViewPoseEstimator
from .biomechanics import BiomechanicsCalculator, JointAngleCalculator
from .ergonomics import ErgonomicAnalyzer, RiskAssessor, RULAAssessor, REBAAssessor
from .visualizer import ResultVisualizer
from .reporter import ReportGenerator, DataExporter

# Utility functions
from .utils import (
    setup_logging,
    load_config,
    save_results,
    calculate_percentiles,
    time_proportion,
    angular_velocity,
    validate_dataframe,
    validate_video_file
)

# Constants
from .constants import (
    JOINT_INDICES,
    ANGLE_THRESHOLDS,
    VELOCITY_THRESHOLDS,
    RULA_SCORING,
    REBA_SCORING
)

__all__ = [
    'VideoPreprocessor',
    'CameraCalibrator',
    'PoseEstimator',
    'MultiViewPoseEstimator',
    'BiomechanicsCalculator',
    'JointAngleCalculator',
    'ErgonomicAnalyzer',
    'RiskAssessor',
    'RULAAssessor',
    'REBAAssessor',
    'ResultVisualizer',
    'ReportGenerator',
    'DataExporter',
    'setup_logging',
    'load_config',
    'save_results',
    'calculate_percentiles',
    'time_proportion',
    'angular_velocity',
    'validate_dataframe',
    'validate_video_file',
    'JOINT_INDICES',
    'ANGLE_THRESHOLDS',
    'VELOCITY_THRESHOLDS',
    'RULA_SCORING',
    'REBA_SCORING'
]