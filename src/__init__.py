"""
AutoPostureCV - Automated Posture Analysis with Computer Vision
================================================================

A comprehensive computer vision system for automated posture analysis in
automotive repair environments and other work settings.

Features:
- Real-time pose estimation using MediaPipe
- Biomechanical analysis with joint angle calculations
- Ergonomic assessments using RULA, REBA, and RAMP
- Comprehensive visualization and reporting
- Batch processing for multiple videos
- Multi-camera support for 3D reconstruction

Version: 1.0.0
Author: Mkpouto Okon, Michael Inyang
License: MIT
"""

__version__ = "1.0.0"
__author__ = "Mkpouto Okon, Michael Inyang"
__email__ = "mikeinyang975@gmail.com"
__license__ = "MIT"
__copyright__ = "Copyright 2026, AutoPostureCV Team"

# ============================================================================
# Core Modules
# ============================================================================

# Pose Estimation
from .pose_estimator import PoseEstimator

# Biomechanical Analysis
from .biomechanics import BiomechanicsCalculator

# Ergonomic Assessment Classes
from .ergonomics import (
    # Base classes
    RiskAssessor,

    # Specific assessors
    RULAAssessor,
    REBAAssessor,
    RAMPAssessor,

    # Main analyzer
    ErgonomicAnalyzer
)

# Visualization
from .visualizer import ResultVisualizer

# Reporting
from .reporter import PDFGenerator

# Video Processing
from .preprocessor import VideoPreprocessor

# RAMP Integration
from .ramp_integration import RAMPReporter

# Utilities
from .utils import load_config, setup_logging

# Constants
from .constants import (
    JOINT_INDICES,
    JOINT_PAIRS,
    ANGLE_THRESHOLDS,
    VELOCITY_THRESHOLDS,
    RULA_SCORING,
    REBA_SCORING,
    RAMP_THRESHOLDS,
    RAMP_RISK_MATRIX,
    THREE_POINT_JOINTS,
    TWO_POINT_JOINTS,
    JOINT_CATEGORIES
)

# ============================================================================
# Package Metadata
# ============================================================================

__all__ = [
    # Core classes
    'PoseEstimator',
    'BiomechanicsCalculator',
    'ErgonomicAnalyzer',
    'ResultVisualizer',
    'PDFGenerator',
    'VideoPreprocessor',
    'RAMPReporter',

    # Assessor classes
    'RiskAssessor',
    'RULAAssessor',
    'REBAAssessor',
    'RAMPAssessor',

    # Utility functions
    'load_config',
    'setup_logging',

    # Constants
    'JOINT_INDICES',
    'JOINT_PAIRS',
    'ANGLE_THRESHOLDS',
    'VELOCITY_THRESHOLDS',
    'RULA_SCORING',
    'REBA_SCORING',
    'RAMP_THRESHOLDS',
    'RAMP_RISK_MATRIX',
    'THREE_POINT_JOINTS',
    'TWO_POINT_JOINTS',
    'JOINT_CATEGORIES'
]

# ============================================================================
# Package Initialization
# ============================================================================

import logging
from .utils import setup_logging

# Initialize package-level logger
logger = setup_logging()
logger.debug(f"AutoPostureCV v{__version__} initialized")

# ============================================================================
# Convenience Functions
# ============================================================================

def create_analyzer(config_path: str = None) -> ErgonomicAnalyzer:
    """
    Convenience function to create an ErgonomicAnalyzer with default config.

    Args:
        config_path: Optional path to custom configuration file

    Returns:
        Configured ErgonomicAnalyzer instance
    """
    if config_path:
        config = load_config(config_path)
    else:
        # Load default configuration
        import os
        default_config = os.path.join(os.path.dirname(__file__), '..', 'config', 'default.yaml')
        config = load_config(default_config)

    return ErgonomicAnalyzer(config)


def quick_analyze(angles_df, config_path: str = None) -> dict:
    """
    Quick analysis of angle data with default settings.

    Args:
        angles_df: DataFrame with angle time series
        config_path: Optional custom configuration

    Returns:
        Analysis results dictionary
    """
    analyzer = create_analyzer(config_path)
    return analyzer.analyze_angles_data(angles_df)


def get_version_info() -> dict:
    """
    Get detailed version information.

    Returns:
        Dictionary with version details
    """
    return {
        'version': __version__,
        'author': __author__,
        'email': __email__,
        'license': __license__,
        'copyright': __copyright__
    }

# ============================================================================
# Module Docstrings
# ============================================================================

__doc__ = """
AutoPostureCV - Automated Posture Analysis with Computer Vision
================================================================

This package provides comprehensive tools for automated ergonomic assessment
using computer vision. It supports:

1. **Pose Estimation**: MediaPipe-based pose detection with 33 landmarks
2. **Biomechanical Analysis**: Joint angle calculation and movement analysis
3. **Ergonomic Assessment**: RULA, REBA, and RAMP scoring systems
4. **Visualization**: Comprehensive plots and charts
5. **Reporting**: Professional PDF reports with recommendations

Basic Usage:
------------
    from src import create_analyzer, quick_analyze
    
    # Create analyzer with default config
    analyzer = create_analyzer()
    
    # Analyze angle data
    results = quick_analyze(angles_df)
    
    # Or use the full pipeline
    from src import PoseEstimator, BiomechanicsCalculator
    
    pose_estimator = PoseEstimator(config)
    biomechanics = BiomechanicsCalculator(config)
    ergonomics = ErgonomicAnalyzer(config)
    
    # Process video
    poses = pose_estimator.process_video('video.mp4')
    angles = biomechanics.calculate_angles_from_poses(poses)
    results = ergonomics.analyze_angles_data(angles)

For more information, see the documentation:
    https://github.com/Admiral-White/Autoposturecv
"""

# ============================================================================
# Clean up namespace
# ============================================================================

del logging