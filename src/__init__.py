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
- Research-aligned metrics for HIPE study compliance

Version: 1.1.0
Author: Mkpouto Okon, Michael Inyang
License: MIT

CHANGES IN THIS VERSION:
- Added research-aligned constants and thresholds
- Added ResearchExposureAnalyzer class
- Added calibration utilities and ZeroReferenceCalibrator
- Added velocity conversion utilities
- Added action level checking functions
- All original exports preserved
"""

__version__ = "1.1.0"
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
    ErgonomicAnalyzer,

    # NEW: Research exposure analyzer
    ResearchExposureAnalyzer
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
from .utils import (
    load_config,
    setup_logging,
    # NEW: Added utility functions
    ensure_dir,
    load_calibration,
    save_calibration,
    calculate_time_above_thresholds,
    categorize_velocity,
    velocity_accelerometer_to_gyroscope,
    velocity_gyroscope_to_accelerometer,
    find_neutral_recovery_periods,
    check_action_levels,
    get_action_level_description,
    merge_research_results
)

# Constants - Original and New
from .constants import (
    # MediaPipe indices
    JOINT_INDICES,

    # Joint definitions
    JOINT_PAIRS,
    JOINT_CATEGORIES,
    THREE_POINT_JOINTS,
    TWO_POINT_JOINTS,
    REFERENCE_VECTORS,

    # Original thresholds
    ANGLE_THRESHOLDS,
    VELOCITY_THRESHOLDS,
    RULA_SCORING,
    REBA_SCORING,
    RAMP_THRESHOLDS,
    RAMP_RISK_MATRIX,
    TIME_PROPORTION_THRESHOLDS,
    PERCENTILE_LEVELS,

    # NEW: Research-aligned thresholds
    ARM_ELEVATION_THRESHOLDS,
    TRUNK_FLEXION_THRESHOLDS,
    ARM_NEUTRAL_MAX,
    TRUNK_NEUTRAL_MAX,
    VELOCITY_LOW_MAX,
    VELOCITY_HIGH_MIN,
    VELOCITY_ACTION_MEDIAN,
    ACTION_LEVELS,
    RESEARCH_THRESHOLDS
)

# ============================================================================
# NEW: Calibration module
# ============================================================================

try:
    from .calibrate_posture import ZeroReferenceCalibrator
    CALIBRATION_AVAILABLE = True
except ImportError:
    # Create a placeholder if the module doesn't exist yet
    class ZeroReferenceCalibrator:
        """Placeholder - install calibration module for full functionality"""
        def __init__(self, *args, **kwargs):
            raise ImportError("Calibration module not available. Please ensure calibrate_posture.py is installed.")
    CALIBRATION_AVAILABLE = False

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

    # NEW: Research and calibration classes
    'ResearchExposureAnalyzer',
    'ZeroReferenceCalibrator',

    # Assessor classes
    'RiskAssessor',
    'RULAAssessor',
    'REBAAssessor',
    'RAMPAssessor',

    # Utility functions - Original
    'load_config',
    'setup_logging',

    # NEW: Utility functions
    'ensure_dir',
    'load_calibration',
    'save_calibration',
    'calculate_time_above_thresholds',
    'categorize_velocity',
    'velocity_accelerometer_to_gyroscope',
    'velocity_gyroscope_to_accelerometer',
    'find_neutral_recovery_periods',
    'check_action_levels',
    'get_action_level_description',
    'merge_research_results',

    # Constants - Original
    'JOINT_INDICES',
    'JOINT_PAIRS',
    'JOINT_CATEGORIES',
    'THREE_POINT_JOINTS',
    'TWO_POINT_JOINTS',
    'REFERENCE_VECTORS',
    'ANGLE_THRESHOLDS',
    'VELOCITY_THRESHOLDS',
    'RULA_SCORING',
    'REBA_SCORING',
    'RAMP_THRESHOLDS',
    'RAMP_RISK_MATRIX',
    'TIME_PROPORTION_THRESHOLDS',
    'PERCENTILE_LEVELS',

    # NEW: Research constants
    'ARM_ELEVATION_THRESHOLDS',
    'TRUNK_FLEXION_THRESHOLDS',
    'ARM_NEUTRAL_MAX',
    'TRUNK_NEUTRAL_MAX',
    'VELOCITY_LOW_MAX',
    'VELOCITY_HIGH_MIN',
    'VELOCITY_ACTION_MEDIAN',
    'ACTION_LEVELS',
    'RESEARCH_THRESHOLDS'
]

# ============================================================================
# Package Initialization
# ============================================================================

import logging
from .utils import setup_logging

# Initialize package-level logger
logger = setup_logging()
logger.debug(f"AutoPostureCV v{__version__} initialized")
if CALIBRATION_AVAILABLE:
    logger.debug("Calibration module available")
logger.debug("Research-aligned metrics enabled")

# ============================================================================
# Convenience Functions
# ============================================================================

def create_analyzer(config_path: str = None, enable_research: bool = True) -> ErgonomicAnalyzer:
    """
    Convenience function to create an ErgonomicAnalyzer with default config.

    Args:
        config_path: Optional path to custom configuration file
        enable_research: Whether to enable research-aligned metrics (default: True)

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

    # Ensure research metrics are enabled if requested
    if enable_research:
        if 'analysis' not in config:
            config['analysis'] = {}
        config['analysis']['research_metrics_enabled'] = True

    return ErgonomicAnalyzer(config)


def quick_analyze(angles_df, config_path: str = None, enable_research: bool = True) -> dict:
    """
    Quick analysis of angle data with default settings.

    Args:
        angles_df: DataFrame with angle time series
        config_path: Optional custom configuration
        enable_research: Whether to enable research-aligned metrics

    Returns:
        Analysis results dictionary
    """
    analyzer = create_analyzer(config_path, enable_research)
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
        'copyright': __copyright__,
        'research_metrics': True,
        'calibration_available': CALIBRATION_AVAILABLE
    }


# NEW: Research-specific convenience functions

def check_research_compliance(results: dict) -> dict:
    """
    Check if analysis results meet HIPE study compliance standards.

    Args:
        results: Analysis results from ErgonomicAnalyzer

    Returns:
        Dictionary with compliance status and any exceeded action levels
    """
    if 'research_analysis' not in results:
        return {
            'compliant': False,
            'error': 'No research analysis found in results',
            'exceeded_levels': []
        }

    research = results['research_analysis']
    if 'action_level_flags' not in research:
        return {
            'compliant': True,
            'exceeded_levels': []
        }

    flags = research['action_level_flags']
    exceeded = [flag for flag, val in flags.items() if val]

    return {
        'compliant': len(exceeded) == 0,
        'exceeded_levels': exceeded,
        'exceeded_descriptions': [get_action_level_description(f) for f in exceeded]
    }


def compare_with_hipe_study(results: dict) -> dict:
    """
    Compare results with HIPE study published values.

    Args:
        results: Analysis results from ErgonomicAnalyzer

    Returns:
        Dictionary with comparison metrics
    """
    from .constants import (
        ARM_ELEVATION_THRESHOLDS,
        TRUNK_FLEXION_THRESHOLDS
    )

    comparison = {
        'arm_elevation': {},
        'trunk_flexion': {},
        'velocity': {},
        'summary': {}
    }

    if 'research_analysis' not in results:
        return comparison

    research = results['research_analysis']

    # Arm elevation comparison (HIPE study Table 2)
    if 'arm_elevation' in research:
        for joint, thresholds in research['arm_elevation'].items():
            comparison['arm_elevation'][joint] = {
                'time_above_30': thresholds.get(30, 0),
                'time_above_60': thresholds.get(60, 0),
                'time_above_90': thresholds.get(90, 0)
            }

    # Trunk flexion comparison (HIPE study Table 3)
    if 'trunk_flexion' in research:
        for joint, thresholds in research['trunk_flexion'].items():
            comparison['trunk_flexion'][joint] = {
                'time_above_30': thresholds.get(30, 0),
                'time_above_45': thresholds.get(45, 0),
                'time_above_60': thresholds.get(60, 0),
                'time_above_90': thresholds.get(90, 0)
            }

    # Velocity comparison
    if 'median_velocities' in research:
        comparison['velocity']['median_velocities'] = research['median_velocities']

    # Action level flags
    if 'action_level_flags' in research:
        comparison['summary']['action_levels_exceeded'] = research['action_level_flags']

    return comparison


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
4. **Research-Aligned Metrics**: HIPE study compliant exposure analysis
5. **Zero-Reference Calibration**: IMU-style reference posture subtraction
6. **Visualization**: Comprehensive plots and charts
7. **Reporting**: Professional PDF reports with recommendations

Basic Usage:
------------
    from src import create_analyzer, quick_analyze
    
    # Create analyzer with default config
    analyzer = create_analyzer()
    
    # Analyze angle data
    results = quick_analyze(angles_df)
    
    # Check HIPE study compliance
    from src import check_research_compliance
    compliance = check_research_compliance(results)

Research Metrics:
-----------------
The system provides HIPE study compliant metrics:
- Arm elevation time above 30°, 60°, 90°
- Trunk flexion time above 30°, 45°, 60°, 90°
- Velocity categories (low: <2.5°/s, high: >45°/s)
- Neutral recovery frequency (>3s periods)
- Action level flags from literature

Calibration:
------------
    from src import ZeroReferenceCalibrator
    
    calibrator = ZeroReferenceCalibrator()
    calibration = calibrator.calibrate_from_video('calibration.mp4')
    
    # Use in analysis
    results = quick_analyze(angles_df, calibration_file='calibration.json')

For more information, see the documentation:
    https://github.com/Admiral-White/Autoposturecv
"""

# ============================================================================
# Clean up namespace
# ============================================================================

del logging