"""
Utility functions for AutoPostureCV.
Provides logging, configuration loading, data saving, and helper functions.

Version: 1.1.2
Last Updated: 2026-03-14

CHANGES IN THIS VERSION:
- FIXED: setup_logging handles None or empty log_file gracefully
- All original functionality preserved
"""

import os
import yaml
import json
import numpy as np
import pandas as pd
import logging
from typing import Dict, List, Tuple, Optional, Any, Union
import pickle
from datetime import datetime
import cv2
from pathlib import Path


# ======================================================================
# NEW: Import research thresholds for consistency
# ======================================================================
try:
    from .constants import (
        ARM_ELEVATION_THRESHOLDS, TRUNK_FLEXION_THRESHOLDS,
        ARM_NEUTRAL_MAX, TRUNK_NEUTRAL_MAX,
        VELOCITY_LOW_MAX, VELOCITY_HIGH_MIN, VELOCITY_ACTION_MEDIAN,
        ACTION_LEVELS
    )
    RESEARCH_AVAILABLE = True
except ImportError:
    RESEARCH_AVAILABLE = False
    # Define fallback values if constants not available
    ARM_ELEVATION_THRESHOLDS = [30, 60, 90]
    TRUNK_FLEXION_THRESHOLDS = [30, 45, 60, 90]
    ARM_NEUTRAL_MAX = 20
    TRUNK_NEUTRAL_MAX = 20
    VELOCITY_LOW_MAX = 2.5
    VELOCITY_HIGH_MIN = 45.0
    VELOCITY_ACTION_MEDIAN = 30.0
    ACTION_LEVELS = {
        'arm_30_exceed': 50.0,
        'arm_60_exceed': 10.0,
        'arm_median_velocity_exceed': 30.0,
        'trunk_45_exceed': 12.5
    }


def setup_logging(logger_name: str = 'autoposturecv',
                  log_level: str = "INFO",
                  log_file: str = None) -> logging.Logger:
    """Setup comprehensive logging configuration

    Args:
        logger_name: Name of the logger (e.g., 'pose_estimator', 'biomechanics')
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        log_file: Optional path to log file

    Returns:
        Configured logger instance
    """
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(log_format)

    logger = logging.getLogger(logger_name)

    # Convert string level to logging constant
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    # Clear existing handlers
    logger.handlers.clear()

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler if specified and valid
    if log_file and isinstance(log_file, str) and log_file.strip():
        try:
            log_path = Path(log_file)
            # Create parent directory if it exists and is not empty
            if log_path.parent and str(log_path.parent) != '.':
                log_path.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except Exception as e:
            # Log to console but don't crash
            console_handler.stream.write(f"Warning: Could not create log file {log_file}: {e}\n")

    return logger


def ensure_dir(directory: Union[str, Path]) -> Path:
    """
    Ensure a directory exists, creating it if necessary.

    Args:
        directory: Directory path

    Returns:
        Path object of the directory
    """
    dir_path = Path(directory)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def load_config(config_path: str) -> Dict:
    """
    Load configuration from YAML file with support for multiple files.

    Args:
        config_path: Path to main config file or directory

    Returns:
        Configuration dictionary
    """
    config = {}

    # Load main config
    if os.path.isfile(config_path):
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

    # Load additional thresholds if they exist
    base_dir = os.path.dirname(config_path)
    thresholds_path = os.path.join(base_dir, 'thresholds.yaml')

    if os.path.exists(thresholds_path):
        with open(thresholds_path, 'r') as f:
            thresholds = yaml.safe_load(f)
            # Merge thresholds into config
            if 'thresholds' not in config:
                config['thresholds'] = {}
            config['thresholds'].update(thresholds)

    return config


# ======================================================================
# NEW: Calibration utilities
# ======================================================================

def load_calibration(calibration_file: str) -> Dict[str, float]:
    """
    Load calibration data from JSON file.

    Args:
        calibration_file: Path to calibration JSON file

    Returns:
        Dictionary mapping joint names to reference angles

    Raises:
        FileNotFoundError: If calibration file doesn't exist
        json.JSONDecodeError: If file is not valid JSON
    """
    with open(calibration_file, 'r') as f:
        data = json.load(f)

    # Extract reference angles
    if 'reference_angles' in data:
        return data['reference_angles']
    elif isinstance(data, dict) and all(isinstance(v, (int, float)) for v in data.values()):
        # Assume the file itself is the reference angles dictionary
        return data
    else:
        logger = logging.getLogger('autoposturecv')
        logger.warning(f"Calibration file {calibration_file} does not contain expected format")
        return {}


def save_calibration(calibration_data: Dict[str, Any], output_file: str):
    """
    Save calibration data to JSON file.

    Args:
        calibration_data: Calibration data dictionary
        output_file: Path to output JSON file
    """
    ensure_dir(os.path.dirname(output_file))

    with open(output_file, 'w') as f:
        json.dump(calibration_data, f, indent=2, default=str)

    logger = logging.getLogger('autoposturecv')
    logger.info(f"Calibration saved to {output_file}")


def save_results(data: Any, output_path: str, format: str = 'json'):
    """Save analysis results with validation"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    try:
        if format == 'json':
            with open(output_path, 'w') as f:
                # Handle numpy arrays and pandas objects
                def json_serializer(obj):
                    if isinstance(obj, (np.integer, np.floating)):
                        return float(obj)
                    elif isinstance(obj, np.ndarray):
                        return obj.tolist()
                    elif isinstance(obj, pd.Timestamp):
                        return obj.isoformat()
                    elif isinstance(obj, datetime):
                        return obj.isoformat()
                    elif pd.isna(obj):
                        return None
                    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

                json.dump(data, f, default=json_serializer, indent=2)

        elif format == 'csv':
            if isinstance(data, pd.DataFrame):
                data.to_csv(output_path, index=False)
            else:
                pd.DataFrame([data]).to_csv(output_path, index=False)

        elif format == 'pickle':
            with open(output_path, 'wb') as f:
                pickle.dump(data, f)

        logger = logging.getLogger('autoposturecv')
        logger.info(f"Results saved to {output_path}")

    except Exception as e:
        logger = logging.getLogger('autoposturecv')
        logger.error(f"Failed to save results to {output_path}: {str(e)}")
        raise


def calculate_percentiles(data: np.ndarray, percentiles: List[float]) -> Dict[str, float]:
    """Calculate specified percentiles with error handling"""
    if len(data) == 0:
        return {f'p{p}': 0.0 for p in percentiles}

    data_clean = data[~np.isnan(data)]
    if len(data_clean) == 0:
        return {f'p{p}': 0.0 for p in percentiles}

    try:
        results = {}
        for p in percentiles:
            results[f'p{p}'] = float(np.percentile(data_clean, p))
        return results
    except Exception as e:
        logging.getLogger('autoposturecv').warning(f"Percentile calculation failed: {e}")
        return {f'p{p}': 0.0 for p in percentiles}


# ======================================================================
# NEW: Research-aligned percentile calculation (includes P10)
# ======================================================================

def calculate_percentiles_with_p10(data: np.ndarray) -> Dict[str, float]:
    """
    Calculate research-aligned percentiles (10th, 50th, 90th, 95th).

    Args:
        data: Array of values

    Returns:
        Dictionary with p10, p50, p90, p95 values
    """
    return calculate_percentiles(data, [10, 50, 90, 95])


def time_proportion(data: np.ndarray, thresholds: List[float]) -> Dict[str, Dict[str, float]]:
    """Calculate proportion of time spent beyond threshold values"""
    results = {}
    total_samples = len(data)

    if total_samples == 0:
        return {f'>{t}deg': {'count': 0, 'proportion': 0.0, 'percentage': 0.0}
                for t in thresholds}

    data_clean = data[~np.isnan(data)]
    clean_samples = len(data_clean)

    if clean_samples == 0:
        return {f'>{t}deg': {'count': 0, 'proportion': 0.0, 'percentage': 0.0}
                for t in thresholds}

    for threshold in thresholds:
        count = np.sum(data_clean > threshold)
        proportion = count / total_samples
        results[f'>{threshold}deg'] = {
            'count': int(count),
            'proportion': float(proportion),
            'percentage': float(proportion * 100)
        }

    return results


# ======================================================================
# NEW: Research-aligned time above thresholds
# ======================================================================

def calculate_time_above_thresholds(angle_series: pd.Series,
                                   thresholds: List[float]) -> Dict[float, float]:
    """
    Calculate percentage of time angle exceeds each threshold.

    Args:
        angle_series: Series of angle values
        thresholds: List of threshold angles in degrees

    Returns:
        Dictionary mapping threshold to percentage of time above
    """
    if angle_series.empty or len(angle_series) == 0:
        return {th: 0.0 for th in thresholds}

    total_samples = len(angle_series)
    results = {}

    for thresh in thresholds:
        time_above = (angle_series > thresh).sum()
        percentage = (time_above / total_samples) * 100.0
        results[thresh] = percentage

    return results


def angular_velocity(angles: np.ndarray, timestamps: np.ndarray) -> np.ndarray:
    """Calculate angular velocity from angles and timestamps using central difference"""
    if len(angles) < 2 or len(timestamps) < 2:
        return np.zeros_like(angles)

    velocities = np.zeros_like(angles, dtype=float)

    # Calculate velocity for interior points using central difference
    # v[i] = (angle[i+1] - angle[i-1]) / (time[i+1] - time[i-1])
    for i in range(1, len(angles) - 1):
        dt = timestamps[i + 1] - timestamps[i - 1]
        if dt > 0:
            velocities[i] = (angles[i + 1] - angles[i - 1]) / dt

    # Handle boundaries using forward/backward difference
    if len(angles) > 1:
        velocities[0] = (angles[1] - angles[0]) / (timestamps[1] - timestamps[0]) if timestamps[1] > timestamps[0] else 0
        velocities[-1] = (angles[-1] - angles[-2]) / (timestamps[-1] - timestamps[-2]) if timestamps[-1] > timestamps[-2] else 0

    return velocities


# ======================================================================
# NEW: Velocity analysis utilities
# ======================================================================

def categorize_velocity(velocities: np.ndarray,
                        low_thresh: float = VELOCITY_LOW_MAX,
                        high_thresh: float = VELOCITY_HIGH_MIN) -> Dict[str, float]:
    """
    Categorize velocities into low, medium, and high categories.

    Args:
        velocities: Array of angular velocities
        low_thresh: Threshold for low velocity
        high_thresh: Threshold for high velocity

    Returns:
        Dictionary with low, medium, high percentages
    """
    if len(velocities) == 0:
        return {'low': 0.0, 'medium': 0.0, 'high': 0.0}

    abs_vel = np.abs(velocities)
    total = len(abs_vel)

    low = np.sum(abs_vel < low_thresh) / total * 100
    high = np.sum(abs_vel > high_thresh) / total * 100
    medium = 100 - low - high

    return {'low': float(low), 'medium': float(medium), 'high': float(high)}


def velocity_accelerometer_to_gyroscope(velocity_acc: float) -> float:
    """
    Convert accelerometer-based velocity to gyroscope-based velocity.

    Reference: Forsman et al. 2022 - "Mind the gap" conversion model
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
# NEW: Neutral recovery analysis
# ======================================================================

def find_neutral_recovery_periods(angle_series: pd.Series,
                                  neutral_max: float,
                                  min_duration_frames: int,
                                  fps: float = 30.0) -> Dict[str, Any]:
    """
    Find periods of neutral posture recovery.

    Args:
        angle_series: Series of angle values
        neutral_max: Maximum angle considered neutral
        min_duration_frames: Minimum duration in frames to count as recovery
        fps: Frames per second

    Returns:
        Dictionary with recovery metrics
    """
    if angle_series.empty:
        return {
            'frequency_per_minute': 0.0,
            'total_recovery_time': 0.0,
            'avg_recovery_duration': 0.0,
            'num_recovery_periods': 0
        }

    # Identify neutral periods (angle <= neutral_max)
    is_neutral = (angle_series <= neutral_max).astype(int)

    # Find transitions
    diff = np.diff(np.concatenate([[0], is_neutral.values, [0]]))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    # Calculate durations
    recovery_periods = []
    for start, end in zip(starts, ends):
        duration_frames = end - start
        if duration_frames >= min_duration_frames:
            recovery_periods.append(duration_frames / fps)  # Convert to seconds

    total_minutes = len(angle_series) / fps / 60.0

    if total_minutes > 0:
        freq_per_min = len(recovery_periods) / total_minutes
    else:
        freq_per_min = 0.0

    return {
        'frequency_per_minute': float(freq_per_min),
        'total_recovery_time': float(sum(recovery_periods)),
        'avg_recovery_duration': float(np.mean(recovery_periods)) if recovery_periods else 0.0,
        'num_recovery_periods': len(recovery_periods)
    }


# ======================================================================
# NEW: Action level checking
# ======================================================================

def check_action_levels(metrics: Dict[str, float]) -> Dict[str, bool]:
    """
    Check if metrics exceed action levels from literature.

    Args:
        metrics: Dictionary with keys:
            - 'arm_time_above_30': Percentage time with arm >30°
            - 'arm_time_above_60': Percentage time with arm >60°
            - 'arm_median_velocity': Median arm velocity (°/s)
            - 'trunk_time_above_45': Percentage time with trunk >45°

    Returns:
        Dictionary of boolean flags indicating exceedances
    """
    flags = {}

    if 'arm_time_above_30' in metrics:
        flags['arm_30_exceeded'] = bool(metrics['arm_time_above_30'] > ACTION_LEVELS['arm_30_exceed'])

    if 'arm_time_above_60' in metrics:
        flags['arm_60_exceeded'] = bool(metrics['arm_time_above_60'] > ACTION_LEVELS['arm_60_exceed'])

    if 'arm_median_velocity' in metrics:
        flags['arm_velocity_exceeded'] = bool(metrics['arm_median_velocity'] > ACTION_LEVELS['arm_median_velocity_exceed'])

    if 'trunk_time_above_45' in metrics:
        flags['trunk_45_exceeded'] = bool(metrics['trunk_time_above_45'] > ACTION_LEVELS['trunk_45_exceed'])

    return flags


def get_action_level_description(flag: str) -> str:
    """
    Get human-readable description of an action level flag.

    Args:
        flag: Action level flag name (e.g., 'arm_30_exceeded')

    Returns:
        Description string
    """
    descriptions = {
        'arm_30_exceeded': f"Arm elevation >30° exceeds recommended limit (>50% of workday)",
        'arm_60_exceeded': f"Arm elevation >60° exceeds recommended limit (>10% of workday)",
        'arm_velocity_exceeded': f"Arm movement velocity exceeds recommended limit (>30°/s)",
        'trunk_45_exceeded': f"Trunk flexion >45° exceeds recommended limit (>1 hour/day)"
    }
    return descriptions.get(flag, flag.replace('_', ' ').title())


# ======================================================================
# NEW: Research results merging
# ======================================================================

def merge_research_results(results_list: List[Dict]) -> Dict:
    """
    Merge multiple research analysis results (e.g., from multiple subjects).

    Args:
        results_list: List of research analysis result dictionaries

    Returns:
        Merged results with averages
    """
    if not results_list:
        return {}

    merged = {
        'arm_elevation': {},
        'trunk_flexion': {},
        'velocity_metrics': {},
        'recovery_metrics': {},
        'action_level_flags': {},
        'summary': {}
    }

    # Collect all joint names
    all_arm_joints = set()
    all_trunk_joints = set()

    for res in results_list:
        if 'arm_elevation' in res:
            all_arm_joints.update(res['arm_elevation'].keys())
        if 'trunk_flexion' in res:
            all_trunk_joints.update(res['trunk_flexion'].keys())

    # Average arm elevation metrics
    for joint in all_arm_joints:
        merged['arm_elevation'][joint] = {}
        for thresh in ARM_ELEVATION_THRESHOLDS:
            values = [r['arm_elevation'][joint].get(thresh, 0)
                     for r in results_list if joint in r.get('arm_elevation', {})]
            if values:
                merged['arm_elevation'][joint][thresh] = float(np.mean(values))

    # Average trunk flexion metrics
    for joint in all_trunk_joints:
        merged['trunk_flexion'][joint] = {}
        for thresh in TRUNK_FLEXION_THRESHOLDS:
            values = [r['trunk_flexion'][joint].get(thresh, 0)
                     for r in results_list if joint in r.get('trunk_flexion', {})]
            if values:
                merged['trunk_flexion'][joint][thresh] = float(np.mean(values))

    # Calculate summary metrics
    arm_times_30 = []
    arm_times_60 = []
    trunk_times_45 = []

    for joint in all_arm_joints:
        if joint in merged['arm_elevation']:
            arm_times_30.append(merged['arm_elevation'][joint].get(30, 0))
            arm_times_60.append(merged['arm_elevation'][joint].get(60, 0))

    for joint in all_trunk_joints:
        if joint in merged['trunk_flexion']:
            trunk_times_45.append(merged['trunk_flexion'][joint].get(45, 0))

    merged['summary'] = {
        'arm_time_above_30': float(np.mean(arm_times_30)) if arm_times_30 else 0,
        'arm_time_above_60': float(np.mean(arm_times_60)) if arm_times_60 else 0,
        'trunk_time_above_45': float(np.mean(trunk_times_45)) if trunk_times_45 else 0
    }

    # Check action levels on merged data
    merged['action_level_flags'] = check_action_levels(merged['summary'])

    return merged


def validate_dataframe(df: pd.DataFrame, required_columns: List[str]) -> bool:
    """Validate DataFrame structure and content"""
    if df is None or df.empty:
        return False

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        logging.getLogger('autoposturecv').warning(f"Missing columns: {missing_columns}")
        return False

    # Check for NaN values in required columns
    for col in required_columns:
        if col in df.columns and df[col].isna().all():
            logging.getLogger('autoposturecv').warning(f"Column {col} contains only NaN values")
            return False

    return True


def validate_video_file(video_path: str, max_size_gb: float = 2.0) -> bool:
    """Validate video file exists and is readable

    Args:
        video_path: Path to video file
        max_size_gb: Maximum file size in GB (default 2.0)

    Returns:
        True if valid, raises exception otherwise

    Raises:
        FileNotFoundError: If video file doesn't exist
        ValueError: If video is too large or invalid format
    """
    from pathlib import Path

    video_file = Path(video_path)

    if not video_file.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Check file size
    file_size_gb = video_file.stat().st_size / (1024**3)
    if file_size_gb > max_size_gb:
        raise ValueError(f"Video file too large: {file_size_gb:.2f}GB (max {max_size_gb}GB)")

    # Validate video can be opened
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video file: {video_path}")

    # Check video has frames
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise ValueError(f"Video has no frames: {video_path}")

    cap.release()
    logging.getLogger('autoposturecv').info(f"Video validated: {frame_count} frames, {file_size_gb:.2f}GB")
    return True