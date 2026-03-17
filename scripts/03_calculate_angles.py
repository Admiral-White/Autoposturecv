#!/usr/bin/env python3
"""
# calculate_angles

Joint angle calculation script for AutoPostureCV
==================================================

Calculates biomechanical angles from pose landmark data.
Supports all 15 joints with 3-point and 2-point angle calculations,
velocity computation, and movement analysis.

Version: 1.2.0
Last Updated: 2026-03-14
----------------------------------------------------------------------
CHANGES IN THIS VERSION (1.2.0):
- ADDED: HIPE study compliance - day filtering (≥330 minutes valid data)
- ADDED: HIPE study compliance - first 6-hour analysis window
- ADDED: Duration metadata for filtering decisions
- FIXED: All previous fixes preserved
----------------------------------------------------------------------
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os
import json
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.biomechanics import BiomechanicsCalculator
from src.utils import load_config, setup_logging, load_calibration
from src.constants import JOINT_INDICES, JOINT_PAIRS, THREE_POINT_JOINTS, TWO_POINT_JOINTS
from src.visualizer import ResultVisualizer

# ======================================================================
# Import research constants and classes
# ======================================================================
try:
    from src.constants import (
        ARM_ELEVATION_THRESHOLDS,
        TRUNK_FLEXION_THRESHOLDS,
        VELOCITY_LOW_MAX,
        VELOCITY_HIGH_MIN,
        VELOCITY_ACTION_MEDIAN,
        ACTION_LEVELS
    )
    from src.ergonomics import ResearchExposureAnalyzer

    RESEARCH_AVAILABLE = True
except ImportError:
    RESEARCH_AVAILABLE = False
    ARM_ELEVATION_THRESHOLDS = [30, 60, 90]
    TRUNK_FLEXION_THRESHOLDS = [30, 45, 60, 90]
    VELOCITY_LOW_MAX = 2.5
    VELOCITY_HIGH_MIN = 45.0
    VELOCITY_ACTION_MEDIAN = 30.0
    ACTION_LEVELS = {
        'arm_30_exceed': 50.0,
        'arm_60_exceed': 10.0,
        'arm_median_velocity_exceed': 30.0,
        'trunk_45_exceed': 12.5
    }


    # Create placeholder if class not available
    class ResearchExposureAnalyzer:
        def __init__(self, config):
            self.config = config

        def analyze_joint_exposure(self, df, velocity_df=None):
            return {}

logger = setup_logging()


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Calculate joint angles from pose data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic angle calculation
  python scripts/03_calculate_angles.py --input poses.csv --output angles.csv

  # Calculate with velocities and movement analysis
  python scripts/03_calculate_angles.py --input poses.csv --output angles/ --calculate-velocities --movement-analysis

  # NEW: With zero-reference calibration
  python scripts/03_calculate_angles.py --input poses.csv --output angles/ --calibration-file calibration.json --apply-calibration

  # NEW: Calculate research-aligned metrics
  python scripts/03_calculate_angles.py --input poses.csv --output angles/ --research-metrics --check-action-levels

  # Batch processing multiple pose files
  python scripts/03_calculate_angles.py --input poses/ --output angles/ --batch

  # Generate visualizations
  python scripts/03_calculate_angles.py --input poses.csv --output angles/ --visualize

  # Filter by confidence
  python scripts/03_calculate_angles.py --input poses.csv --output angles.csv --min-confidence 0.7

  # HIPE study compliance (default: 330 min minimum, first 6 hours)
  python scripts/03_calculate_angles.py --input poses.csv --output angles/ --hipe-compliance
        """
    )

    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input CSV file(s) with pose data or directory')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Output directory or file for angle data')
    parser.add_argument('--config', '-c', type=str, default='config/default.yaml',
                        help='Configuration file path')

    # ======================================================================
    # Calibration options
    # ======================================================================
    parser.add_argument('--calibration-file', type=str,
                        help='Path to calibration file for zero-reference posture')
    parser.add_argument('--apply-calibration', action='store_true',
                        help='Apply calibration to subtract reference angles')
    parser.add_argument('--save-calibrated-angles', action='store_true',
                        help='Save both raw and calibrated angles')

    # ======================================================================
    # Research metrics options
    # ======================================================================
    parser.add_argument('--research-metrics', action='store_true',
                        help='Calculate research-aligned exposure metrics')
    parser.add_argument('--check-action-levels', action='store_true',
                        help='Check and flag action level exceedances')
    parser.add_argument('--velocity-categories', action='store_true',
                        help='Calculate velocity category percentages (low/medium/high)')
    parser.add_argument('--recovery-metrics', action='store_true',
                        help='Calculate neutral posture recovery metrics')

    # ======================================================================
    # HIPE Study Compliance Options
    # ======================================================================
    parser.add_argument('--hipe-compliance', action='store_true',
                        help='Apply HIPE study filtering (≥330 min valid, first 6 hours)')
    parser.add_argument('--min-valid-minutes', type=float, default=330,
                        help='Minimum valid recording minutes for HIPE compliance (default: 330)')
    parser.add_argument('--analysis-window-hours', type=float, default=6.0,
                        help='First N hours to analyze for HIPE compliance (default: 6.0)')

    # Processing options
    parser.add_argument('--batch', action='store_true',
                        help='Process multiple files in batch mode')
    parser.add_argument('--calculate-velocities', action='store_true',
                        help='Calculate angular velocities')
    parser.add_argument('--movement-analysis', action='store_true',
                        help='Perform movement analysis (smoothness, frequency)')
    parser.add_argument('--static-detection', action='store_true',
                        help='Detect static posture periods')
    parser.add_argument('--fps', type=float, default=None,
                        help='Override FPS (default: from config or estimate)')

    # Filtering options
    parser.add_argument('--min-confidence', type=float, default=0.5,
                        help='Minimum confidence threshold for landmarks')
    parser.add_argument('--smoothing-window', type=int, default=5,
                        help='Window size for angle smoothing')
    parser.add_argument('--filter-type', type=str, default='savgol',
                        choices=['savgol', 'moving_average', 'none'],
                        help='Type of smoothing filter')

    # Output options
    parser.add_argument('--format', type=str, nargs='+',
                        choices=['csv', 'json', 'parquet', 'all'],
                        default=['csv'],
                        help='Output format(s)')
    parser.add_argument('--include-metadata', action='store_true', default=True,
                        help='Include metadata in output')
    parser.add_argument('--separate-files', action='store_true',
                        help='Save each joint to separate file')
    parser.add_argument('--save-percentiles', action='store_true',
                        help='Save percentile analysis (including P10)')

    # Visualization options
    parser.add_argument('--visualize', '-v', action='store_true',
                        help='Generate visualizations of angle time series')
    parser.add_argument('--plot-joints', type=str, nargs='+',
                        help='Specific joints to plot (default: all)')
    parser.add_argument('--plot-percentiles', action='store_true',
                        help='Generate percentile plots with research thresholds')
    parser.add_argument('--plot-research-metrics', action='store_true',
                        help='Generate research metric visualizations')

    # Performance options
    parser.add_argument('--chunk-size', type=int, default=1000,
                        help='Process data in chunks to save memory')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose logging')

    return parser.parse_args()


def load_pose_data(filepath: Path, min_confidence: float = 0.5) -> pd.DataFrame:
    """
    Load pose data from CSV file.

    Args:
        filepath: Path to CSV file
        min_confidence: Minimum confidence threshold

    Returns:
        DataFrame with pose data
    """
    logger.info(f"Loading pose data from {filepath}")

    if not filepath.exists():
        raise FileNotFoundError(f"File not found: {filepath}")

    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} frames with {len(df.columns)} columns")

    # Filter by confidence if column exists
    if 'confidence_avg' in df.columns:
        original_len = len(df)
        df = df[df['confidence_avg'] >= min_confidence].copy()
        logger.info(f"Filtered to {len(df)} frames (confidence >= {min_confidence})")

    return df


def convert_dataframe_to_poses(df: pd.DataFrame, min_confidence: float,
                               calibration_applied: bool = False) -> List[Dict]:
    """
    Convert DataFrame back to pose list format for the calculator.

    FIXED: Now maintains joint names in landmarks dictionary for calibration.

    Args:
        df: DataFrame with pose data
        min_confidence: Minimum confidence threshold
        calibration_applied: Whether calibration was already applied

    Returns:
        List of pose dictionaries with proper landmark format
    """
    poses = []

    # Build a reverse mapping from MediaPipe index to joint name
    # This uses JOINT_INDICES from constants
    index_to_joint = {v: k for k, v in JOINT_INDICES.items()}

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Converting to pose format"):
        # Create landmarks dictionary with joint names as keys
        landmarks = {}

        # Check if we have landmark columns in the format 'landmark_{idx}_x'
        landmark_cols_exist = any(col.startswith('landmark_') for col in df.columns)

        if landmark_cols_exist:
            # Original format: landmark_11_x, landmark_11_y, etc.
            # Extract all landmark indices from column names
            landmark_indices = set()
            for col in df.columns:
                if col.startswith('landmark_'):
                    parts = col.split('_')
                    if len(parts) >= 2 and parts[1].isdigit():
                        landmark_indices.add(int(parts[1]))

            for lm_idx in landmark_indices:
                x = row.get(f'landmark_{lm_idx}_x', 0)
                y = row.get(f'landmark_{lm_idx}_y', 0)
                z = row.get(f'landmark_{lm_idx}_z', 0)
                vis = row.get(f'landmark_{lm_idx}_vis', 1.0)

                # Get joint name from index
                joint_name = index_to_joint.get(lm_idx)
                if joint_name:
                    landmarks[joint_name] = (x, y, z)
        else:
            # New format: direct joint name columns? (less likely)
            # For now, create empty landmarks dict
            pass

        # Create pose entry
        pose = {
            'frame_number': int(row.get('frame_idx', idx)),
            'timestamp': float(row.get('timestamp', idx / 30.0)),
            'landmarks': landmarks,
            'confidence': {
                'average': float(row.get('confidence_avg', 1.0)),
                'min': float(row.get('confidence_min', 1.0))
            }
        }

        # Add calibration flag if applicable
        if calibration_applied:
            pose['calibration_applied'] = True

        poses.append(pose)

    logger.info(f"Converted {len(poses)} frames to pose format with joint names")
    return poses


def calculate_angles_batch(poses: List[Dict], calculator: BiomechanicsCalculator,
                           args, calibration_data: Dict = None) -> Tuple[pd.DataFrame, Dict]:
    """
    Calculate angles in batches to manage memory.

    Args:
        poses: List of pose dictionaries
        calculator: BiomechanicsCalculator instance
        args: Command line arguments
        calibration_data: Optional calibration reference angles

    Returns:
        Tuple of (angles_df, movement_characteristics)
    """
    all_angles = []
    chunk_size = args.chunk_size

    # Apply calibration if provided
    if calibration_data:
        calculator.set_calibration(calibration_data)
        logger.info(f"Applied calibration with {len(calibration_data)} reference angles")

    for i in tqdm(range(0, len(poses), chunk_size), desc="Calculating angles"):
        chunk = poses[i:i + chunk_size]

        # Calculate angles using appropriate method based on calibration
        if calibration_data and hasattr(calculator, 'calculate_angles_relative_to_calibration'):
            chunk_angles = []
            for pose in chunk:
                if pose.get('landmarks'):
                    # Use the calibration-aware method
                    angles = calculator.calculate_angles_relative_to_calibration(
                        pose['landmarks'],
                        {}  # visibility dict (empty for now)
                    )
                    if angles:
                        frame_data = {
                            'frame_number': pose.get('frame_number', i),
                            'timestamp': pose.get('timestamp', i / 30.0)
                        }
                        # Add all calculated angles
                        for joint_name, angle_value in angles.items():
                            frame_data[f'{joint_name}_angle'] = angle_value
                        chunk_angles.append(frame_data)
            if chunk_angles:
                chunk_df = pd.DataFrame(chunk_angles)
            else:
                chunk_df = pd.DataFrame()
        else:
            # Use standard method
            chunk_df = calculator.calculate_angles_from_poses(chunk)

        if not chunk_df.empty:
            all_angles.append(chunk_df)

    # Combine all chunks
    if all_angles:
        angles_df = pd.concat(all_angles, ignore_index=True)
    else:
        angles_df = pd.DataFrame()

    # Calculate velocities if requested
    if args.calculate_velocities and not angles_df.empty:
        fps = args.fps or 30
        velocity_df = calculator.calculate_velocity_series(angles_df, fps)

        # Add velocity columns to angles_df
        for col in velocity_df.columns:
            if col not in ['frame_number', 'timestamp']:
                angles_df[f'{col}_velocity'] = velocity_df[col]

    # Calculate movement characteristics if requested
    movement_char = {}
    if args.movement_analysis and not angles_df.empty:
        if hasattr(calculator, 'calculate_movement_characteristics'):
            movement_char = calculator.calculate_movement_characteristics(angles_df)

    # Detect static postures if requested
    if args.static_detection and not angles_df.empty:
        if hasattr(calculator, 'detect_static_postures'):
            static_df = calculator.detect_static_postures(angles_df)
            if 'is_static' in static_df.columns:
                angles_df['is_static'] = static_df['is_static']

    return angles_df, movement_char


# ======================================================================
# HIPE Study Compliance Functions
# ======================================================================

def apply_hipe_filtering(angles_df: pd.DataFrame,
                         min_valid_minutes: float = 330,
                         analysis_window_hours: float = 6.0,
                         fps: float = 30.0) -> Tuple[pd.DataFrame, Dict]:
    """
    Apply HIPE study filtering rules:
    1. Exclude if total valid duration < min_valid_minutes
    2. Trim to first analysis_window_hours of data

    Args:
        angles_df: DataFrame with angle data
        min_valid_minutes: Minimum valid recording minutes
        analysis_window_hours: First N hours to analyze
        fps: Frames per second

    Returns:
        Tuple of (filtered_df, filter_metadata)
    """
    filter_metadata = {
        'hipe_applied': True,
        'original_frames': len(angles_df),
        'original_duration_minutes': len(angles_df) / fps / 60,
        'min_valid_minutes': min_valid_minutes,
        'analysis_window_hours': analysis_window_hours,
        'filtered_out': False,
        'filter_reason': None
    }

    if angles_df.empty:
        filter_metadata['filtered_out'] = True
        filter_metadata['filter_reason'] = 'Empty dataframe'
        return angles_df, filter_metadata

    # Check if we have timestamp column
    has_timestamp = 'timestamp' in angles_df.columns

    if has_timestamp:
        # Calculate actual duration from timestamps
        duration_seconds = angles_df['timestamp'].iloc[-1] - angles_df['timestamp'].iloc[0]
        duration_minutes = duration_seconds / 60
    else:
        # Estimate duration from frame count
        duration_minutes = len(angles_df) / fps / 60

    filter_metadata['duration_minutes'] = duration_minutes

    # Rule 1: Check minimum valid duration
    if duration_minutes < min_valid_minutes:
        logger.warning(f"HIPE compliance: Recording too short ({duration_minutes:.1f} min < {min_valid_minutes} min)")
        filter_metadata['filtered_out'] = True
        filter_metadata['filter_reason'] = f'Duration {duration_minutes:.1f} min < {min_valid_minutes} min'
        # Return empty DataFrame but keep metadata
        return pd.DataFrame(), filter_metadata

    # Rule 2: Trim to first N hours
    analysis_window_seconds = analysis_window_hours * 3600

    if has_timestamp:
        # Trim based on timestamp
        start_time = angles_df['timestamp'].iloc[0]
        end_time = start_time + analysis_window_seconds

        trimmed_df = angles_df[angles_df['timestamp'] <= end_time].copy()
        trimmed_frames = len(trimmed_df)

        logger.info(f"HIPE compliance: Trimmed to first {analysis_window_hours} hours "
                    f"({trimmed_frames} frames of {len(angles_df)} total)")

        filter_metadata['trimmed_frames'] = trimmed_frames
        filter_metadata['trimmed_duration_minutes'] = trimmed_frames / fps / 60

        return trimmed_df, filter_metadata
    else:
        # Trim based on frame count
        max_frames = int(analysis_window_seconds * fps)
        trimmed_df = angles_df.iloc[:max_frames].copy()

        logger.info(f"HIPE compliance: Trimmed to first {max_frames} frames "
                    f"({analysis_window_hours} hours at {fps} fps)")

        filter_metadata['trimmed_frames'] = len(trimmed_df)
        filter_metadata['trimmed_duration_minutes'] = len(trimmed_df) / fps / 60

        return trimmed_df, filter_metadata


# ======================================================================
# Research metrics calculation
# ======================================================================

def calculate_research_metrics(angles_df: pd.DataFrame, velocity_df: Optional[pd.DataFrame],
                               args, config: Dict) -> Dict:
    """
    Calculate research-aligned exposure metrics.

    Args:
        angles_df: DataFrame with angle data
        velocity_df: DataFrame with velocity data (optional)
        args: Command line arguments
        config: Configuration dictionary

    Returns:
        Dictionary with research metrics
    """
    if angles_df.empty:
        return {}

    # Set FPS
    fps = args.fps or config.get('system', {}).get('fps', 30)

    # Create analyzer config
    analyzer_config = {'system': {'fps': fps}}

    # Initialize analyzer
    analyzer = ResearchExposureAnalyzer(analyzer_config)

    # Calculate metrics with velocity data if available
    research_results = analyzer.analyze_joint_exposure(angles_df, velocity_df)

    # Log action levels if checking
    if args.check_action_levels and 'action_level_flags' in research_results:
        flags = research_results['action_level_flags']
        exceeded = [k for k, v in flags.items() if v]
        if exceeded:
            logger.warning(f"Action levels exceeded: {', '.join(exceeded)}")
        else:
            logger.info("All action levels within limits")

    return research_results


def calculate_percentile_analysis(angles_df: pd.DataFrame) -> Dict:
    """
    Calculate percentile analysis including P10 for research.

    Args:
        angles_df: DataFrame with angle data

    Returns:
        Dictionary with percentile data
    """
    angle_cols = [col for col in angles_df.columns if col.endswith('_angle')]

    if not angle_cols:
        return {}

    percentiles = [10, 25, 50, 75, 90, 95]
    results = {}

    for col in angle_cols:
        joint = col.replace('_angle', '')
        values = angles_df[col].dropna().values

        if len(values) > 0:
            p_values = np.percentile(values, percentiles)
            results[joint] = {
                f'p{p}': float(val) for p, val in zip(percentiles, p_values)
            }

    return results


def save_research_metrics(research_results: Dict, output_path: Path, base_name: str):
    """
    Save research metrics to JSON.

    Args:
        research_results: Research metrics dictionary
        output_path: Output directory
        base_name: Base filename
    """
    if not research_results:
        return

    filepath = output_path / f"{base_name}_research_metrics.json"
    with open(filepath, 'w') as f:
        json.dump(research_results, f, indent=2, default=str)

    logger.info(f"Research metrics saved to {filepath}")


def save_angles(angles_df: pd.DataFrame, output_path: Path, base_name: str, args):
    """
    Save angle data in specified formats.

    Args:
        angles_df: DataFrame with angle data
        output_path: Output directory
        base_name: Base filename
        args: Command line arguments
    """
    if angles_df.empty:
        logger.warning("No angle data to save")
        return []

    formats = args.format
    if 'all' in formats:
        formats = ['csv', 'json', 'parquet']

    saved_files = []

    for fmt in formats:
        try:
            if fmt == 'csv':
                filepath = output_path / f"{base_name}_angles.csv"
                angles_df.to_csv(filepath, index=False)
                saved_files.append(filepath)
                logger.info(f"Saved angles to {filepath}")

            elif fmt == 'json':
                filepath = output_path / f"{base_name}_angles.json"
                angles_df.to_json(filepath, orient='records', indent=2)
                saved_files.append(filepath)
                logger.info(f"Saved angles to {filepath}")

            elif fmt == 'parquet':
                filepath = output_path / f"{base_name}_angles.parquet"
                angles_df.to_parquet(filepath, index=False, compression='snappy')
                saved_files.append(filepath)
                logger.info(f"Saved angles to {filepath}")

        except Exception as e:
            logger.error(f"Failed to save {fmt} format: {e}")

    # Save separate files for each joint if requested
    if args.separate_files:
        angle_cols = [col for col in angles_df.columns if col.endswith('_angle')]
        joints_dir = output_path / f"{base_name}_joints"
        joints_dir.mkdir(exist_ok=True)

        for col in angle_cols:
            joint_name = col.replace('_angle', '')
            joint_df = angles_df[['frame_number', 'timestamp', col]].copy()
            if f'{col}_velocity' in angles_df.columns:
                joint_df[f'{joint_name}_velocity'] = angles_df[f'{col}_velocity']
            joint_file = joints_dir / f"{joint_name}_angles.csv"
            joint_df.to_csv(joint_file, index=False)

        logger.info(f"Saved individual joint files to {joints_dir}")

    return saved_files


def save_movement_characteristics(movement_char: Dict, output_path: Path, base_name: str):
    """
    Save movement characteristics to JSON.

    Args:
        movement_char: Movement characteristics dictionary
        output_path: Output directory
        base_name: Base filename
    """
    if not movement_char:
        return

    filepath = output_path / f"{base_name}_movement_analysis.json"
    with open(filepath, 'w') as f:
        json.dump(movement_char, f, indent=2, default=str)

    logger.info(f"Movement analysis saved to {filepath}")


def generate_visualizations(angles_df: pd.DataFrame, output_path: Path, base_name: str, args,
                            research_results: Dict = None):
    """
    Generate visualizations of angle data.

    Args:
        angles_df: DataFrame with angle data
        output_path: Output directory
        base_name: Base filename
        args: Command line arguments
        research_results: Optional research metrics for enhanced plotting
    """
    if angles_df.empty:
        return

    # Create plots directory
    plots_dir = output_path / f"{base_name}_plots"
    plots_dir.mkdir(exist_ok=True)

    # Get angle columns
    angle_cols = [col for col in angles_df.columns if col.endswith('_angle')]

    if args.plot_joints:
        # Filter to specified joints
        filtered_cols = []
        for col in angle_cols:
            for joint in args.plot_joints:
                if joint.lower() in col.lower():
                    filtered_cols.append(col)
                    break
        angle_cols = filtered_cols

    if not angle_cols:
        logger.warning("No joints to plot")
        return

    # Create time array
    if 'timestamp' in angles_df.columns:
        time = angles_df['timestamp'].values
        time_label = 'Time (seconds)'
    else:
        time = np.arange(len(angles_df))
        time_label = 'Frame'

    # Plot each joint
    for col in angle_cols:
        joint_name = col.replace('_angle', '').replace('_', ' ').title()

        plt.figure(figsize=(12, 6))
        plt.plot(time, angles_df[col].values, linewidth=1, color='blue')
        plt.xlabel(time_label)
        plt.ylabel('Angle (degrees)')
        plt.title(f'{joint_name} Angle Over Time')
        plt.grid(True, alpha=0.3)

        # Add research-aligned threshold lines
        if 'arm' in col.lower() or 'shoulder' in col.lower():
            thresholds = [(30, 'orange', '30°'), (60, 'red', '60°'), (90, 'darkred', '90°')]
        elif 'trunk' in col.lower():
            thresholds = [(30, 'yellow', '30°'), (45, 'orange', '45°'), (60, 'red', '60°'), (90, 'darkred', '90°')]
        else:
            thresholds = [(20, 'green', '20°'), (45, 'orange', '45°'), (60, 'red', '60°')]

        for thresh, color, label in thresholds:
            plt.axhline(y=thresh, color=color, linestyle='--', alpha=0.5, label=label)

        # Add action level lines if research results available
        if research_results and 'action_level_flags' in research_results:
            if 'arm_60_exceeded' in research_results['action_level_flags'] and 'arm' in col.lower():
                if research_results['action_level_flags']['arm_60_exceeded']:
                    plt.axhline(y=ACTION_LEVELS['arm_60_exceed'], color='red',
                                linestyle=':', alpha=0.8, linewidth=2, label='Action Level (10%)')

        # Add static periods if available
        if 'is_static' in angles_df.columns:
            static_periods = angles_df['is_static'].values
            y_range = plt.ylim()
            plt.fill_between(time, y_range[0], y_range[1],
                             where=static_periods, color='gray', alpha=0.2, label='Static')

        plt.legend(loc='upper right')
        plt.tight_layout()

        plot_file = plots_dir / f"{col.replace('_angle', '')}_timeseries.png"
        plt.savefig(plot_file, dpi=100, bbox_inches='tight')
        plt.close()

    # Create percentile plot if requested
    if args.plot_percentiles:
        create_percentile_plot(angles_df, plots_dir, base_name)

    # Create research metric plots if requested
    if args.plot_research_metrics and research_results:
        create_research_metric_plots(research_results, plots_dir, base_name)

    logger.info(f"Visualizations saved to {plots_dir}")


def create_percentile_plot(angles_df: pd.DataFrame, plots_dir: Path, base_name: str):
    """
    Create percentile plot for all joints including P10.

    Args:
        angles_df: DataFrame with angle data
        plots_dir: Directory to save plot
        base_name: Base filename
    """
    angle_cols = [col for col in angles_df.columns if col.endswith('_angle')]

    if not angle_cols:
        return

    # Calculate percentiles including P10
    percentiles = [10, 25, 50, 75, 90, 95]
    data = []
    joint_names = []

    for col in angle_cols:
        joint_name = col.replace('_angle', '').replace('_', ' ').title()
        joint_names.append(joint_name)

        values = angles_df[col].dropna().values
        if len(values) > 0:
            p_values = np.percentile(values, percentiles)
            data.append(p_values)

    if not data:
        return

    data = np.array(data)

    # Create plot
    fig, ax = plt.subplots(figsize=(14, max(6, len(joint_names) * 0.4)))

    y_pos = np.arange(len(joint_names))

    # Plot box plot style with P10
    for i, (p10, p25, p50, p75, p90, p95) in enumerate(data):
        # Draw horizontal lines for percentiles
        ax.plot([p10, p95], [i, i], color='gray', linewidth=1, alpha=0.7)
        ax.plot([p25, p75], [i, i], color='blue', linewidth=3, alpha=0.7)
        ax.plot(p50, i, 'ro', markersize=6)

        # Add percentile labels
        ax.text(p10, i - 0.2, f'{p10:.0f}', ha='right', va='top', fontsize=8)
        ax.text(p90, i - 0.2, f'{p90:.0f}', ha='left', va='top', fontsize=8)

    ax.set_xlabel('Angle (degrees)')
    ax.set_ylabel('Joint')
    ax.set_title('Angle Percentiles by Joint (Including P10)')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(joint_names)
    ax.grid(True, alpha=0.3, axis='x')

    # Add research-aligned threshold lines
    for thresh, color, label in [(30, 'orange', '30°'), (45, 'red', '45°'), (60, 'darkred', '60°')]:
        ax.axvline(x=thresh, color=color, linestyle='--', alpha=0.5, label=label)

    plt.legend()
    plt.tight_layout()

    plot_file = plots_dir / f"{base_name}_percentiles.png"
    plt.savefig(plot_file, dpi=100, bbox_inches='tight')
    plt.close()


def create_research_metric_plots(research_results: Dict, plots_dir: Path, base_name: str):
    """
    Create visualizations for research metrics.

    Args:
        research_results: Research metrics dictionary
        plots_dir: Directory to save plot
        base_name: Base filename
    """
    # Arm elevation plot
    if 'arm_elevation' in research_results and research_results['arm_elevation']:
        fig, ax = plt.subplots(figsize=(12, 6))

        joints = []
        time_30 = []
        time_60 = []
        time_90 = []

        for joint, thresholds in research_results['arm_elevation'].items():
            joints.append(joint.replace('_', ' ').title())
            time_30.append(thresholds.get(30, 0))
            time_60.append(thresholds.get(60, 0))
            time_90.append(thresholds.get(90, 0))

        x = np.arange(len(joints))
        width = 0.25

        ax.bar(x - width, time_30, width, label='>30°', color='lightblue', alpha=0.7)
        ax.bar(x, time_60, width, label='>60°', color='orange', alpha=0.7)
        ax.bar(x + width, time_90, width, label='>90°', color='red', alpha=0.7)

        ax.axhline(y=ACTION_LEVELS['arm_30_exceed'], color='blue', linestyle='--',
                   alpha=0.5, label=f'Action 30° ({ACTION_LEVELS["arm_30_exceed"]}%)')
        ax.axhline(y=ACTION_LEVELS['arm_60_exceed'], color='red', linestyle='--',
                   alpha=0.5, label=f'Action 60° ({ACTION_LEVELS["arm_60_exceed"]}%)')

        ax.set_xlabel('Joint')
        ax.set_ylabel('Time Above Threshold (%)')
        ax.set_title('Arm Elevation Exposure')
        ax.set_xticks(x)
        ax.set_xticklabels(joints, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plot_file = plots_dir / f"{base_name}_arm_elevation.png"
        plt.savefig(plot_file, dpi=100, bbox_inches='tight')
        plt.close()

    # Trunk flexion plot
    if 'trunk_flexion' in research_results and research_results['trunk_flexion']:
        fig, ax = plt.subplots(figsize=(12, 6))

        joints = []
        time_30 = []
        time_45 = []
        time_60 = []
        time_90 = []

        for joint, thresholds in research_results['trunk_flexion'].items():
            joints.append(joint.replace('_', ' ').title())
            time_30.append(thresholds.get(30, 0))
            time_45.append(thresholds.get(45, 0))
            time_60.append(thresholds.get(60, 0))
            time_90.append(thresholds.get(90, 0))

        x = np.arange(len(joints))
        width = 0.2

        ax.bar(x - 1.5 * width, time_30, width, label='>30°', color='lightgreen', alpha=0.7)
        ax.bar(x - 0.5 * width, time_45, width, label='>45°', color='yellow', alpha=0.7)
        ax.bar(x + 0.5 * width, time_60, width, label='>60°', color='orange', alpha=0.7)
        ax.bar(x + 1.5 * width, time_90, width, label='>90°', color='red', alpha=0.7)

        ax.axhline(y=ACTION_LEVELS['trunk_45_exceed'], color='red', linestyle='--',
                   alpha=0.5, label=f'Action 45° ({ACTION_LEVELS["trunk_45_exceed"]}%)')

        ax.set_xlabel('Joint')
        ax.set_ylabel('Time Above Threshold (%)')
        ax.set_title('Trunk Flexion Exposure')
        ax.set_xticks(x)
        ax.set_xticklabels(joints, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()
        plot_file = plots_dir / f"{base_name}_trunk_flexion.png"
        plt.savefig(plot_file, dpi=100, bbox_inches='tight')
        plt.close()


def save_metadata(angles_df: pd.DataFrame, movement_char: Dict, research_results: Dict,
                  output_path: Path, base_name: str, args, calibration_data: Dict = None,
                  hipe_metadata: Dict = None):
    """
    Save metadata about the angle calculation.

    Args:
        angles_df: DataFrame with angle data
        movement_char: Movement characteristics dictionary
        research_results: Research metrics dictionary
        output_path: Output directory
        base_name: Base filename
        args: Command line arguments
        calibration_data: Optional calibration data
        hipe_metadata: Optional HIPE filtering metadata
    """
    metadata = {
        'calculation_date': pd.Timestamp.now().isoformat(),
        'total_frames': len(angles_df),
        'joints_calculated': [col.replace('_angle', '') for col in angles_df.columns if col.endswith('_angle')],
        'has_velocities': any(col.endswith('_velocity') for col in angles_df.columns),
        'movement_analysis': bool(movement_char),
        'research_metrics': bool(research_results),
        'config': {
            'min_confidence': args.min_confidence,
            'smoothing_window': args.smoothing_window,
            'filter_type': args.filter_type,
            'calculate_velocities': args.calculate_velocities,
            'fps': args.fps
        },
        'command_line': ' '.join(sys.argv)
    }

    # Add calibration info
    if calibration_data:
        metadata['calibration'] = {
            'applied': args.apply_calibration,
            'file': args.calibration_file,
            'num_reference_angles': len(calibration_data)
        }

    # Add HIPE filtering metadata
    if hipe_metadata:
        metadata['hipe_filtering'] = hipe_metadata

    # Add action level info
    if research_results and 'action_level_flags' in research_results:
        metadata['action_levels_exceeded'] = research_results['action_level_flags']

    filepath = output_path / f"{base_name}_angle_metadata.json"
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)

    logger.info(f"Metadata saved to {filepath}")


def process_single_file(input_file: Path, output_dir: Path, args):
    """
    Process a single pose file.

    Args:
        input_file: Path to input CSV file
        output_dir: Output directory
        args: Command line arguments
    """
    logger.info(f"Processing {input_file.name}")

    # Load calibration data if provided
    calibration_data = None
    if args.calibration_file:
        try:
            calibration_data = load_calibration(args.calibration_file)
            logger.info(f"Loaded calibration from {args.calibration_file}")
        except Exception as e:
            logger.error(f"Failed to load calibration file: {e}")
            # Continue without calibration

    # Determine if calibration should be applied
    apply_calib = args.apply_calibration and calibration_data is not None

    # Load pose data
    df = load_pose_data(input_file, args.min_confidence)

    if df.empty:
        logger.warning(f"No valid pose data in {input_file.name}")
        return

    # Convert to pose format with proper joint names
    poses = convert_dataframe_to_poses(df, args.min_confidence, apply_calib)

    if not poses:
        logger.warning(f"Failed to convert pose data from {input_file.name}")
        return

    # Initialize calculator with config
    config = load_config(args.config)
    biomechanics_config = config.get('biomechanics', {})
    biomechanics_config.update({
        'calculate_velocity': args.calculate_velocities,
        'smoothing_window': args.smoothing_window,
        'filter_type': args.filter_type,
        'fps': args.fps if args.fps else config.get('system', {}).get('fps', 30)
    })

    calculator = BiomechanicsCalculator(biomechanics_config)

    # Calculate angles
    angles_df, movement_char = calculate_angles_batch(poses, calculator, args,
                                                      calibration_data if apply_calib else None)

    if angles_df.empty:
        logger.warning(f"No angles calculated from {input_file.name}")
        return

    # Get FPS for duration calculations
    fps = args.fps or config.get('system', {}).get('fps', 30)

    # Apply HIPE compliance filtering if requested
    hipe_metadata = None
    if args.hipe_compliance:
        logger.info("Applying HIPE study compliance filtering")
        angles_df, hipe_metadata = apply_hipe_filtering(
            angles_df,
            min_valid_minutes=args.min_valid_minutes,
            analysis_window_hours=args.analysis_window_hours,
            fps=fps
        )

        if angles_df.empty:
            logger.warning(f"File {input_file.name} excluded by HIPE criteria: {hipe_metadata['filter_reason']}")
            # Still save metadata to document exclusion
            save_metadata(angles_df, movement_char, None, output_dir,
                          input_file.stem.replace('_poses', ''), args,
                          calibration_data, hipe_metadata)
            return

    # Calculate velocities for research metrics
    velocity_df = None
    if args.research_metrics and args.calculate_velocities:
        velocity_df = calculator.calculate_velocity_series(angles_df, fps)

    # Calculate research metrics if requested
    research_results = None
    if args.research_metrics and not angles_df.empty:
        research_results = calculate_research_metrics(angles_df, velocity_df, args, config)

    # Save angles
    base_name = input_file.stem.replace('_poses', '')
    save_angles(angles_df, output_dir, base_name, args)

    # Save movement characteristics
    if movement_char:
        save_movement_characteristics(movement_char, output_dir, base_name)

    # Save research metrics
    if research_results:
        save_research_metrics(research_results, output_dir, base_name)

    # Generate visualizations
    if args.visualize:
        generate_visualizations(angles_df, output_dir, base_name, args, research_results)

    # Save metadata
    if args.include_metadata:
        save_metadata(angles_df, movement_char, research_results,
                      output_dir, base_name, args, calibration_data, hipe_metadata)

    logger.info(f"Completed processing {input_file.name}")
    return angles_df


def main():
    """Main execution function."""
    args = parse_arguments()

    # Setup logging
    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)

    # Determine input files
    input_path = Path(args.input)

    if input_path.is_file():
        # Single file mode
        input_files = [input_path]

        # Determine output
        output_path = Path(args.output)
        if output_path.suffix:  # If output has extension, treat as file
            output_dir = output_path.parent
            output_dir.mkdir(parents=True, exist_ok=True)
            # Will handle filename separately
        else:
            output_dir = output_path
            output_dir.mkdir(parents=True, exist_ok=True)

        process_single_file(input_path, output_dir, args)

    elif input_path.is_dir() and args.batch:
        # Batch mode - process all pose files in directory
        input_files = list(input_path.glob('*_poses.csv'))
        input_files.extend(input_path.glob('*_poses.parquet'))

        if not input_files:
            logger.error(f"No pose files found in {input_path}")
            sys.exit(1)

        logger.info(f"Found {len(input_files)} pose files to process")

        output_dir = Path(args.output)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = []
        excluded_files = []

        for input_file in tqdm(input_files, desc="Processing files"):
            try:
                angles_df = process_single_file(input_file, output_dir, args)
                if angles_df is not None:
                    results.append({
                        'file': input_file.name,
                        'frames': len(angles_df)
                    })
                else:
                    excluded_files.append(input_file.name)
            except Exception as e:
                logger.error(f"Failed to process {input_file.name}: {e}")
                excluded_files.append(input_file.name)

        # Save batch summary
        summary_path = output_dir / "batch_summary.json"
        with open(summary_path, 'w') as f:
            json.dump({
                'processed_files': results,
                'total_files': len(input_files),
                'successful': len(results),
                'excluded': len(excluded_files),
                'failed': len(input_files) - len(results) - len(excluded_files),
                'research_metrics_enabled': args.research_metrics,
                'calibration_used': args.calibration_file is not None,
                'hipe_compliance_applied': args.hipe_compliance
            }, f, indent=2, default=str)

        logger.info(f"Batch processing completed. Processed {len(results)}/{len(input_files)} files successfully.")
        if excluded_files:
            logger.info(f"Excluded {len(excluded_files)} files: {', '.join(excluded_files[:5])}")

    else:
        logger.error(f"Invalid input: {input_path}. Use --batch for directory processing.")
        sys.exit(1)


if __name__ == "__main__":
    main()