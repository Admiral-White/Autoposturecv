#!/usr/bin/env python3
"""
Joint angle calculation script for AutoPostureCV
==================================================

Calculates biomechanical angles from pose landmark data.
Supports all 15 joints with 3-point and 2-point angle calculations,
velocity computation, and movement analysis.

Features:
- Calculate angles for all 15 joints (neck, trunk, shoulders, elbows, wrists, hips, knees, ankles)
- 3-point angles for joint flexion/extension
- 2-point angles for body segment orientation
- Angular velocity calculation
- Movement smoothness analysis
- Static posture detection
- Multiple output formats
- Batch processing support
- Visualization of angle time series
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
from src.utils import load_config, setup_logging
from src.constants import JOINT_INDICES, JOINT_PAIRS, THREE_POINT_JOINTS, TWO_POINT_JOINTS
from src.visualizer import ResultVisualizer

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

  # Batch processing multiple pose files
  python scripts/03_calculate_angles.py --input poses/ --output angles/ --batch

  # Generate visualizations
  python scripts/03_calculate_angles.py --input poses.csv --output angles/ --visualize

  # Filter by confidence
  python scripts/03_calculate_angles.py --input poses.csv --output angles.csv --min-confidence 0.7
        """
    )

    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input CSV file(s) with pose data or directory')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Output directory or file for angle data')
    parser.add_argument('--config', '-c', type=str, default='config/default.yaml',
                        help='Configuration file path')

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

    # Visualization options
    parser.add_argument('--visualize', '-v', action='store_true',
                        help='Generate visualizations of angle time series')
    parser.add_argument('--plot-joints', type=str, nargs='+',
                        help='Specific joints to plot (default: all)')
    parser.add_argument('--plot-percentiles', action='store_true',
                        help='Generate percentile plots')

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


def convert_dataframe_to_poses(df: pd.DataFrame, min_confidence: float) -> List[Dict]:
    """
    Convert DataFrame back to pose list format for the calculator.

    Args:
        df: DataFrame with pose data
        min_confidence: Minimum confidence threshold

    Returns:
        List of pose dictionaries
    """
    poses = []

    # Identify landmark columns
    landmark_cols = {}
    for col in df.columns:
        if col.startswith('landmark_'):
            parts = col.split('_')
            if len(parts) >= 3:
                idx = parts[1]
                attr = parts[2]
                if idx not in landmark_cols:
                    landmark_cols[idx] = []
                landmark_cols[idx].append(attr)

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Converting to pose format"):
        # Create landmarks dictionary
        landmarks = {}

        for lm_idx, attrs in landmark_cols.items():
            lm_idx_int = int(lm_idx)

            # Get coordinates
            x = row.get(f'landmark_{lm_idx}_x', 0)
            y = row.get(f'landmark_{lm_idx}_y', 0)
            z = row.get(f'landmark_{lm_idx}_z', 0)
            vis = row.get(f'landmark_{lm_idx}_vis', 1.0)

            # Create landmark object with attributes
            class Landmark:
                def __init__(self, x, y, z, visibility):
                    self.x = x
                    self.y = y
                    self.z = z
                    self.visibility = visibility

            landmarks[lm_idx_int] = Landmark(x, y, z, vis)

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

        poses.append(pose)

    logger.info(f"Converted {len(poses)} frames to pose format")
    return poses


def calculate_angles_batch(poses: List[Dict], calculator: BiomechanicsCalculator,
                           args) -> Tuple[pd.DataFrame, Dict]:
    """
    Calculate angles in batches to manage memory.

    Args:
        poses: List of pose dictionaries
        calculator: BiomechanicsCalculator instance
        args: Command line arguments

    Returns:
        Tuple of (angles_df, movement_characteristics)
    """
    all_angles = []
    chunk_size = args.chunk_size

    for i in tqdm(range(0, len(poses), chunk_size), desc="Calculating angles"):
        chunk = poses[i:i + chunk_size]
        chunk_df = calculator.calculate_angles_from_poses(chunk)
        all_angles.append(chunk_df)

    # Combine all chunks
    if all_angles:
        angles_df = pd.concat(all_angles, ignore_index=True)
    else:
        angles_df = pd.DataFrame()

    # Calculate movement characteristics if requested
    movement_char = {}
    if args.movement_analysis and not angles_df.empty:
        movement_char = calculator.calculate_movement_characteristics(angles_df)

    # Detect static postures if requested
    if args.static_detection and not angles_df.empty:
        static_df = calculator.detect_static_postures(angles_df)
        # Add static posture info to angles_df
        if 'is_static' in static_df.columns:
            angles_df['is_static'] = static_df['is_static']

    return angles_df, movement_char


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


def generate_visualizations(angles_df: pd.DataFrame, output_path: Path, base_name: str, args):
    """
    Generate visualizations of angle data.

    Args:
        angles_df: DataFrame with angle data
        output_path: Output directory
        base_name: Base filename
        args: Command line arguments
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

        # Add threshold lines
        for thresh, color in [(20, 'green'), (30, 'yellow'), (45, 'orange'), (60, 'red')]:
            plt.axhline(y=thresh, color=color, linestyle='--', alpha=0.5, label=f'{thresh}°')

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

    logger.info(f"Visualizations saved to {plots_dir}")


def create_percentile_plot(angles_df: pd.DataFrame, plots_dir: Path, base_name: str):
    """
    Create percentile plot for all joints.

    Args:
        angles_df: DataFrame with angle data
        plots_dir: Directory to save plot
        base_name: Base filename
    """
    angle_cols = [col for col in angles_df.columns if col.endswith('_angle')]

    if not angle_cols:
        return

    # Calculate percentiles
    percentiles = [5, 25, 50, 75, 95]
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

    # Plot box plot style
    for i, (p5, p25, p50, p75, p95) in enumerate(data):
        # Draw horizontal lines for percentiles
        ax.plot([p5, p95], [i, i], color='gray', linewidth=1, alpha=0.7)
        ax.plot([p25, p75], [i, i], color='blue', linewidth=3, alpha=0.7)
        ax.plot(p50, i, 'ro', markersize=6)

        # Add percentile labels
        ax.text(p5, i - 0.2, f'{p5:.0f}', ha='right', va='top', fontsize=8)
        ax.text(p95, i - 0.2, f'{p95:.0f}', ha='left', va='top', fontsize=8)

    ax.set_xlabel('Angle (degrees)')
    ax.set_ylabel('Joint')
    ax.set_title('Angle Percentiles by Joint')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(joint_names)
    ax.grid(True, alpha=0.3, axis='x')

    # Add threshold lines
    for thresh, color in [(20, 'green'), (45, 'orange'), (60, 'red')]:
        ax.axvline(x=thresh, color=color, linestyle='--', alpha=0.5)

    plt.tight_layout()

    plot_file = plots_dir / f"{base_name}_percentiles.png"
    plt.savefig(plot_file, dpi=100, bbox_inches='tight')
    plt.close()


def save_metadata(angles_df: pd.DataFrame, movement_char: Dict,
                  output_path: Path, base_name: str, args):
    """
    Save metadata about the angle calculation.

    Args:
        angles_df: DataFrame with angle data
        movement_char: Movement characteristics dictionary
        output_path: Output directory
        base_name: Base filename
        args: Command line arguments
    """
    metadata = {
        'calculation_date': pd.Timestamp.now().isoformat(),
        'total_frames': len(angles_df),
        'joints_calculated': [col.replace('_angle', '') for col in angles_df.columns if col.endswith('_angle')],
        'has_velocities': any(col.endswith('_velocity') for col in angles_df.columns),
        'movement_analysis': bool(movement_char),
        'config': {
            'min_confidence': args.min_confidence,
            'smoothing_window': args.smoothing_window,
            'filter_type': args.filter_type,
            'calculate_velocities': args.calculate_velocities,
            'fps': args.fps
        },
        'command_line': ' '.join(sys.argv)
    }

    filepath = output_path / f"{base_name}_angle_metadata.json"
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=2)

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

    # Load pose data
    df = load_pose_data(input_file, args.min_confidence)

    if df.empty:
        logger.warning(f"No valid pose data in {input_file.name}")
        return

    # Convert to pose format
    poses = convert_dataframe_to_poses(df, args.min_confidence)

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
    angles_df, movement_char = calculate_angles_batch(poses, calculator, args)

    if angles_df.empty:
        logger.warning(f"No angles calculated from {input_file.name}")
        return

    # Save angles
    base_name = input_file.stem.replace('_poses', '')
    save_angles(angles_df, output_dir, base_name, args)

    # Save movement characteristics
    if movement_char:
        save_movement_characteristics(movement_char, output_dir, base_name)

    # Generate visualizations
    if args.visualize:
        generate_visualizations(angles_df, output_dir, base_name, args)

    # Save metadata
    if args.include_metadata:
        save_metadata(angles_df, movement_char, output_dir, base_name, args)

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
        for input_file in tqdm(input_files, desc="Processing files"):
            try:
                angles_df = process_single_file(input_file, output_dir, args)
                if angles_df is not None:
                    results.append({
                        'file': input_file.name,
                        'frames': len(angles_df)
                    })
            except Exception as e:
                logger.error(f"Failed to process {input_file.name}: {e}")

        # Save batch summary
        summary_path = output_dir / "batch_summary.json"
        with open(summary_path, 'w') as f:
            json.dump({
                'processed_files': results,
                'total_files': len(input_files),
                'successful': len(results),
                'failed': len(input_files) - len(results)
            }, f, indent=2)

        logger.info(f"Batch processing completed. Processed {len(results)}/{len(input_files)} files successfully.")

    else:
        logger.error(f"Invalid input: {input_path}. Use --batch for directory processing.")
        sys.exit(1)


if __name__ == "__main__":
    main()