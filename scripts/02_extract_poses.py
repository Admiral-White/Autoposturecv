#!/usr/bin/env python3
"""
Pose extraction script for AutoPostureCV
===========================================

Extracts pose landmarks from video files using MediaPipe.
Supports batch processing, multiple formats, and provides detailed output.

Version: 1.1.0
Last Updated: 2026-03-07

CHANGES IN THIS VERSION:
- Added calibration support (--calibration-file, --apply-calibration)
- Added zero-reference posture subtraction
- Added research-aligned output formats
- Added action level flagging in metadata
- Enhanced visualization with calibrated angles
- All original functionality preserved unchanged

Features:
- Single video or batch processing
- Progress tracking with tqdm
- Multiple output formats (CSV, JSON, Parquet)
- Confidence filtering
- Skeleton visualization option
- Multi-view support
- GPU acceleration support
- Calibration-based zero-reference posture analysis
"""

import argparse
import json
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os
from typing import List, Dict, Optional
from tqdm import tqdm
import cv2

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pose_estimator import PoseEstimator, MultiViewPoseEstimator
from src.biomechanics import BiomechanicsCalculator
from src.utils import load_config, setup_logging, validate_video_file, load_calibration
from src.visualizer import ResultVisualizer

# ======================================================================
# NEW: Import research constants
# ======================================================================
try:
    from src.constants import (
        ARM_ELEVATION_THRESHOLDS,
        TRUNK_FLEXION_THRESHOLDS,
        ACTION_LEVELS
    )
    RESEARCH_AVAILABLE = True
except ImportError:
    RESEARCH_AVAILABLE = False
    ARM_ELEVATION_THRESHOLDS = [30, 60, 90]
    TRUNK_FLEXION_THRESHOLDS = [30, 45, 60, 90]
    ACTION_LEVELS = {
        'arm_30_exceed': 50.0,
        'arm_60_exceed': 10.0,
        'arm_median_velocity_exceed': 30.0,
        'trunk_45_exceed': 12.5
    }

logger = setup_logging()


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Extract poses from video for AutoPostureCV',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single video processing
  python scripts/02_extract_poses.py --input video.mp4 --output poses/

  # Batch processing
  python scripts/02_extract_poses.py --input videos/ --output poses/

  # Multi-view processing (3 cameras)
  python scripts/02_extract_poses.py --input cam1.mp4 cam2.mp4 cam3.mp4 --output poses/ --multi-view

  # With confidence filtering and visualization
  python scripts/02_extract_poses.py --input video.mp4 --output poses/ --min-confidence 0.7 --visualize

  # NEW: With zero-reference calibration
  python scripts/02_extract_poses.py --input video.mp4 --output poses/ --calibration-file calibration.json --apply-calibration

  # NEW: With research-aligned output
  python scripts/02_extract_poses.py --input video.mp4 --output poses/ --research-metrics

  # Save in multiple formats
  python scripts/02_extract_poses.py --input video.mp4 --output poses/ --format csv json parquet
        """
    )

    parser.add_argument('--input', '-i', type=str, nargs='+', required=True,
                        help='Input video file(s) or directory')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Output directory for pose data')
    parser.add_argument('--config', '-c', type=str, default='config/default.yaml',
                        help='Configuration file path')

    # Processing options
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for processing (default: 32)')
    parser.add_argument('--max-frames', type=int, default=None,
                        help='Maximum number of frames to process')
    parser.add_argument('--fps', type=float, default=None,
                        help='Override video FPS')
    parser.add_argument('--multi-view', action='store_true',
                        help='Process as multi-view input (requires 3+ video files)')

    # Filtering options
    parser.add_argument('--min-confidence', type=float, default=0.5,
                        help='Minimum confidence threshold (0-1)')
    parser.add_argument('--save-low-confidence', action='store_true',
                        help='Save low confidence poses (marked as invalid)')

    # ======================================================================
    # NEW: Calibration options
    # ======================================================================
    parser.add_argument('--calibration-file', type=str,
                        help='Path to calibration file for zero-reference posture')
    parser.add_argument('--apply-calibration', action='store_true',
                        help='Apply calibration to subtract reference angles')
    parser.add_argument('--save-calibrated-angles', action='store_true',
                        help='Save calibrated angles alongside raw landmarks')

    # ======================================================================
    # NEW: Research metrics options
    # ======================================================================
    parser.add_argument('--research-metrics', action='store_true',
                        help='Calculate and save research-aligned exposure metrics')
    parser.add_argument('--check-action-levels', action='store_true',
                        help='Check and flag action level exceedances')

    # Output options
    parser.add_argument('--format', '-f', type=str, nargs='+',
                        choices=['csv', 'json', 'parquet', 'all'],
                        default=['csv'],
                        help='Output format(s)')
    parser.add_argument('--save-landmarks', action='store_true', default=True,
                        help='Save individual landmark coordinates')
    parser.add_argument('--save-angles', action='store_true',
                        help='Calculate and save joint angles')
    parser.add_argument('--save-skeleton', action='store_true',
                        help='Save skeleton connectivity data')
    parser.add_argument('--compress', action='store_true',
                        help='Compress output files')

    # Visualization options
    parser.add_argument('--visualize', '-v', action='store_true',
                        help='Generate visualization of extracted poses')
    parser.add_argument('--save-annotated-video', action='store_true',
                        help='Save video with pose overlay')
    parser.add_argument('--sample-rate', type=int, default=10,
                        help='Sample rate for visualization (1 = every frame)')

    # Performance options
    parser.add_argument('--use-gpu', action='store_true',
                        help='Use GPU acceleration if available')
    parser.add_argument('--num-threads', type=int, default=4,
                        help='Number of processing threads')
    parser.add_argument('--verbose', action='store_true',
                        help='Enable verbose logging')

    return parser.parse_args()


def get_video_files(input_paths: List[str]) -> List[Path]:
    """
    Get list of video files from input paths.

    Args:
        input_paths: List of file paths or directories

    Returns:
        List of video file paths
    """
    video_files = []
    video_extensions = ['.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm']

    for path_str in input_paths:
        path = Path(path_str)

        if path.is_file():
            # Single file
            if path.suffix.lower() in video_extensions:
                video_files.append(path)
            else:
                logger.warning(f"Skipping non-video file: {path}")

        elif path.is_dir():
            # Directory - find all video files
            for ext in video_extensions:
                video_files.extend(path.glob(f'*{ext}'))
                video_files.extend(path.glob(f'*{ext.upper()}'))

        else:
            logger.warning(f"Path not found: {path}")

    # Remove duplicates while preserving order
    seen = set()
    unique_files = []
    for f in video_files:
        if f not in seen:
            seen.add(f)
            unique_files.append(f)

    return sorted(unique_files)


def extract_poses_batch(video_path: Path, config: dict, args, calibration_data: Dict = None) -> List[Dict]:
    """
    Extract poses from video file with batch processing.

    Args:
        video_path: Path to video file
        config: Configuration dictionary
        args: Command line arguments
        calibration_data: Optional calibration reference angles

    Returns:
        List of pose dictionaries
    """
    logger.info(f"Processing {video_path.name}")

    # Validate video file
    try:
        validate_video_file(str(video_path))
    except Exception as e:
        logger.error(f"Video validation failed for {video_path.name}: {e}")
        return []

    # Initialize pose estimator
    if args.multi_view:
        # Multi-view processing
        estimator = MultiViewPoseEstimator(config.get('pose_estimation', {}))
        logger.info("Using multi-view pose estimator")
    else:
        # Single view processing
        estimator = PoseEstimator(config.get('pose_estimation', {}))

    # Load calibration if provided
    if calibration_data:
        estimator.calibration = calibration_data
        logger.info(f"Loaded calibration with {len(calibration_data)} reference angles")
        if args.apply_calibration:
            logger.info("Calibration will be applied to poses")

    # Override config with command line arguments
    if args.min_confidence:
        estimator.min_detection_confidence = args.min_confidence
        estimator.min_tracking_confidence = args.min_confidence

    # Process video with progress bar
    all_poses = []

    # Get total frames for progress bar
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if args.max_frames:
        total_frames = min(total_frames, args.max_frames)

    # Use tqdm for progress bar
    with tqdm(total=total_frames, desc=f"Extracting poses", unit="frames") as pbar:
        for batch in estimator.process_video_batch(
                str(video_path),
                batch_size=args.batch_size,
                max_frames=args.max_frames,
                apply_calibration=args.apply_calibration  # Pass calibration flag
        ):
            all_poses.extend(batch)
            pbar.update(len(batch))

    logger.info(f"Extracted {len(all_poses)} poses from {video_path.name}")
    return all_poses


# ======================================================================
# NEW: Calculate angles from poses
# ======================================================================

def calculate_angles_from_poses(poses: List[Dict], config: dict, calibration_data: Dict = None) -> pd.DataFrame:
    """
    Calculate joint angles from extracted poses.

    Args:
        poses: List of pose dictionaries
        config: Configuration dictionary
        calibration_data: Optional calibration reference angles

    Returns:
        DataFrame with angle data
    """
    from src.biomechanics import BiomechanicsCalculator

    biomechanics = BiomechanicsCalculator(config)

    if calibration_data:
        biomechanics.set_calibration(calibration_data)
        logger.info("Applied calibration to angle calculations")

    angle_data = []

    for pose in poses:
        if not pose.get('landmarks'):
            continue

        frame_data = {
            'frame_idx': pose.get('frame_idx', 0),
            'timestamp': pose.get('timestamp', 0.0)
        }

        # Calculate angles
        if calibration_data and hasattr(biomechanics, 'calculate_angles_relative_to_calibration'):
            angles = biomechanics.calculate_angles_relative_to_calibration(
                pose['landmarks'],
                pose.get('visibility', {})
            )
        else:
            angles = biomechanics.calculate_all_angles(
                pose['landmarks'],
                pose.get('visibility', {})
            )

        # Add angles to frame data
        for joint, angle in angles.items():
            frame_data[f'{joint}_angle'] = angle

        angle_data.append(frame_data)

    if not angle_data:
        return pd.DataFrame()

    return pd.DataFrame(angle_data)


def convert_poses_to_dataframe(poses: List[Dict], args, angles_df: pd.DataFrame = None) -> pd.DataFrame:
    """
    Convert pose data to DataFrame.

    Args:
        poses: List of pose dictionaries
        args: Command line arguments
        angles_df: Optional DataFrame with pre-calculated angles

    Returns:
        DataFrame with pose data
    """
    pose_data = []

    for i, pose in enumerate(poses):
        if not pose.get('landmarks') and not args.save_low_confidence:
            continue

        frame_data = {
            'frame_idx': pose.get('frame_idx', 0),
            'timestamp': pose.get('timestamp', 0.0),
            'confidence_avg': pose.get('confidence', {}).get('average', 0.0),
            'confidence_min': pose.get('confidence', {}).get('min', 0.0),
            'has_landmarks': len(pose.get('landmarks', {})) > 0
        }

        # Add calibration status
        if hasattr(pose, 'calibration_applied'):
            frame_data['calibration_applied'] = pose.calibration_applied

        # Add pose world landmarks if available
        if 'pose_world_landmarks' in pose:
            frame_data['has_world_landmarks'] = True

        # Add landmark coordinates
        if args.save_landmarks and pose.get('landmarks'):
            for idx, lm in pose['landmarks'].items():
                frame_data[f'landmark_{idx}_x'] = lm.get('x', 0)
                frame_data[f'landmark_{idx}_y'] = lm.get('y', 0)
                frame_data[f'landmark_{idx}_z'] = lm.get('z', 0)
                frame_data[f'landmark_{idx}_vis'] = lm.get('visibility', 0)

        # Add angle data if available
        if angles_df is not None and i < len(angles_df):
            for col in angles_df.columns:
                if col not in ['frame_idx', 'timestamp']:
                    frame_data[col] = angles_df.iloc[i].get(col, np.nan)

        pose_data.append(frame_data)

    if not pose_data:
        logger.warning("No valid pose data to convert")
        return pd.DataFrame()

    df = pd.DataFrame(pose_data)
    logger.info(f"Created DataFrame with {len(df)} rows and {len(df.columns)} columns")
    return df


# ======================================================================
# NEW: Calculate research metrics
# ======================================================================

def calculate_research_metrics(angles_df: pd.DataFrame, fps: float) -> Dict:
    """
    Calculate research-aligned exposure metrics.

    Args:
        angles_df: DataFrame with angle data
        fps: Frames per second

    Returns:
        Dictionary with research metrics
    """
    from src.ergonomics import ResearchExposureAnalyzer

    # Create minimal config
    config = {'system': {'fps': fps}}

    analyzer = ResearchExposureAnalyzer(config)
    return analyzer.analyze_joint_exposure(angles_df)


def save_poses(df: pd.DataFrame, output_path: Path, base_name: str, args):
    """
    Save pose data in specified formats.

    Args:
        df: DataFrame with pose data
        output_path: Output directory
        base_name: Base filename
        args: Command line arguments
    """
    formats = args.format
    if 'all' in formats:
        formats = ['csv', 'json', 'parquet']

    saved_files = []

    for fmt in formats:
        try:
            if fmt == 'csv':
                filepath = output_path / f"{base_name}_poses.csv"
                df.to_csv(filepath, index=False)
                saved_files.append(filepath)

                # Compress if requested
                if args.compress:
                    import gzip
                    with open(filepath, 'rb') as f_in:
                        with gzip.open(f"{filepath}.gz", 'wb') as f_out:
                            f_out.writelines(f_in)
                    os.remove(filepath)
                    saved_files.append(Path(f"{filepath}.gz"))

            elif fmt == 'json':
                filepath = output_path / f"{base_name}_poses.json"
                df.to_json(filepath, orient='records', indent=2)
                saved_files.append(filepath)

            elif fmt == 'parquet':
                filepath = output_path / f"{base_name}_poses.parquet"
                df.to_parquet(filepath, index=False, compression='snappy' if args.compress else None)
                saved_files.append(filepath)

            logger.info(f"Saved poses to {filepath}")

        except Exception as e:
            logger.error(f"Failed to save {fmt} format: {e}")

    return saved_files


def generate_visualizations(poses: List[Dict], angles_df: pd.DataFrame, video_path: Path, output_dir: Path, args):
    """
    Generate visualizations from extracted poses.

    Args:
        poses: List of pose dictionaries
        angles_df: DataFrame with angle data
        video_path: Path to original video
        output_dir: Output directory
        args: Command line arguments
    """
    try:
        # Create visualizer
        config = load_config(args.config)
        visualizer = ResultVisualizer(config)

        # Create plots directory
        plots_dir = output_dir / "visualizations"
        plots_dir.mkdir(exist_ok=True)

        # Extract confidence scores
        confidences = [p.get('confidence', {}).get('average', 0) for p in poses]

        if confidences:
            # Plot confidence over time
            import matplotlib.pyplot as plt

            plt.figure(figsize=(12, 6))
            plt.plot(confidences, linewidth=1)
            plt.axhline(y=args.min_confidence, color='r', linestyle='--',
                        label=f'Min Confidence ({args.min_confidence})')
            plt.xlabel('Frame')
            plt.ylabel('Confidence')
            plt.title(f'Pose Detection Confidence - {video_path.stem}')
            plt.legend()
            plt.grid(True, alpha=0.3)

            confidence_plot = plots_dir / f"{video_path.stem}_confidence.png"
            plt.savefig(confidence_plot, dpi=100, bbox_inches='tight')
            plt.close()
            logger.info(f"Confidence plot saved to {confidence_plot}")

        # Create angle plots if available
        if not angles_df.empty:
            # Plot key angles
            key_angles = ['neck_angle', 'trunk_angle', 'left_elbow_angle', 'right_elbow_angle']
            available_angles = [a for a in key_angles if a in angles_df.columns]

            if available_angles:
                plt.figure(figsize=(12, 6))
                for angle in available_angles:
                    plt.plot(angles_df['timestamp'] if 'timestamp' in angles_df.columns
                            else range(len(angles_df)), angles_df[angle].values,
                            label=angle.replace('_angle', '').replace('_', ' ').title(),
                            linewidth=1)

                plt.xlabel('Time (s)' if 'timestamp' in angles_df.columns else 'Frame')
                plt.ylabel('Angle (degrees)')
                plt.title(f'Joint Angles - {video_path.stem}')
                plt.legend()
                plt.grid(True, alpha=0.3)

                # Add threshold lines
                plt.axhline(y=45, color='orange', linestyle='--', alpha=0.5, label='High Risk (45°)')
                plt.axhline(y=60, color='red', linestyle='--', alpha=0.5, label='Very High Risk (60°)')

                angle_plot = plots_dir / f"{video_path.stem}_angles.png"
                plt.savefig(angle_plot, dpi=100, bbox_inches='tight')
                plt.close()
                logger.info(f"Angle plot saved to {angle_plot}")

        # Create annotated video if requested
        if args.save_annotated_video and hasattr(visualizer, 'create_annotated_video'):
            df = convert_poses_to_dataframe(poses, args, angles_df)
            if not df.empty:
                annotated_video = output_dir / f"{video_path.stem}_annotated.mp4"
                visualizer.create_annotated_video(
                    str(video_path),
                    df,
                    str(annotated_video)
                )
                logger.info(f"Annotated video saved to {annotated_video}")

    except Exception as e:
        logger.error(f"Visualization failed: {e}")


def save_metadata(poses: List[Dict], angles_df: pd.DataFrame, output_path: Path, base_name: str, args, research_metrics: Dict = None):
    """
    Save metadata about the pose extraction process.

    Args:
        poses: List of pose dictionaries
        angles_df: DataFrame with angle data
        output_path: Output directory
        base_name: Base filename
        args: Command line arguments
        research_metrics: Optional research metrics dictionary
    """
    metadata = {
        'extraction_date': pd.Timestamp.now().isoformat(),
        'total_frames': len(poses),
        'frames_with_landmarks': sum(1 for p in poses if p.get('landmarks')),
        'average_confidence': float(np.mean([p.get('confidence', {}).get('average', 0) for p in poses])),
        'min_confidence_threshold': args.min_confidence,
        'batch_size': args.batch_size,
        'multi_view': args.multi_view,
        'output_formats': args.format,
        'command_line': ' '.join(sys.argv)
    }

    # Add calibration info
    if args.calibration_file:
        metadata['calibration_file'] = args.calibration_file
        metadata['calibration_applied'] = args.apply_calibration

    # Add angle statistics if available
    if not angles_df.empty:
        angle_cols = [c for c in angles_df.columns if c.endswith('_angle')]
        if angle_cols:
            metadata['angle_statistics'] = {}
            for col in angle_cols[:10]:  # Limit to first 10 to keep metadata size manageable
                joint = col.replace('_angle', '')
                metadata['angle_statistics'][joint] = {
                    'mean': float(angles_df[col].mean()),
                    'std': float(angles_df[col].std()),
                    'min': float(angles_df[col].min()),
                    'max': float(angles_df[col].max()),
                    'p95': float(angles_df[col].quantile(0.95))
                }

    # Add research metrics
    if research_metrics:
        metadata['research_metrics'] = research_metrics

        # Add action level flags to top level for quick access
        if 'action_level_flags' in research_metrics:
            metadata['action_levels_exceeded'] = research_metrics['action_level_flags']

    filepath = output_path / f"{base_name}_metadata.json"
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)

    logger.info(f"Metadata saved to {filepath}")


def main():
    """Main execution function."""
    args = parse_arguments()

    # Setup logging
    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)

    # Load configuration
    config = load_config(args.config)

    # Override config with command line arguments
    if args.use_gpu:
        if 'pose_estimation' not in config:
            config['pose_estimation'] = {}
        config['pose_estimation']['use_gpu'] = True

    if args.num_threads:
        if 'pose_estimation' not in config:
            config['pose_estimation'] = {}
        config['pose_estimation']['num_threads'] = args.num_threads

    # Set FPS in config if provided
    if args.fps:
        if 'system' not in config:
            config['system'] = {}
        config['system']['fps'] = args.fps

    # Load calibration data if provided
    calibration_data = None
    if args.calibration_file:
        try:
            calibration_data = load_calibration(args.calibration_file)
            logger.info(f"Loaded calibration from {args.calibration_file}")
        except Exception as e:
            logger.error(f"Failed to load calibration file: {e}")
            sys.exit(1)

    # Get video files
    video_files = get_video_files(args.input)

    if not video_files:
        logger.error("No video files found")
        sys.exit(1)

    logger.info(f"Found {len(video_files)} video files to process")

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process each video
    all_results = []

    for video_file in video_files:
        try:
            # Extract poses
            poses = extract_poses_batch(video_file, config, args, calibration_data)

            if not poses:
                logger.warning(f"No poses extracted from {video_file.name}")
                continue

            # Calculate angles if requested
            angles_df = pd.DataFrame()
            if args.save_angles or args.research_metrics:
                angles_df = calculate_angles_from_poses(poses, config, calibration_data)
                if not angles_df.empty:
                    logger.info(f"Calculated angles for {len(angles_df)} frames")

            # Calculate research metrics if requested
            research_metrics = None
            if args.research_metrics and not angles_df.empty:
                fps = args.fps or config.get('system', {}).get('fps', 30)
                research_metrics = calculate_research_metrics(angles_df, fps)
                logger.info("Calculated research-aligned exposure metrics")

                if args.check_action_levels and 'action_level_flags' in research_metrics:
                    flags = research_metrics['action_level_flags']
                    exceeded = [k for k, v in flags.items() if v]
                    if exceeded:
                        logger.warning(f"Action levels exceeded: {', '.join(exceeded)}")
                    else:
                        logger.info("All action levels within limits")

            # Convert to DataFrame
            df = convert_poses_to_dataframe(poses, args, angles_df)

            if df.empty:
                logger.warning(f"No valid pose data for {video_file.name}")
                continue

            # Save poses
            saved_files = save_poses(df, output_dir, video_file.stem, args)

            # Save metadata
            save_metadata(poses, angles_df, output_dir, video_file.stem, args, research_metrics)

            # Generate visualizations
            if args.visualize or args.save_annotated_video:
                generate_visualizations(poses, angles_df, video_file, output_dir, args)

            all_results.append({
                'video': video_file.name,
                'frames': len(poses),
                'angles_calculated': not angles_df.empty,
                'research_metrics': research_metrics is not None,
                'action_levels_exceeded': research_metrics.get('action_level_flags', {}) if research_metrics else {},
                'outputs': [str(f) for f in saved_files]
            })

        except Exception as e:
            logger.error(f"Failed to process {video_file.name}: {e}", exc_info=args.verbose)

    # Save batch summary
    if len(video_files) > 1:
        summary_path = output_dir / "batch_summary.json"
        with open(summary_path, 'w') as f:
            json.dump({
                'processed_videos': all_results,
                'total_videos': len(video_files),
                'successful': len(all_results),
                'failed': len(video_files) - len(all_results),
                'research_metrics_enabled': args.research_metrics,
                'calibration_used': args.calibration_file is not None
            }, f, indent=2, default=str)
        logger.info(f"Batch summary saved to {summary_path}")

    logger.info(f"Pose extraction completed. Processed {len(all_results)}/{len(video_files)} videos successfully.")


if __name__ == "__main__":
    main()