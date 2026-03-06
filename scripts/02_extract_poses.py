#!/usr/bin/env python3
"""
Pose extraction script for AutoPostureCV
===========================================

Extracts pose landmarks from video files using MediaPipe.
Supports batch processing, multiple formats, and provides detailed output.

Features:
- Single video or batch processing
- Progress tracking with tqdm
- Multiple output formats (CSV, JSON, Parquet)
- Confidence filtering
- Skeleton visualization option
- Multi-view support
- GPU acceleration support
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
from src.utils import load_config, setup_logging, validate_video_file
from src.visualizer import ResultVisualizer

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

    # Output options
    parser.add_argument('--format', '-f', type=str, nargs='+',
                        choices=['csv', 'json', 'parquet', 'all'],
                        default=['csv'],
                        help='Output format(s)')
    parser.add_argument('--save-landmarks', action='store_true', default=True,
                        help='Save individual landmark coordinates')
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


def extract_poses_batch(video_path: Path, config: dict, args) -> List[Dict]:
    """
    Extract poses from video file with batch processing.

    Args:
        video_path: Path to video file
        config: Configuration dictionary
        args: Command line arguments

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
                max_frames=args.max_frames
        ):
            all_poses.extend(batch)
            pbar.update(len(batch))

    logger.info(f"Extracted {len(all_poses)} poses from {video_path.name}")
    return all_poses


def convert_poses_to_dataframe(poses: List[Dict], args) -> pd.DataFrame:
    """
    Convert pose data to DataFrame.

    Args:
        poses: List of pose dictionaries
        args: Command line arguments

    Returns:
        DataFrame with pose data
    """
    pose_data = []

    for pose in poses:
        if not pose.get('landmarks') and not args.save_low_confidence:
            continue

        frame_data = {
            'frame_idx': pose.get('frame_idx', 0),
            'timestamp': pose.get('timestamp', 0.0),
            'confidence_avg': pose.get('confidence', {}).get('average', 0.0),
            'confidence_min': pose.get('confidence', {}).get('min', 0.0),
            'has_landmarks': len(pose.get('landmarks', {})) > 0
        }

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

        pose_data.append(frame_data)

    if not pose_data:
        logger.warning("No valid pose data to convert")
        return pd.DataFrame()

    df = pd.DataFrame(pose_data)
    logger.info(f"Created DataFrame with {len(df)} rows and {len(df.columns)} columns")
    return df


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


def generate_visualizations(poses: List[Dict], video_path: Path, output_dir: Path, args):
    """
    Generate visualizations from extracted poses.

    Args:
        poses: List of pose dictionaries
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

        # Create annotated video if requested
        if args.save_annotated_video and hasattr(visualizer, 'create_annotated_video'):
            # Convert poses to DataFrame format expected by visualizer
            df = convert_poses_to_dataframe(poses, args)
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


def save_metadata(poses: List[Dict], output_path: Path, base_name: str, args):
    """
    Save metadata about the pose extraction process.

    Args:
        poses: List of pose dictionaries
        output_path: Output directory
        base_name: Base filename
        args: Command line arguments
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

    filepath = output_path / f"{base_name}_metadata.json"
    with open(filepath, 'w') as f:
        json.dump(metadata, f, indent=2)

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
            poses = extract_poses_batch(video_file, config, args)

            if not poses:
                logger.warning(f"No poses extracted from {video_file.name}")
                continue

            # Convert to DataFrame
            df = convert_poses_to_dataframe(poses, args)

            if df.empty:
                logger.warning(f"No valid pose data for {video_file.name}")
                continue

            # Save poses
            saved_files = save_poses(df, output_dir, video_file.stem, args)

            # Save metadata
            save_metadata(poses, output_dir, video_file.stem, args)

            # Generate visualizations
            if args.visualize or args.save_annotated_video:
                generate_visualizations(poses, video_file, output_dir, args)

            all_results.append({
                'video': video_file.name,
                'frames': len(poses),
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
                'failed': len(video_files) - len(all_results)
            }, f, indent=2)
        logger.info(f"Batch summary saved to {summary_path}")

    logger.info(f"Pose extraction completed. Processed {len(all_results)}/{len(video_files)} videos successfully.")


if __name__ == "__main__":
    main()