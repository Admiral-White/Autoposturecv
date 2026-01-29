#!/usr/bin/env python3
"""
Pose extraction script for AutoPostureCV
"""

import argparse
import json
import pandas as pd
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pose_estimator import PoseEstimator
from src.utils import load_config, setup_logging, save_results


def extract_poses(video_path: str, config: dict) -> list:
    """Extract poses from video file"""
    estimator = PoseEstimator(config.get('pose_estimation', {}))
    poses = estimator.process_video(video_path)
    return poses


def main():
    parser = argparse.ArgumentParser(description='Extract poses from video for AutoPostureCV')
    parser.add_argument('--input', type=str, required=True,
                        help='Input video file or directory')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for pose data')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='Configuration file path')

    args = parser.parse_args()
    logger = setup_logging()
    config = load_config(args.config)

    # Ensure output directory exists
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Process video(s)
    input_path = Path(args.input)
    if input_path.is_file():
        video_files = [input_path]
    else:
        video_files = list(input_path.glob('*.mp4')) + \
                      list(input_path.glob('*.avi')) + \
                      list(input_path.glob('*.mov'))

    for video_file in video_files:
        logger.info(f"Processing {video_file.name}")

        # Extract poses
        poses = extract_poses(str(video_file), config)

        # Convert to DataFrame
        pose_data = []
        for pose in poses:
            if pose['landmarks']:
                frame_data = {
                    'frame_idx': pose['frame_idx'],
                    'timestamp': pose['timestamp'],
                    'confidence': pose['confidence']['average']
                }
                # Add landmark coordinates
                for idx, lm in pose['landmarks'].items():
                    frame_data[f'landmark_{idx}_x'] = lm['x']
                    frame_data[f'landmark_{idx}_y'] = lm['y']
                    frame_data[f'landmark_{idx}_z'] = lm['z']
                    frame_data[f'landmark_{idx}_vis'] = lm['visibility']

                pose_data.append(frame_data)

        # Save results
        output_file = output_dir / f"{video_file.stem}_poses.csv"
        df = pd.DataFrame(pose_data)
        df.to_csv(output_file, index=False)

        logger.info(f"Saved pose data to {output_file}")

    logger.info("Pose extraction completed")


if __name__ == "__main__":
    main()