#!/usr/bin/env python3
"""
Camera calibration script for AutoPostureCV
============================================

This script performs camera calibration for single or multi-camera setups.
It uses chessboard pattern detection to compute camera intrinsic and extrinsic parameters.

Features:
- Single camera calibration
- Multi-camera stereo calibration
- Support for video files or image sequences
- Automatic chessboard detection
- Save calibration parameters to JSON
- Generate calibration reports and visualizations
"""

import argparse
import sys
import os
import cv2
import numpy as np
import json
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import glob

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocessor import VideoPreprocessor
from src.utils import load_config, setup_logging
from src.visualizer import ResultVisualizer

logger = setup_logging()


class CameraCalibrator:
    """
    Camera calibration class for AutoPostureCV.

    Handles both single camera and multi-camera calibration using
    chessboard pattern detection.
    """

    def __init__(self, config: Dict):
        """
        Initialize the camera calibrator.

        Args:
            config: Configuration dictionary with calibration settings
        """
        self.config = config

        # Chessboard parameters
        self.chessboard_size = config.get('chessboard_size', (9, 6))
        self.square_size = config.get('square_size', 25)  # mm
        self.calibration_flags = config.get('calibration_flags', 0)

        # Termination criteria for corner refinement
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

        # Prepare object points (0,0,0), (1,0,0), (2,0,0) ... in world coordinates
        self.objp = np.zeros((self.chessboard_size[0] * self.chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:self.chessboard_size[0],
        0:self.chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= self.square_size

        logger.info(f"CameraCalibrator initialized with chessboard size {self.chessboard_size}")

    def calibrate_single_camera(self, image_paths: List[str]) -> Dict:
        """
        Calibrate a single camera using chessboard images.

        Args:
            image_paths: List of paths to calibration images

        Returns:
            Dictionary with camera parameters
        """
        logger.info(f"Starting single camera calibration with {len(image_paths)} images")

        # Arrays to store object points and image points
        objpoints = []  # 3D points in real world space
        imgpoints = []  # 2D points in image plane
        image_shape = None

        successful_images = 0

        for i, image_path in enumerate(image_paths):
            logger.debug(f"Processing image {i + 1}/{len(image_paths)}: {image_path}")

            # Read image
            img = cv2.imread(image_path)
            if img is None:
                logger.warning(f"Could not read image: {image_path}")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            if image_shape is None:
                image_shape = gray.shape[::-1]

            # Find chessboard corners
            ret, corners = cv2.findChessboardCorners(gray, self.chessboard_size, None)

            if ret:
                objpoints.append(self.objp)

                # Refine corner positions
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), self.criteria)
                imgpoints.append(corners2)

                # Draw and display corners
                cv2.drawChessboardCorners(img, self.chessboard_size, corners2, ret)

                # Save annotated image
                output_dir = Path(image_path).parent / "calibration_annotated"
                output_dir.mkdir(exist_ok=True)
                output_path = output_dir / f"annotated_{Path(image_path).name}"
                cv2.imwrite(str(output_path), img)

                successful_images += 1
                logger.debug(f"Chessboard detected in {image_path}")
            else:
                logger.warning(f"Chessboard not detected in {image_path}")

        if successful_images < 10:
            logger.warning(f"Only {successful_images} good images found. Need at least 10 for accurate calibration.")

        if len(objpoints) > 0:
            # Perform camera calibration
            ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
                objpoints, imgpoints, image_shape, None, None
            )

            logger.info(f"Calibration completed with RMS error: {ret:.4f}")

            # Calculate reprojection error
            mean_error = self._calculate_reprojection_error(objpoints, imgpoints, rvecs, tvecs, mtx, dist)
            logger.info(f"Mean reprojection error: {mean_error:.4f} pixels")

            return {
                'success': True,
                'camera_matrix': mtx.tolist(),
                'distortion_coefficients': dist.tolist(),
                'rms_error': float(ret),
                'reprojection_error': float(mean_error),
                'image_width': image_shape[0],
                'image_height': image_shape[1],
                'num_images_used': successful_images,
                'calibration_date': str(np.datetime64('now')),
                'chessboard_size': self.chessboard_size,
                'square_size_mm': self.square_size
            }
        else:
            logger.error("No valid calibration images found")
            return {
                'success': False,
                'error': 'No valid calibration images found'
            }

    def calibrate_stereo_cameras(self, left_image_paths: List[str],
                                 right_image_paths: List[str]) -> Dict:
        """
        Calibrate a stereo camera setup.

        Args:
            left_image_paths: List of paths to left camera images
            right_image_paths: List of paths to right camera images

        Returns:
            Dictionary with stereo calibration parameters
        """
        logger.info(f"Starting stereo calibration with {len(left_image_paths)} image pairs")

        # First calibrate individual cameras
        logger.info("Calibrating left camera...")
        left_results = self.calibrate_single_camera(left_image_paths)

        logger.info("Calibrating right camera...")
        right_results = self.calibrate_single_camera(right_image_paths)

        if not left_results.get('success') or not right_results.get('success'):
            logger.error("Individual camera calibration failed")
            return {'success': False, 'error': 'Individual calibration failed'}

        # Arrays for stereo calibration
        objpoints = []  # 3D points
        imgpoints_left = []  # 2D points in left image
        imgpoints_right = []  # 2D points in right image
        image_shape = None

        # Process image pairs
        for left_path, right_path in zip(left_image_paths, right_image_paths):
            # Read images
            left_img = cv2.imread(left_path)
            right_img = cv2.imread(right_path)

            if left_img is None or right_img is None:
                logger.warning(f"Could not read image pair: {left_path}, {right_path}")
                continue

            gray_left = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
            gray_right = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)

            if image_shape is None:
                image_shape = gray_left.shape[::-1]

            # Find chessboard corners in both images
            ret_left, corners_left = cv2.findChessboardCorners(gray_left, self.chessboard_size, None)
            ret_right, corners_right = cv2.findChessboardCorners(gray_right, self.chessboard_size, None)

            if ret_left and ret_right:
                objpoints.append(self.objp)

                corners_left = cv2.cornerSubPix(gray_left, corners_left, (11, 11), (-1, -1), self.criteria)
                corners_right = cv2.cornerSubPix(gray_right, corners_right, (11, 11), (-1, -1), self.criteria)

                imgpoints_left.append(corners_left)
                imgpoints_right.append(corners_right)

        if len(objpoints) < 10:
            logger.warning(f"Only {len(objpoints)} valid stereo pairs found. Need at least 10.")

        if len(objpoints) > 0:
            # Perform stereo calibration
            ret, mtx_left, dist_left, mtx_right, dist_right, R, T, E, F = cv2.stereoCalibrate(
                objpoints, imgpoints_left, imgpoints_right,
                np.array(left_results['camera_matrix']),
                np.array(left_results['distortion_coefficients']),
                np.array(right_results['camera_matrix']),
                np.array(right_results['distortion_coefficients']),
                image_shape,
                criteria=self.criteria,
                flags=cv2.CALIB_FIX_INTRINSIC
            )

            logger.info(f"Stereo calibration completed with RMS error: {ret:.4f}")

            return {
                'success': True,
                'left_camera': left_results,
                'right_camera': right_results,
                'rotation_matrix': R.tolist(),
                'translation_vector': T.tolist(),
                'essential_matrix': E.tolist(),
                'fundamental_matrix': F.tolist(),
                'stereo_rms_error': float(ret),
                'num_pairs_used': len(objpoints)
            }
        else:
            logger.error("No valid stereo image pairs found")
            return {'success': False, 'error': 'No valid stereo pairs found'}

    def _calculate_reprojection_error(self, objpoints, imgpoints, rvecs, tvecs, mtx, dist) -> float:
        """
        Calculate mean reprojection error.

        Returns:
            Mean reprojection error in pixels
        """
        mean_error = 0
        for i in range(len(objpoints)):
            imgpoints2, _ = cv2.projectPoints(objpoints[i], rvecs[i], tvecs[i], mtx, dist)
            error = cv2.norm(imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
            mean_error += error

        return mean_error / len(objpoints)

    def save_calibration(self, params: Dict, output_path: str):
        """
        Save calibration parameters to JSON file.

        Args:
            params: Calibration parameters dictionary
            output_path: Path to output JSON file
        """
        with open(output_path, 'w') as f:
            json.dump(params, f, indent=2)
        logger.info(f"Calibration parameters saved to {output_path}")

    def generate_calibration_report(self, params: Dict, output_dir: str,
                                    image_paths: Optional[List[str]] = None):
        """
        Generate a calibration report with visualizations.

        Args:
            params: Calibration parameters
            output_dir: Directory to save report
            image_paths: Optional list of images for visualization
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # Create text report
        report_path = output_path / "calibration_report.txt"
        with open(report_path, 'w') as f:
            f.write("=" * 60 + "\n")
            f.write("CAMERA CALIBRATION REPORT\n")
            f.write("=" * 60 + "\n\n")

            f.write(f"Calibration Date: {params.get('calibration_date', 'N/A')}\n")
            f.write(f"Chessboard Size: {params.get('chessboard_size', 'N/A')}\n")
            f.write(f"Square Size: {params.get('square_size_mm', 'N/A')} mm\n")
            f.write(f"Images Used: {params.get('num_images_used', 0)}\n")
            f.write(f"RMS Error: {params.get('rms_error', 0):.4f}\n")
            f.write(f"Reprojection Error: {params.get('reprojection_error', 0):.4f} pixels\n\n")

            f.write("Camera Matrix:\n")
            mtx = params.get('camera_matrix', [])
            for row in mtx:
                f.write(f"  {row}\n")

            f.write("\nDistortion Coefficients:\n")
            dist = params.get('distortion_coefficients', [])
            f.write(f"  {dist}\n")

        logger.info(f"Calibration report saved to {report_path}")

        # Generate visualization if images are provided
        if image_paths and len(image_paths) > 0:
            self._visualize_calibration(image_paths[0], params, output_path)

    def _visualize_calibration(self, image_path: str, params: Dict, output_dir: Path):
        """
        Visualize calibration by showing undistorted image.

        Args:
            image_path: Path to sample image
            params: Calibration parameters
            output_dir: Output directory
        """
        img = cv2.imread(image_path)
        if img is None:
            return

        h, w = img.shape[:2]
        mtx = np.array(params['camera_matrix'])
        dist = np.array(params['distortion_coefficients'])

        # Undistort image
        newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w, h), 1, (w, h))
        dst = cv2.undistort(img, mtx, dist, None, newcameramtx)

        # Crop the image
        x, y, w, h = roi
        dst = dst[y:y + h, x:x + w]

        # Save undistorted image
        output_path = output_dir / "undistorted_sample.jpg"
        cv2.imwrite(str(output_path), dst)
        logger.info(f"Undistorted sample saved to {output_path}")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Calibrate cameras for AutoPostureCV',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single camera calibration from images
  python scripts/01_calibrate_cameras.py --image_dir ./calibration_images/ --output config/camera_params.json

  # Single camera calibration from video
  python scripts/01_calibrate_cameras.py --video calibration_video.mp4 --output config/camera_params.json

  # Stereo camera calibration
  python scripts/01_calibrate_cameras.py --left_dir ./left/ --right_dir ./right/ --stereo --output config/stereo_params.json

  # Generate report only
  python scripts/01_calibrate_cameras.py --params config/camera_params.json --report-only
        """
    )

    # Input options
    parser.add_argument('--image_dir', type=str,
                        help='Directory containing calibration images')
    parser.add_argument('--video', type=str,
                        help='Video file for calibration (extracts frames)')
    parser.add_argument('--left_dir', type=str,
                        help='Directory with left camera images for stereo calibration')
    parser.add_argument('--right_dir', type=str,
                        help='Directory with right camera images for stereo calibration')

    # Output options
    parser.add_argument('--output', type=str, default='config/camera_params.json',
                        help='Output path for calibration parameters')
    parser.add_argument('--report_dir', type=str, default='./calibration_reports',
                        help='Directory for calibration reports')

    # Calibration options
    parser.add_argument('--stereo', action='store_true',
                        help='Perform stereo calibration (requires left_dir and right_dir)')
    parser.add_argument('--chessboard_size', type=str, default='9x6',
                        help='Chessboard size as WxH (e.g., 9x6)')
    parser.add_argument('--square_size', type=float, default=25.0,
                        help='Chessboard square size in mm')
    parser.add_argument('--extract_frames', type=int, default=30,
                        help='Number of frames to extract from video')

    # Other options
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='Configuration file path')
    parser.add_argument('--report-only', action='store_true',
                        help='Generate report from existing calibration file')
    parser.add_argument('--params', type=str,
                        help='Existing calibration parameters file (for report-only)')
    parser.add_argument('--visualize', action='store_true',
                        help='Show calibration visualizations')

    return parser.parse_args()


def extract_frames_from_video(video_path: str, num_frames: int, output_dir: str) -> List[str]:
    """
    Extract frames from video for calibration.

    Args:
        video_path: Path to video file
        num_frames: Number of frames to extract
        output_dir: Directory to save frames

    Returns:
        List of paths to extracted frames
    """
    output_path = Path(output_dir) / "calibration_frames"
    output_path.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Calculate frame indices to extract (evenly spaced)
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)

    frame_paths = []
    for i, frame_idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret:
            frame_path = output_path / f"frame_{i:03d}.jpg"
            cv2.imwrite(str(frame_path), frame)
            frame_paths.append(str(frame_path))
            logger.debug(f"Extracted frame {i + 1}/{num_frames}")

    cap.release()
    logger.info(f"Extracted {len(frame_paths)} frames from video")
    return frame_paths


def get_image_paths_from_dir(directory: str) -> List[str]:
    """
    Get all image paths from a directory.

    Args:
        directory: Directory path

    Returns:
        List of image paths
    """
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_paths = []

    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(directory, ext)))
        image_paths.extend(glob.glob(os.path.join(directory, ext.upper())))

    return sorted(image_paths)


def main():
    """Main execution function."""
    args = parse_arguments()

    # Load configuration
    config = load_config(args.config)

    # Parse chessboard size
    try:
        w, h = map(int, args.chessboard_size.lower().split('x'))
        config['chessboard_size'] = (w, h)
    except:
        logger.warning(f"Invalid chessboard size '{args.chessboard_size}'. Using default 9x6.")
        config['chessboard_size'] = (9, 6)

    config['square_size'] = args.square_size

    # Initialize calibrator
    calibrator = CameraCalibrator(config)

    # Handle report-only mode
    if args.report_only:
        if not args.params:
            logger.error("--params required for report-only mode")
            sys.exit(1)

        with open(args.params, 'r') as f:
            params = json.load(f)

        calibrator.generate_calibration_report(params, args.report_dir)
        logger.info(f"Report generated in {args.report_dir}")
        return

    # Stereo calibration
    if args.stereo:
        if not args.left_dir or not args.right_dir:
            logger.error("Both --left_dir and --right_dir required for stereo calibration")
            sys.exit(1)

        # Get image paths
        left_images = get_image_paths_from_dir(args.left_dir)
        right_images = get_image_paths_from_dir(args.right_dir)

        if len(left_images) == 0 or len(right_images) == 0:
            logger.error("No images found in left or right directories")
            sys.exit(1)

        # Ensure equal number of images
        min_images = min(len(left_images), len(right_images))
        left_images = left_images[:min_images]
        right_images = right_images[:min_images]

        logger.info(f"Found {min_images} image pairs for stereo calibration")

        # Perform stereo calibration
        results = calibrator.calibrate_stereo_cameras(left_images, right_images)

        if results.get('success'):
            # Save results
            calibrator.save_calibration(results, args.output)

            # Generate report
            calibrator.generate_calibration_report(
                results['left_camera'], args.report_dir,
                [left_images[0]] if left_images else None
            )

            logger.info(f"Stereo calibration completed. Results saved to {args.output}")
        else:
            logger.error(f"Stereo calibration failed: {results.get('error', 'Unknown error')}")
            sys.exit(1)

    # Single camera calibration
    else:
        # Get image paths
        image_paths = []

        if args.image_dir:
            image_paths = get_image_paths_from_dir(args.image_dir)
        elif args.video:
            # Extract frames from video
            video_name = Path(args.video).stem
            extract_dir = Path(args.video).parent / f"{video_name}_frames"
            image_paths = extract_frames_from_video(args.video, args.extract_frames, str(extract_dir))
        else:
            logger.error("Either --image_dir or --video must be provided")
            sys.exit(1)

        if len(image_paths) == 0:
            logger.error("No images found for calibration")
            sys.exit(1)

        logger.info(f"Found {len(image_paths)} images for calibration")

        # Perform calibration
        results = calibrator.calibrate_single_camera(image_paths)

        if results.get('success'):
            # Save results
            calibrator.save_calibration(results, args.output)

            # Generate report
            calibrator.generate_calibration_report(results, args.report_dir, image_paths)

            logger.info(f"Calibration completed. Results saved to {args.output}")

            # Show visualization if requested
            if args.visualize and len(image_paths) > 0:
                calibrator._visualize_calibration(
                    image_paths[0], results, Path(args.report_dir)
                )
        else:
            logger.error(f"Calibration failed: {results.get('error', 'Unknown error')}")
            sys.exit(1)


if __name__ == "__main__":
    main()