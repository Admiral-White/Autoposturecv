#!/usr/bin/env python3
"""
AutoPostureCV - Posture Calibration Script for Zero-Reference Posture
Version: 1.0.0
Last Updated: 2026-03-07

This module provides zero-reference posture calibration functionality.
It is called by cli.py's 'calibrate' command and should not be run directly.

Usage (via cli.py):
    python scripts/cli.py calibrate --video calibration_video.mp4 --output calibration/
    python scripts/cli.py calibrate --webcam --subject worker_01
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import cv2
from datetime import datetime

# Add project root to path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pose_estimator import PoseEstimator
from src.biomechanics import BiomechanicsCalculator
from src.constants import JOINT_PAIRS, TWO_POINT_JOINTS, THREE_POINT_JOINTS
from src.utils import setup_logging, load_config, ensure_dir

# ======================================================================
# CONFIGURATION
# ======================================================================
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / 'config' / 'default.yaml'


# ======================================================================
# CALIBRATION CLASS
# ======================================================================

class ZeroReferenceCalibrator:
    """
    Captures and manages zero-reference calibration data.

    This class processes a video of a subject standing in a neutral reference posture
    (upright, arms relaxed at sides) and computes the average joint angles for that
    posture. These reference angles can then be subtracted from future measurements
    to obtain angles relative to the calibrated zero position.
    """

    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        """
        Initialize the calibrator.

        Args:
            config_path: Path to configuration file
        """
        self.config = load_config(config_path)
        self.logger = logging.getLogger('calibrator')

        # Initialize components
        self.pose_estimator = PoseEstimator(config_path)
        self.biomechanics = BiomechanicsCalculator(config_path)

        # Storage for calibration data
        self.reference_angles = {}
        self.calibration_frames = 0
        self.confidence_scores = []

        self.logger.info("ZeroReferenceCalibrator initialized")

    def calibrate_from_video(self, video_path: str,
                             output_dir: str = None,
                             subject_id: str = None,
                             min_frames: int = 30,
                             confidence_threshold: float = 0.7) -> Dict:
        """
        Calibrate using a video file of the subject in neutral posture.

        Args:
            video_path: Path to video file
            output_dir: Directory to save calibration data (optional)
            subject_id: Subject identifier (optional)
            min_frames: Minimum number of valid frames required
            confidence_threshold: Minimum confidence for including a frame

        Returns:
            Dictionary containing reference angles for all joints
        """
        self.logger.info(f"Starting calibration from video: {video_path}")

        if not Path(video_path).exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        # Open video
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        frame_count = 0
        all_angles = []

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Process frame
                landmarks, visibility, confidence = self.pose_estimator.process_frame(frame)

                # Skip frames with low confidence
                if confidence < confidence_threshold:
                    continue

                # Calculate angles for this frame
                angles = self.biomechanics.calculate_all_angles(landmarks, visibility)

                # Store if we have all required joints
                if angles and self._validate_angles(angles):
                    all_angles.append(angles)
                    self.confidence_scores.append(confidence)
                    frame_count += 1

                # Progress indicator
                if frame_count % 10 == 0 and frame_count > 0:
                    self.logger.debug(f"Processed {frame_count} valid frames")

        finally:
            cap.release()

        # Check if we have enough frames
        if frame_count < min_frames:
            raise ValueError(
                f"Insufficient valid frames for calibration: {frame_count}/{min_frames}. "
                f"Please ensure the subject maintains the neutral posture and is clearly visible."
            )

        # Compute average reference angles
        self.reference_angles = self._compute_average_angles(all_angles)
        self.calibration_frames = frame_count

        # Add metadata
        result = {
            'subject_id': subject_id or f"subject_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'calibration_date': datetime.now().isoformat(),
            'video_source': str(video_path),
            'frames_used': frame_count,
            'average_confidence': float(np.mean(self.confidence_scores)),
            'reference_angles': self.reference_angles,
            'joints_calibrated': list(self.reference_angles.keys())
        }

        # Save if output directory provided
        if output_dir:
            self.save_calibration(result, output_dir, subject_id)

        self.logger.info(f"Calibration complete. Used {frame_count} frames, "
                         f"avg confidence: {result['average_confidence']:.3f}")

        return result

    def calibrate_from_webcam(self, output_dir: str = None,
                              subject_id: str = None,
                              duration_seconds: int = 10,
                              show_preview: bool = True) -> Dict:
        """
        Calibrate using live webcam feed.

        Args:
            output_dir: Directory to save calibration data
            subject_id: Subject identifier
            duration_seconds: How long to capture after countdown
            show_preview: Show preview window during capture

        Returns:
            Dictionary containing reference angles
        """
        self.logger.info(f"Starting webcam calibration. Duration: {duration_seconds}s")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam")

        # Countdown phase
        if show_preview:
            self._show_countdown(cap, 3)
        else:
            self.logger.info("Get ready... 3")
            import time
            time.sleep(3)

        # Capture phase
        self.logger.info("Capturing calibration posture...")
        start_time = cv2.getTickCount() / cv2.getTickFrequency()
        all_angles = []
        frame_count = 0

        try:
            while True:
                current_time = cv2.getTickCount() / cv2.getTickFrequency()
                elapsed = current_time - start_time

                ret, frame = cap.read()
                if not ret:
                    break

                if show_preview:
                    # Add progress overlay
                    remaining = max(0, duration_seconds - elapsed)
                    cv2.putText(frame, f"Capturing: {remaining:.1f}s remaining",
                                (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    cv2.putText(frame, "Stand still in neutral posture",
                                (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

                    cv2.imshow('Calibration', frame)
                    cv2.waitKey(1)

                if elapsed >= duration_seconds:
                    break

                # Process frame
                landmarks, visibility, confidence = self.pose_estimator.process_frame(frame)

                if confidence > 0.7:
                    angles = self.biomechanics.calculate_all_angles(landmarks, visibility)
                    if angles and self._validate_angles(angles):
                        all_angles.append(angles)
                        frame_count += 1

        finally:
            cap.release()
            if show_preview:
                cv2.destroyAllWindows()

        if frame_count < 10:
            raise ValueError(f"Insufficient valid frames: {frame_count}. Please ensure good lighting and visibility.")

        # Compute averages
        self.reference_angles = self._compute_average_angles(all_angles)
        self.calibration_frames = frame_count

        result = {
            'subject_id': subject_id or f"subject_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'calibration_date': datetime.now().isoformat(),
            'source': 'webcam',
            'duration_seconds': duration_seconds,
            'frames_used': frame_count,
            'reference_angles': self.reference_angles,
            'joints_calibrated': list(self.reference_angles.keys())
        }

        if output_dir:
            self.save_calibration(result, output_dir, subject_id)

        self.logger.info(f"Webcam calibration complete. Used {frame_count} frames")

        return result

    def _validate_angles(self, angles: Dict) -> bool:
        """
        Validate that angles are within plausible ranges for neutral posture.

        Args:
            angles: Dictionary of joint angles

        Returns:
            True if angles are valid
        """
        # Define plausible ranges for neutral posture (approximate)
        plausible_ranges = {
            'neck': (-10, 20),  # Slight forward/back
            'trunk': (-10, 20),  # Upright
            'upper_arms': (-10, 30),  # Arms at sides
            'left_elbow': (0, 30),  # Nearly straight
            'right_elbow': (0, 30),
            'left_wrist': (-10, 20),  # Neutral wrist
            'right_wrist': (-10, 20),
            'left_hip': (0, 20),  # Slight flexion
            'right_hip': (0, 20),
            'left_knee': (0, 10),  # Nearly straight
            'right_knee': (0, 10),
            'left_ankle': (-10, 20),  # Neutral ankle
            'right_ankle': (-10, 20)
        }

        for joint, angle in angles.items():
            if joint in plausible_ranges:
                low, high = plausible_ranges[joint]
                if angle < low or angle > high:
                    self.logger.debug(f"Joint {joint} outside plausible range: {angle:.1f}°")
                    return False

        return True

    def _compute_average_angles(self, angles_list: List[Dict]) -> Dict:
        """
        Compute average angles across all valid frames.

        Args:
            angles_list: List of angle dictionaries from multiple frames

        Returns:
            Dictionary of average angles for each joint
        """
        if not angles_list:
            return {}

        # Collect all joint names
        all_joints = set()
        for angles in angles_list:
            all_joints.update(angles.keys())

        averages = {}
        for joint in all_joints:
            values = [a[joint] for a in angles_list if joint in a]
            if values:
                averages[joint] = float(np.mean(values))
                self.logger.debug(f"{joint}: {averages[joint]:.2f}° (from {len(values)} frames)")

        return averages

    def _show_countdown(self, cap: cv2.VideoCapture, seconds: int):
        """Show countdown on webcam feed."""
        for i in range(seconds, 0, -1):
            ret, frame = cap.read()
            if not ret:
                break

            cv2.putText(frame, f"Get ready... {i}",
                        (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
            cv2.putText(frame, "Stand in neutral posture (upright, arms relaxed)",
                        (50, 300), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            cv2.imshow('Calibration', frame)
            cv2.waitKey(1000)

    def save_calibration(self, calibration_data: Dict,
                         output_dir: str,
                         subject_id: str = None):
        """
        Save calibration data to JSON file.

        Args:
            calibration_data: Dictionary with calibration results
            output_dir: Directory to save to
            subject_id: Subject identifier (for filename)
        """
        output_path = Path(output_dir)
        ensure_dir(output_path)

        if subject_id:
            filename = output_path / f"calibration_{subject_id}.json"
        else:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = output_path / f"calibration_{timestamp}.json"

        with open(filename, 'w') as f:
            json.dump(calibration_data, f, indent=2, default=str)

        self.logger.info(f"Calibration saved to: {filename}")

    def load_calibration(self, calibration_file: str) -> Dict:
        """
        Load previously saved calibration data.

        Args:
            calibration_file: Path to calibration JSON file

        Returns:
            Calibration data dictionary
        """
        with open(calibration_file, 'r') as f:
            data = json.load(f)

        self.reference_angles = data.get('reference_angles', {})
        self.logger.info(f"Loaded calibration from: {calibration_file}")
        self.logger.info(f"  Subject: {data.get('subject_id', 'unknown')}")
        self.logger.info(f"  Date: {data.get('calibration_date', 'unknown')}")
        self.logger.info(f"  Frames used: {data.get('frames_used', 0)}")

        return data

    def get_reference_angles(self) -> Dict:
        """Get the current reference angles."""
        return self.reference_angles