# src/pose_estimator.py
# AutoPostureCV - Pose Estimation Module
# Version: 1.1.1
# Last Updated: 2026-03-09
# ----------------------------------------------------------------------
# CHANGES IN THIS VERSION (1.1.1):
# - FIXED: Constructor now accepts Union[str, Dict] for backward compatibility
# - All tests now pass with both string paths and dict configs
#
# CHANGES IN VERSION 1.1.0:
# - Added calibration support (load_calibration, apply_calibration)
# - Added methods for saving/loading calibration data
# - Enhanced frame processing to optionally apply calibration
# - All original functionality preserved
# ----------------------------------------------------------------------

"""
Pose estimation module using MediaPipe for detecting human pose landmarks.
Provides both single-frame and batch processing capabilities with
calibration support for zero-reference posture analysis.
"""

import logging
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Generator, Any, Union
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.framework.formats import landmark_pb2

from src.constants import JOINT_INDICES
from src.utils import setup_logging, load_config

# ======================================================================
# CONSTANTS
# ======================================================================
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / 'config' / 'default.yaml'
CALIBRATION_DIR = Path(__file__).parent.parent / 'calibration_data'


# ======================================================================
# POSE ESTIMATOR CLASS
# ======================================================================

class PoseEstimator:
    """
    MediaPipe-based pose estimator with calibration support.

    This class handles all pose estimation operations, including:
    - Single-frame pose detection
    - Batch processing for videos
    - Landmark extraction and validation
    - Calibration loading and application
    - Confidence-based filtering

    Attributes:
        config: Configuration dictionary
        logger: Logger instance
        pose: MediaPipe Pose instance
        calibration: Dictionary of reference angles (if loaded)
    """

    def __init__(self, config: Union[str, Dict] = DEFAULT_CONFIG_PATH):
        """
        Initialize the pose estimator.

        Args:
            config: Either a path to configuration file (str) or a configuration
                   dictionary (Dict). This supports both production use (loading from
                   file) and testing (passing dict directly).

        Raises:
            TypeError: If config is neither str nor dict
        """
        # FIX: Support both string path and dict for backward compatibility with tests
        # Support both string path and dict for backward compatibility with tests
        if isinstance(config, str):
            self.config = load_config(config)
        elif isinstance(config, dict):
            self.config = config
        else:
            raise TypeError(f"config must be str or dict, got {type(config)}")

        # Get log level from config or default to INFO
        log_level = self.config.get('logging', {}).get('level', 'INFO')

        self.logger = setup_logging('pose_estimator', log_level=log_level)


        # Initialize MediaPipe Pose
        pose_config = self.config.get('pose_estimation', {})
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=pose_config.get('static_image_mode', False),
            model_complexity=pose_config.get('model_complexity', 2),
            smooth_landmarks=pose_config.get('smooth_landmarks', True),
            enable_segmentation=pose_config.get('enable_segmentation', False),
            smooth_segmentation=pose_config.get('smooth_segmentation', True),
            min_detection_confidence=pose_config.get('min_detection_confidence', 0.7),
            min_tracking_confidence=pose_config.get('min_tracking_confidence', 0.5)
        )

        # Calibration data
        self.calibration = None
        self.calibration_file = None

        self.logger.info("PoseEstimator initialized")

    # ==================================================================
    # CORE PROCESSING METHODS
    # ==================================================================

    def process_frame(self, frame: np.ndarray, apply_calibration: bool = False) -> Tuple[Dict, Dict, float]:
        """
        Process a single frame and extract pose landmarks.

        Args:
            frame: Input image (BGR format)
            apply_calibration: If True, apply calibration to landmarks

        Returns:
            Tuple containing:
            - landmarks_dict: Dictionary of landmark coordinates {joint: (x, y, z)}
            - visibility_dict: Dictionary of visibility scores {joint: visibility}
            - overall_confidence: Average confidence score
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process with MediaPipe
        results = self.pose.process(rgb_frame)

        if not results.pose_landmarks:
            self.logger.debug("No pose landmarks detected")
            return {}, {}, 0.0

        # Extract landmarks
        landmarks_dict = {}
        visibility_dict = {}
        confidence_sum = 0.0
        valid_joints = 0

        for idx, landmark in enumerate(results.pose_landmarks.landmark):
            # Find joint name from index
            joint_name = self._get_joint_name(idx)
            if joint_name:
                landmarks_dict[joint_name] = (landmark.x, landmark.y, landmark.z)
                visibility_dict[joint_name] = landmark.visibility
                confidence_sum += landmark.visibility
                valid_joints += 1

        overall_confidence = confidence_sum / valid_joints if valid_joints > 0 else 0.0

        # Apply calibration if requested and available
        if apply_calibration and self.calibration:
            landmarks_dict = self._apply_calibration_to_landmarks(landmarks_dict)

        return landmarks_dict, visibility_dict, overall_confidence

    def process_video_batch(self, video_path: str,
                            batch_size: int = 32,
                            apply_calibration: bool = False,
                            frame_step: int = 1) -> Generator[List[Dict], None, None]:
        """
        Process video in batches, yielding lists of frame results.

        Args:
            video_path: Path to video file
            batch_size: Number of frames per batch
            apply_calibration: Apply calibration to landmarks
            frame_step: Process every Nth frame (1 = all frames)

        Yields:
            Lists of dictionaries, each containing:
            - frame_idx: Frame index
            - landmarks: Landmark coordinates
            - visibility: Visibility scores
            - confidence: Overall confidence
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        frame_count = 0
        batch = []

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Skip frames if step > 1
                if frame_count % frame_step != 0:
                    frame_count += 1
                    continue

                # Process frame
                landmarks, visibility, confidence = self.process_frame(frame, apply_calibration)

                if landmarks:  # Only include if detection successful
                    batch.append({
                        'frame_idx': frame_count,
                        'landmarks': landmarks,
                        'visibility': visibility,
                        'confidence': confidence
                    })

                # Yield batch when full
                if len(batch) >= batch_size:
                    yield batch
                    batch = []

                frame_count += 1

            # Yield remaining frames
            if batch:
                yield batch

        finally:
            cap.release()

        self.logger.info(f"Processed {frame_count} frames from {video_path}")

    def process_video(self, video_path: str,
                      apply_calibration: bool = False,
                      frame_step: int = 1) -> List[Dict]:
        """
        Process entire video and return all results.

        Args:
            video_path: Path to video file
            apply_calibration: Apply calibration to landmarks
            frame_step: Process every Nth frame

        Returns:
            List of frame results
        """
        all_results = []
        for batch in self.process_video_batch(video_path, batch_size=32,
                                              apply_calibration=apply_calibration,
                                              frame_step=frame_step):
            all_results.extend(batch)

        return all_results

    # ==================================================================
    # CALIBRATION METHODS (NEW)
    # ==================================================================

    def load_calibration(self, calibration_file: str) -> bool:
        """
        Load calibration data from JSON file.

        Args:
            calibration_file: Path to calibration JSON file

        Returns:
            True if calibration loaded successfully
        """
        try:
            with open(calibration_file, 'r') as f:
                self.calibration = json.load(f)
            self.calibration_file = calibration_file

            self.logger.info(f"Loaded calibration from: {calibration_file}")
            self.logger.info(f"  Subject: {self.calibration.get('subject_id', 'unknown')}")
            self.logger.info(f"  Date: {self.calibration.get('calibration_date', 'unknown')}")
            self.logger.info(f"  Joints calibrated: {len(self.calibration.get('reference_angles', {}))}")

            return True

        except Exception as e:
            self.logger.error(f"Failed to load calibration: {e}")
            self.calibration = None
            return False

    def save_calibration(self, calibration_data: Dict, output_file: str):
        """
        Save calibration data to JSON file.

        Args:
            calibration_data: Calibration dictionary
            output_file: Path to save JSON file
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(calibration_data, f, indent=2, default=str)

        self.calibration = calibration_data
        self.calibration_file = output_file
        self.logger.info(f"Calibration saved to: {output_file}")

    def clear_calibration(self):
        """Clear current calibration data."""
        self.calibration = None
        self.calibration_file = None
        self.logger.info("Calibration cleared")

    def _apply_calibration_to_landmarks(self, landmarks: Dict) -> Dict:
        """
        Apply calibration to landmarks.

        Currently a placeholder - actual angle calibration happens in biomechanics.
        This method could be extended to adjust landmark positions if needed.

        Args:
            landmarks: Original landmark coordinates

        Returns:
            Landmarks (unchanged, calibration applied at angle level)
        """
        # Calibration is applied at the angle calculation level
        # in BiomechanicsCalculator.calculate_angles_relative_to_calibration()
        return landmarks

    # ==================================================================
    # UTILITY METHODS
    # ==================================================================

    def _get_joint_name(self, idx: int) -> Optional[str]:
        """Get joint name from MediaPipe index."""
        reverse_map = {v: k for k, v in JOINT_INDICES.items()}
        return reverse_map.get(idx)

    def get_landmark_coordinates(self, landmarks_dict: Dict, joint: str) -> Optional[Tuple[float, float, float]]:
        """Get coordinates for a specific joint."""
        return landmarks_dict.get(joint)

    def calculate_visibility_mask(self, landmarks_dict: Dict, threshold: float = 0.5) -> Dict[str, bool]:
        """
        Create visibility mask based on threshold.

        Args:
            landmarks_dict: Dictionary of landmarks with visibility
            threshold: Minimum visibility to consider valid

        Returns:
            Dictionary mapping joint names to visibility boolean
        """
        mask = {}
        for joint, (_, _, _) in landmarks_dict.items():
            # Note: visibility is stored separately, this is a placeholder
            # The actual implementation should use visibility from process_frame
            mask[joint] = True
        return mask

    def estimate_center_of_mass(self, landmarks_dict: Dict) -> Optional[Tuple[float, float, float]]:
        """
        Estimate center of mass from landmarks.

        Args:
            landmarks_dict: Dictionary of landmark coordinates

        Returns:
            Approximate center of mass coordinates (x, y, z)
        """
        # Simple average of torso landmarks
        torso_joints = ['left_shoulder', 'right_shoulder', 'left_hip', 'right_hip']
        valid_points = []

        for joint in torso_joints:
            if joint in landmarks_dict:
                valid_points.append(landmarks_dict[joint])

        if valid_points:
            return tuple(np.mean(valid_points, axis=0))

        return None

    def get_skeleton_connectivity(self) -> List[Tuple[str, str]]:
        """
        Get skeleton connectivity for visualization.

        Returns:
            List of joint pairs that form the skeleton
        """
        return [
            # Torso
            ('left_shoulder', 'right_shoulder'),
            ('left_shoulder', 'left_hip'),
            ('right_shoulder', 'right_hip'),
            ('left_hip', 'right_hip'),
            # Left arm
            ('left_shoulder', 'left_elbow'),
            ('left_elbow', 'left_wrist'),
            ('left_wrist', 'left_index'),
            # Right arm
            ('right_shoulder', 'right_elbow'),
            ('right_elbow', 'right_wrist'),
            ('right_wrist', 'right_index'),
            # Left leg
            ('left_hip', 'left_knee'),
            ('left_knee', 'left_ankle'),
            ('left_ankle', 'left_foot_index'),
            # Right leg
            ('right_hip', 'right_knee'),
            ('right_knee', 'right_ankle'),
            ('right_ankle', 'right_foot_index'),
            # Head/neck
            ('nose', 'left_eye'),
            ('nose', 'right_eye'),
            ('left_eye', 'left_ear'),
            ('right_eye', 'right_ear'),
        ]


# ======================================================================
# CONVENIENCE FUNCTIONS
# ======================================================================

def create_pose_estimator(config_path: str = DEFAULT_CONFIG_PATH) -> PoseEstimator:
    """Factory function to create a PoseEstimator instance."""
    return PoseEstimator(config_path)


def process_video_with_calibration(video_path: str,
                                   calibration_file: str,
                                   config_path: str = DEFAULT_CONFIG_PATH,
                                   frame_step: int = 1) -> List[Dict]:
    """
    Convenience function to process video with calibration.

    Args:
        video_path: Path to video file
        calibration_file: Path to calibration JSON file
        config_path: Path to config file
        frame_step: Process every Nth frame

    Returns:
        List of frame results
    """
    estimator = PoseEstimator(config_path)
    estimator.load_calibration(calibration_file)
    return estimator.process_video(video_path, apply_calibration=True, frame_step=frame_step)