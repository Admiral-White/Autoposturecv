# src/biomechanics.py
# AutoPostureCV - Biomechanical Analysis Module
# Version: 1.2.0
# Last Updated: 2026-03-19
# ----------------------------------------------------------------------
# CHANGES IN THIS VERSION (1.2.0):
# - FIXED: Velocity columns now properly named with '_velocity' suffix
# - FIXED: Center points (hip_center, shoulder_center) created for trunk angle
# - FIXED: Improved angle calculation pipeline with better error handling
# - ADDED: Comprehensive debug logging for angle and velocity calculations
# - ADDED: Velocity column verification to ensure proper naming
# - All test compatibility aliases preserved
# ----------------------------------------------------------------------

"""
Biomechanical analysis module for calculating joint angles, velocities,
and exposure metrics from pose landmarks. Supports calibration-based
zero-reference measurements for research compliance.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union, Any
import numpy as np
import pandas as pd
from scipy import signal
from scipy.spatial.transform import Rotation

from src.constants import (
    JOINT_PAIRS, TWO_POINT_JOINTS, THREE_POINT_JOINTS,
    JOINT_ANGLES, SEGMENT_ANGLES, SEGMENT_ANGLE_JOINTS,
    REFERENCE_VECTORS, ANGLE_THRESHOLDS, VELOCITY_THRESHOLDS,
    ARM_ELEVATION_THRESHOLDS, TRUNK_FLEXION_THRESHOLDS,
    ARM_NEUTRAL_MAX, TRUNK_NEUTRAL_MAX,
    VELOCITY_LOW_MAX, VELOCITY_HIGH_MIN, VELOCITY_ACTION_MEDIAN,
    ACTION_LEVELS, VALIDATION_THRESHOLDS
)
from src.utils import setup_logging, load_config

# ======================================================================
# CONSTANTS
# ======================================================================
DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / 'config' / 'default.yaml'


# ======================================================================
# BIOMECHANICS CALCULATOR CLASS
# ======================================================================

class BiomechanicsCalculator:
    """
    Calculates biomechanical metrics from pose landmarks.

    This class handles all angle and velocity calculations, including:
    - Joint angle computation (2-point and 3-point angles)
    - Angular velocity calculation with proper column naming
    - Percentile analysis
    - Time-above-threshold analysis
    - Calibration-based reference subtraction
    - Research-aligned metrics for HIPE study

    Attributes:
        config: Configuration dictionary
        logger: Logger instance
        calibration: Dictionary of reference angles (if loaded)
    """

    def __init__(self, config: Union[str, Dict] = DEFAULT_CONFIG_PATH):
        """
        Initialize the biomechanics calculator.

        Args:
            config: Either a path to configuration file (str) or a configuration
                   dictionary (Dict). This supports both production use (loading from
                   file) and testing (passing dict directly).

        Raises:
            TypeError: If config is neither str nor dict
        """
        # Support both string path and dict for backward compatibility with tests
        if isinstance(config, str):
            self.config = load_config(config)
        elif isinstance(config, dict):
            self.config = config
        else:
            raise TypeError(f"config must be str or dict, got {type(config)}")

        # Get log level from config or default to INFO
        log_level = self.config.get('logging', {}).get('level', 'INFO')

        self.logger = setup_logging('biomechanics', log_level=log_level)

        # Analysis settings
        analysis_config = self.config.get('analysis', {})
        self.percentile_levels = analysis_config.get('percentile_levels', [10, 50, 75, 90, 95])
        self.angle_thresholds = analysis_config.get('angle_thresholds', [20, 30, 45, 60])
        self.velocity_thresholds = analysis_config.get('velocity_thresholds', [10, 20, 30, 45])

        # Smoothing settings
        bio_config = self.config.get('biomechanics', {})
        self.smoothing_window = bio_config.get('smoothing_window', 5)
        self.filter_type = bio_config.get('filter_type', 'savgol')
        self.min_visibility = bio_config.get('min_visibility', 0.5)

        # Add missing attributes that tests expect
        self.calculate_velocity = bio_config.get('calculate_velocity', True)

        # System settings - extract fps from system config
        system_config = self.config.get('system', {})
        self.fps = system_config.get('fps', 30)

        # Calibration data
        self.calibration = None
        self.calibration_file = None

        self.logger.info("BiomechanicsCalculator initialized")

    # ==================================================================
    # CORE ANGLE CALCULATION METHODS
    # ==================================================================

    def calculate_angle_3point(self, p1: Tuple[float, float, float],
                               p2: Tuple[float, float, float],
                               p3: Tuple[float, float, float]) -> float:
        """
        Calculate angle at p2 formed by vectors p1-p2 and p3-p2.

        Args:
            p1, p2, p3: 3D coordinates of three points

        Returns:
            Angle in degrees (0-180), or NaN if zero vectors
        """
        v1 = np.array(p1) - np.array(p2)
        v2 = np.array(p3) - np.array(p2)

        # Handle zero vectors - return NaN for invalid calculations
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)

        if norm1 < 1e-6 or norm2 < 1e-6:
            return np.nan

        cos_angle = np.dot(v1, v2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        return np.degrees(np.arccos(cos_angle))

    def calculate_angle_2point(self, p1: Tuple[float, float, float],
                               p2: Tuple[float, float, float],
                               reference_vector: Tuple[float, float, float]) -> float:
        """
        Calculate angle between vector (p2-p1) and a reference vector.

        Args:
            p1, p2: 3D coordinates of two points
            reference_vector: Reference direction vector

        Returns:
            Angle in degrees (0-180)
        """
        segment_vector = np.array(p2) - np.array(p1)
        ref_vec = np.array(reference_vector)

        norm_seg = np.linalg.norm(segment_vector)
        norm_ref = np.linalg.norm(ref_vec)

        if norm_seg < 1e-6 or norm_ref < 1e-6:
            return 0.0

        cos_angle = np.dot(segment_vector, ref_vec) / (norm_seg * norm_ref)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)

        return np.degrees(np.arccos(cos_angle))

    # ==================================================================
    # GRAVITY-BASED SEGMENT ANGLE CALCULATIONS
    # ==================================================================

    def estimate_gravity_vector(self, landmarks: Dict) -> np.ndarray:
        """
        Estimate gravity vector from pose landmarks.

        CRITICAL: For trunk inclination, we CANNOT use the trunk itself to estimate
        gravity, as this creates a circular dependency (trunk parallel to itself = 0°).

        Instead, use a FIXED vertical reference based on camera orientation.

        Args:
            landmarks: Dictionary of landmark coordinates

        Returns:
            Normalized gravity vector (3D numpy array)
        """
        # FIXED: Use standard camera orientation (Y-axis down = gravity)
        # MediaPipe coordinates: Y increases downward, so gravity is NEGATIVE Y direction
        # This assumes camera is level and person is roughly upright in frame
        return np.array([0, -1, 0])  # Gravity points downward (negative Y in standard coords)

    def calculate_arm_elevation(self, shoulder: Tuple[float, float, float],
                                elbow: Tuple[float, float, float],
                                gravity_vector: np.ndarray) -> float:
        """
        Calculate arm elevation angle from vertical (gravity-based).

        This measures the upper arm segment angle from the vertical (hanging down)
        position, matching IMU-based measurement methodology.

        Angle Definition:
        - 0°: Arm hanging straight down at side
        - 90°: Arm horizontal (perpendicular to gravity)
        - 180°: Arm pointing straight up overhead

        Args:
            shoulder: Shoulder landmark (x, y, z)
            elbow: Elbow landmark (x, y, z)
            gravity_vector: Estimated gravity direction (normalized)

        Returns:
            Arm elevation angle in degrees (0-180°)
        """
        # Calculate upper arm vector (shoulder to elbow)
        arm_vector = np.array(elbow) - np.array(shoulder)

        # Normalize
        arm_norm = np.linalg.norm(arm_vector)
        if arm_norm < 1e-6:
            return 0.0

        arm_unit = arm_vector / arm_norm

        # Calculate angle from gravity vector
        # When arm hangs down, it aligns with gravity (parallel) -> 0°
        # When arm is horizontal, it's perpendicular to gravity -> 90°
        # When arm points up, it's opposite to gravity (anti-parallel) -> 180°
        
        # Since gravity points down (negative Y), and arm hanging down also points down,
        # they are parallel when arm is at rest
        cos_angle = np.dot(arm_unit, gravity_vector)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_from_gravity = np.degrees(np.arccos(cos_angle))

        # The angle_from_gravity gives us:
        # - 0° when arm aligns with gravity (hanging down)
        # - 90° when arm is perpendicular to gravity (horizontal)
        # - 180° when arm is opposite to gravity (pointing up)
        # This is already the elevation angle we want!
        elevation = angle_from_gravity

        return elevation

    def calculate_trunk_inclination(self, hip_center: Tuple[float, float, float],
                                    shoulder_center: Tuple[float, float, float],
                                    gravity_vector: np.ndarray) -> float:
        """
        Calculate trunk inclination angle from vertical (gravity-based).

        This measures trunk forward/backward lean relative to vertical,
        matching IMU-based measurement methodology.

        Angle Definition:
        - Negative: Backward lean (extension)
        - 0°: Upright standing
        - Positive: Forward lean (flexion)

        Args:
            hip_center: Hip center landmark (x, y, z)
            shoulder_center: Shoulder center landmark (x, y, z)
            gravity_vector: Estimated gravity direction (normalized)

        Returns:
            Trunk inclination angle in degrees (-90° to +90°)
        """
        # Calculate trunk vector (hip to shoulder)
        trunk_vector = np.array(shoulder_center) - np.array(hip_center)

        # DEBUG: Log raw coordinates
        self.logger.debug(f"Hip: {hip_center}, Shoulder: {shoulder_center}")
        self.logger.debug(f"Trunk vector: {trunk_vector}")

        # Normalize
        trunk_norm = np.linalg.norm(trunk_vector)
        if trunk_norm < 1e-6:
            self.logger.debug("Trunk vector too small, returning 0°")
            return 0.0

        trunk_unit = trunk_vector / trunk_norm

        # Calculate angle from vertical (opposite of gravity)
        # Gravity points down (-Y), so vertical points up (+Y)
        vertical = -gravity_vector
        cos_angle = np.dot(trunk_unit, vertical)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_from_vertical = np.degrees(np.arccos(cos_angle))

        # Determine forward/backward lean using X-axis (left-right in image)
        # In MediaPipe coordinates:
        # - X is left-right: positive X = right side of image
        # - Y is up-down: positive Y = down (but we use negative Y for up)
        # - Z is depth: negative Z = toward camera (forward), positive Z = away (backward)

        # For forward bending, the shoulder moves forward (positive X) relative to hip
        # So shoulder.x > hip.x means forward lean
        forward_component = trunk_vector[0]  # Use X-component for forward/backward

        # DEBUG LOGGING
        self.logger.debug(
            f"Trunk calc: angle_from_vert={angle_from_vertical:.2f}°, forward_comp(X)={forward_component:.6f}")
        self.logger.debug(f"  trunk_unit={trunk_unit}, vertical={vertical}")
        self.logger.debug(f"  cos_angle={cos_angle:.6f}")

        # Only force to zero if truly vertical (within ±2°)
        if angle_from_vertical < 2:
            self.logger.debug(f"Trunk forced to 0° (angle {angle_from_vertical:.2f}° < 2°)")
            inclination = 0.0
        elif forward_component > 0:  # Shoulder forward (positive X) = forward lean
            inclination = angle_from_vertical
            self.logger.debug(f"Forward lean (X-based): {inclination:.2f}°")
        else:  # Shoulder backward (negative X) = backward lean
            inclination = -angle_from_vertical
            self.logger.debug(f"Backward lean (X-based): {inclination:.2f}°")

        return inclination

    def calculate_segment_angles(self, landmarks: Dict,
                                 visibility: Dict = None) -> Dict[str, float]:
        """
        Calculate gravity-based segment angles (arm elevation, trunk inclination).

        These angles measure body segment orientation relative to gravity,
        matching IMU-based measurement methodology used in HIPE and Wergonomics.

        Args:
            landmarks: Dictionary of landmark coordinates
            visibility: Dictionary of visibility scores (optional)

        Returns:
            Dictionary mapping segment angle names to angles
        """
        segment_angles = {}

        # Estimate gravity vector from pose
        gravity = self.estimate_gravity_vector(landmarks)
        self.logger.debug(f"Gravity vector: {gravity}")

        # Calculate arm elevation angles
        if 'left_shoulder' in landmarks and 'left_elbow' in landmarks:
            if not visibility or visibility.get('left_shoulder', 1.0) >= self.min_visibility:
                elevation = self.calculate_arm_elevation(
                    landmarks['left_shoulder'],
                    landmarks['left_elbow'],
                    gravity
                )
                segment_angles['left_arm_elevation'] = elevation

        if 'right_shoulder' in landmarks and 'right_elbow' in landmarks:
            if not visibility or visibility.get('right_shoulder', 1.0) >= self.min_visibility:
                elevation = self.calculate_arm_elevation(
                    landmarks['right_shoulder'],
                    landmarks['right_elbow'],
                    gravity
                )
                segment_angles['right_arm_elevation'] = elevation

        # Calculate trunk inclination
        if 'hip_center' in landmarks and 'shoulder_center' in landmarks:
            self.logger.debug(
                f"Calculating trunk: hip_center={landmarks['hip_center']}, shoulder_center={landmarks['shoulder_center']}")
            inclination = self.calculate_trunk_inclination(
                landmarks['hip_center'],
                landmarks['shoulder_center'],
                gravity
            )
            segment_angles['trunk_inclination'] = inclination
            self.logger.debug(f"Trunk inclination result: {inclination:.2f}°")
        else:
            self.logger.warning(
                f"Missing hip_center or shoulder_center for trunk calculation. Available: {list(landmarks.keys())}")

        # Calculate neck inclination
        if 'shoulder_center' in landmarks and 'nose' in landmarks:
            if not visibility or visibility.get('nose', 1.0) >= self.min_visibility:
                # Use same method as trunk but for neck segment
                neck_vector = np.array(landmarks['nose']) - np.array(landmarks['shoulder_center'])
                neck_norm = np.linalg.norm(neck_vector)

                if neck_norm > 1e-6:
                    neck_unit = neck_vector / neck_norm
                    vertical = -gravity
                    cos_angle = np.dot(neck_unit, vertical)
                    cos_angle = np.clip(cos_angle, -1.0, 1.0)
                    angle_from_vertical = np.degrees(np.arccos(cos_angle))

                    # Determine forward/backward using Z-axis (depth)
                    # Negative Z = toward camera (forward), positive Z = away (backward)
                    if neck_vector[2] < 0:  # Forward (head toward camera)
                        segment_angles['neck_inclination'] = angle_from_vertical
                    else:  # Backward (head away from camera)
                        segment_angles['neck_inclination'] = -angle_from_vertical

        return segment_angles

    # Backward compatibility aliases for tests
    def _calculate_3point_angle(self, p1: Tuple[float, float, float],
                                p2: Tuple[float, float, float],
                                p3: Tuple[float, float, float]) -> float:
        """Backward compatibility alias for calculate_angle_3point()."""
        return self.calculate_angle_3point(p1, p2, p3)

    def _calculate_2point_angle(self, p1: Union[Tuple[float, float, float], np.ndarray],
                                p2: Union[Tuple[float, float, float], np.ndarray, None] = None,
                                reference: Tuple[float, float, float] = (0, 1, 0)) -> float:
        """
        Backward compatibility alias for calculate_angle_2point().
        
        Supports two calling conventions:
        1. _calculate_2point_angle(vector, reference) - direct vector angle
        2. _calculate_2point_angle(p1, p2, reference) - angle from two points
        """
        # Check if p2 is None or looks like a reference vector (tuple of 3 floats)
        if p2 is None or (isinstance(p2, tuple) and len(p2) == 3 and not isinstance(p1, tuple)):
            # Convention 1: p1 is a vector, p2 is actually the reference
            if p2 is not None:
                reference = p2
            vector = np.array(p1) if not isinstance(p1, np.ndarray) else p1
            ref_vec = np.array(reference)
            
            norm_vec = np.linalg.norm(vector)
            norm_ref = np.linalg.norm(ref_vec)
            
            if norm_vec < 1e-6 or norm_ref < 1e-6:
                return 0.0
            
            cos_angle = np.dot(vector, ref_vec) / (norm_vec * norm_ref)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            return np.degrees(np.arccos(cos_angle))
        else:
            # Convention 2: p1 and p2 are points, calculate vector and angle
            return self.calculate_angle_2point(p1, p2, reference)

    def calculate_angle_from_landmarks(self, joint_name: str,
                                       landmarks: Dict) -> Optional[float]:
        """
        Calculate angle for a specific joint using predefined joint pairs.

        Args:
            joint_name: Name of the joint (e.g., 'left_elbow')
            landmarks: Dictionary of landmark coordinates

        Returns:
            Angle in degrees, or None if landmarks missing
        """
        if joint_name not in JOINT_PAIRS:
            self.logger.warning(f"Unknown joint: {joint_name}")
            return None

        joint_def = JOINT_PAIRS[joint_name]

        # Check if this is a 2-point or 3-point angle
        if joint_name in TWO_POINT_JOINTS:
            # 2-point angle: p1-p2 relative to reference vector
            if len(joint_def) != 2:
                self.logger.warning(f"Expected 2 points for {joint_name}, got {len(joint_def)}")
                return None

            p1_name, p2_name = joint_def
            if p1_name not in landmarks or p2_name not in landmarks:
                return None

            ref_vector = REFERENCE_VECTORS.get(joint_name, (0, 1, 0))
            return self.calculate_angle_2point(
                landmarks[p1_name], landmarks[p2_name], ref_vector
            )

        elif joint_name in THREE_POINT_JOINTS:
            # 3-point angle: p1-p2-p3
            if len(joint_def) != 3:
                self.logger.warning(f"Expected 3 points for {joint_name}, got {len(joint_def)}")
                return None

            p1_name, p2_name, p3_name = joint_def
            if (p1_name not in landmarks or
                    p2_name not in landmarks or
                    p3_name not in landmarks):
                return None

            return self.calculate_angle_3point(
                landmarks[p1_name], landmarks[p2_name], landmarks[p3_name]
            )

        else:
            self.logger.warning(f"Joint {joint_name} not classified as 2-point or 3-point")
            return None

    def calculate_all_angles(self, landmarks: Dict,
                             visibility: Dict = None,
                             include_segment_angles: bool = True) -> Dict[str, float]:
        """
        Calculate angles for all defined joints.

        This method calculates BOTH joint angles (3-point) and segment angles
        (gravity-based) to support different ergonomic assessment frameworks.

        Args:
            landmarks: Dictionary of landmark coordinates
            visibility: Dictionary of visibility scores (optional)
            include_segment_angles: If True, calculate gravity-based segment angles

        Returns:
            Dictionary mapping joint names to angles
        """
        angles = {}

        # Calculate traditional joint angles (3-point and 2-point)
        for joint_name in JOINT_PAIRS.keys():
            # Check visibility if provided
            if visibility and joint_name in visibility:
                if visibility[joint_name] < self.min_visibility:
                    continue

            angle = self.calculate_angle_from_landmarks(joint_name, landmarks)
            if angle is not None:
                angles[joint_name] = angle

        # Calculate gravity-based segment angles (for HIPE/Wergonomics)
        if include_segment_angles:
            segment_angles = self.calculate_segment_angles(landmarks, visibility)
            angles.update(segment_angles)

        return angles

    # ==================================================================
    # CALIBRATION METHODS
    # ==================================================================

    def set_calibration(self, reference_angles: Dict[str, float]):
        """
        Set calibration reference angles.

        Args:
            reference_angles: Dictionary mapping joint names to reference angles
        """
        self.calibration = reference_angles
        self.logger.info(f"Calibration set with {len(reference_angles)} joints")

    def load_calibration_from_file(self, calibration_file: str) -> bool:
        """
        Load calibration from JSON file.

        Args:
            calibration_file: Path to calibration JSON file

        Returns:
            True if loaded successfully
        """
        import json
        try:
            with open(calibration_file, 'r') as f:
                data = json.load(f)

            self.calibration = data.get('reference_angles', {})
            self.calibration_file = calibration_file

            self.logger.info(f"Loaded calibration from: {calibration_file}")
            self.logger.info(f"  Joints: {len(self.calibration)}")

            return True

        except Exception as e:
            self.logger.error(f"Failed to load calibration: {e}")
            return False

    def calculate_angles_relative_to_calibration(self, landmarks: Dict,
                                                 visibility: Dict = None) -> Dict[str, float]:
        """
        Calculate angles relative to calibrated zero position.

        This subtracts the reference angles from measured angles to obtain
        deviation from neutral posture, matching IMU-based methodology.

        Args:
            landmarks: Dictionary of landmark coordinates
            visibility: Dictionary of visibility scores

        Returns:
            Dictionary of angles relative to calibration
        """
        if not self.calibration:
            self.logger.warning("No calibration set - returning absolute angles")
            return self.calculate_all_angles(landmarks, visibility)

        # Calculate absolute angles
        absolute_angles = self.calculate_all_angles(landmarks, visibility)

        # Subtract calibration
        relative_angles = {}
        for joint, abs_angle in absolute_angles.items():
            if joint in self.calibration:
                # Ensure angle stays within plausible range
                rel_angle = abs_angle - self.calibration[joint]

                # Normalize to 0-180 range if needed
                if rel_angle < 0:
                    rel_angle = 0
                elif rel_angle > 180:
                    rel_angle = 180

                relative_angles[joint] = rel_angle
            else:
                # Joint not in calibration, use absolute
                relative_angles[joint] = abs_angle

        return relative_angles

    def clear_calibration(self):
        """Clear current calibration."""
        self.calibration = None
        self.calibration_file = None
        self.logger.info("Calibration cleared")

    # ==================================================================
    # POSE PROCESSING METHODS - FIXED
    # ==================================================================

    def _create_center_points(self, landmarks: Dict) -> Dict:
        """
        Create center points (hip_center, shoulder_center) needed for 2-point angles.

        Args:
            landmarks: Original landmarks dictionary

        Returns:
            Enhanced landmarks dictionary with center points
        """
        enhanced = landmarks.copy() if landmarks else {}

        if not landmarks:
            return enhanced

        # Calculate hip_center (midpoint of left and right hip)
        if 'left_hip' in landmarks and 'right_hip' in landmarks:
            left_hip = landmarks['left_hip']
            right_hip = landmarks['right_hip']
            hip_center = (
                (left_hip[0] + right_hip[0]) / 2,
                (left_hip[1] + right_hip[1]) / 2,
                (left_hip[2] + right_hip[2]) / 2
            )
            enhanced['hip_center'] = hip_center
            self.logger.debug(f"Created hip_center")

        # Calculate shoulder_center (midpoint of left and right shoulder)
        if 'left_shoulder' in landmarks and 'right_shoulder' in landmarks:
            left_shoulder = landmarks['left_shoulder']
            right_shoulder = landmarks['right_shoulder']
            shoulder_center = (
                (left_shoulder[0] + right_shoulder[0]) / 2,
                (left_shoulder[1] + right_shoulder[1]) / 2,
                (left_shoulder[2] + right_shoulder[2]) / 2
            )
            enhanced['shoulder_center'] = shoulder_center
            self.logger.debug(f"Created shoulder_center")

        return enhanced

    def calculate_angles_from_poses(self, poses_data: List[Dict]) -> pd.DataFrame:
        """
        Calculate angles from pose data list.

        This method computes real angles from landmarks and creates center points
        (hip_center, shoulder_center) required for trunk angle.

        Args:
            poses_data: List of pose dictionaries containing landmarks

        Returns:
            DataFrame with angle data for each frame
        """
        if not poses_data:
            return pd.DataFrame()

        # Create reverse mapping from index to name
        from src.constants import JOINT_INDICES
        index_to_name = {v: k for k, v in JOINT_INDICES.items()}

        results = []
        for pose in poses_data:
            frame_num = pose.get('frame_number', 0)
            timestamp = pose.get('timestamp', 0.0)

            # Get landmarks - handle different possible formats
            landmarks = pose.get('landmarks', {})
            
            # Convert landmarks to dict with NAMED keys if needed
            if isinstance(landmarks, list):
                # List format: convert to named dict
                landmark_dict = {}
                for i, lm in enumerate(landmarks):
                    landmark_name = index_to_name.get(i)
                    if landmark_name:
                        if hasattr(lm, 'x') and hasattr(lm, 'y') and hasattr(lm, 'z'):
                            landmark_dict[landmark_name] = (lm.x, lm.y, lm.z)
                        elif isinstance(lm, (tuple, list)) and len(lm) >= 3:
                            landmark_dict[landmark_name] = (lm[0], lm[1], lm[2])
                landmarks = landmark_dict
            elif isinstance(landmarks, dict) and landmarks:
                # Check if dict uses numeric keys (need conversion) or string keys (already converted)
                first_key = next(iter(landmarks.keys()))
                if isinstance(first_key, int):
                    # Dict with numeric indices: convert to named dict
                    landmark_dict = {}
                    for idx, lm_data in landmarks.items():
                        landmark_name = index_to_name.get(idx)
                        if landmark_name:
                            # Handle different landmark data formats
                            if isinstance(lm_data, dict):
                                # Dict format: {'x': val, 'y': val, 'z': val}
                                landmark_dict[landmark_name] = (
                                    lm_data.get('x', 0),
                                    lm_data.get('y', 0),
                                    lm_data.get('z', 0)
                                )
                            elif isinstance(lm_data, (tuple, list)) and len(lm_data) >= 3:
                                # Tuple/list format: (x, y, z, ...)
                                landmark_dict[landmark_name] = (lm_data[0], lm_data[1], lm_data[2])
                    landmarks = landmark_dict

            # Create center points needed for 2-point angles
            enhanced_landmarks = self._create_center_points(landmarks) if landmarks else {}

            # Get visibility if available
            visibility = pose.get('visibility', {})

            # Calculate angles using the real computation pipeline
            if enhanced_landmarks:
                if self.calibration:
                    angles = self.calculate_angles_relative_to_calibration(enhanced_landmarks, visibility)
                else:
                    angles = self.calculate_all_angles(enhanced_landmarks, visibility)
            else:
                angles = {}

            # Debug: Log trunk angle if present
            if 'trunk' in angles:
                self.logger.debug(f"Frame {frame_num}: trunk angle = {angles['trunk']:.2f}°")

            # Build frame data
            frame_data = {
                'frame_number': frame_num,
                'timestamp': timestamp
            }

            # Add angle columns with proper joint naming (add '_angle' suffix)
            for joint, angle in angles.items():
                frame_data[f'{joint}_angle'] = angle

            results.append(frame_data)

        df = pd.DataFrame(results)
        self.logger.info(
            f"Calculated angles for {len(df)} frames with {len([c for c in df.columns if '_angle' in c])} joints")
        return df

    # ==================================================================
    # VELOCITY CALCULATION - FIXED VERSION
    # ==================================================================

    def calculate_angular_velocity(self, angle_series: List[float],
                                   time_interval: float) -> List[float]:
        """
        Calculate angular velocity from angle time series.

        Args:
            angle_series: List of angles in degrees
            time_interval: Time between samples in seconds

        Returns:
            List of angular velocities in degrees/second
        """
        if len(angle_series) < 2:
            return [0.0] * len(angle_series)

        # Calculate differences
        diffs = np.diff(angle_series)

        # Convert to velocity
        velocities = diffs / time_interval

        # Pad first element (assume same as first valid velocity)
        velocities = np.concatenate([[velocities[0]], velocities])

        # Apply smoothing if configured
        if self.smoothing_window > 1 and self.filter_type == 'savgol':
            try:
                window = min(self.smoothing_window, len(velocities))
                if window % 2 == 0:
                    window += 1  # Savgol requires odd window
                if window >= 3:
                    velocities = signal.savgol_filter(velocities, window, 2)
            except Exception as e:
                self.logger.debug(f"Smoothing failed: {e}")

        return velocities.tolist()

    def calculate_velocity_series(self, angle_df: pd.DataFrame,
                                  fps: float = None) -> pd.DataFrame:
        """
        Calculate angular velocities for all joints in a DataFrame.

        IMPORTANT: Velocity columns are named with '_velocity' suffix to distinguish
        them from angle columns. This ensures proper identification by framework modules.

        Args:
            angle_df: DataFrame with columns as joints, rows as time
            fps: Frames per second (overrides self.fps if provided)

        Returns:
            DataFrame of angular velocities with '_velocity' column names
        """
        if fps is None:
            fps = self.fps

        time_interval = 1.0 / fps
        velocity_df = pd.DataFrame(index=angle_df.index)

        # Get angle columns (exclude metadata columns)
        angle_cols = [col for col in angle_df.columns
                      if col not in ['frame_number', 'timestamp'] and col.endswith('_angle')]

        self.logger.info(f"Calculating velocities for {len(angle_cols)} angle columns")

        for col in angle_cols:
            # Drop NaN values for calculation
            valid_mask = angle_df[col].notna()
            valid_angles = angle_df.loc[valid_mask, col].values

            if len(valid_angles) > 0:
                velocities = self.calculate_angular_velocity(valid_angles, time_interval)

                # Create series with original index
                velocity_series = pd.Series(index=angle_df.index, dtype=float)
                velocity_series.loc[valid_mask] = velocities

                # Name the column with '_velocity' suffix (CRITICAL for HIPE module)
                velocity_col = f"{col}_velocity"
                velocity_df[velocity_col] = velocity_series

                self.logger.debug(f"Created velocity column: {velocity_col}")

        self.logger.info(f"Created {len(velocity_df.columns)} velocity columns")

        # Verify velocity columns were created correctly
        if len(velocity_df.columns) > 0:
            sample_col = list(velocity_df.columns)[0]
            self.logger.info(
                f"Sample velocity column '{sample_col}' has {velocity_df[sample_col].notna().sum()} valid values")
        else:
            self.logger.warning("No velocity columns were created!")

        return velocity_df

    # ==================================================================
    # RESEARCH METRICS (HIPE Study Compliance)
    # ==================================================================

    def calculate_time_above_thresholds(self, angle_series: pd.Series,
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

    def calculate_angle_percentiles(self, angle_series: pd.Series,
                                    percentiles: List[int] = None) -> Dict[int, float]:
        """
        Calculate specified percentiles of angle distribution.

        Args:
            angle_series: Series of angle values
            percentiles: List of percentiles to calculate (e.g., [10, 50, 90])

        Returns:
            Dictionary mapping percentile to angle value
        """
        if percentiles is None:
            percentiles = self.percentile_levels

        if angle_series.empty:
            return {p: 0.0 for p in percentiles}

        results = {}
        for p in percentiles:
            results[p] = float(np.percentile(angle_series.dropna(), p))

        return results

    def calculate_velocity_categories(self, velocity_series: pd.Series,
                                      low_thresh: float = None,
                                      high_thresh: float = None) -> Dict[str, float]:
        """
        Calculate percentage of time in low, medium, and high velocity categories.

        Args:
            velocity_series: Series of angular velocities
            low_thresh: Threshold for low velocity (below this is "static")
            high_thresh: Threshold for high velocity (above this is "fast")

        Returns:
            Dictionary with keys: 'low', 'medium', 'high' percentages
        """
        if low_thresh is None:
            low_thresh = VELOCITY_LOW_MAX
        if high_thresh is None:
            high_thresh = VELOCITY_HIGH_MIN

        if velocity_series.empty:
            return {'low': 0.0, 'medium': 0.0, 'high': 0.0}

        total = len(velocity_series)
        abs_velocity = np.abs(velocity_series)  # Use absolute velocity

        low = (abs_velocity < low_thresh).sum()
        high = (abs_velocity > high_thresh).sum()
        medium = total - low - high

        return {
            'low': (low / total) * 100.0,
            'medium': (medium / total) * 100.0,
            'high': (high / total) * 100.0
        }

    def calculate_neutral_recovery_frequency(self, angle_series: pd.Series,
                                             neutral_max: float = None,
                                             min_duration_seconds: float = 3.0,
                                             fps: float = None) -> Dict[str, float]:
        """
        Calculate frequency of neutral posture recovery periods.

        This counts periods where angle remains below neutral_max for at least
        min_duration_seconds, and returns the frequency per minute.

        Args:
            angle_series: Series of angle values
            neutral_max: Maximum angle considered "neutral"
            min_duration_seconds: Minimum duration to count as recovery
            fps: Frames per second

        Returns:
            Dictionary with:
            - 'frequency_per_minute': Number of recovery periods per minute
            - 'total_recovery_time': Total time spent in recovery (seconds)
            - 'avg_recovery_duration': Average duration of recovery periods (seconds)
            - 'num_recovery_periods': Number of recovery periods
        """
        if neutral_max is None:
            neutral_max = ARM_NEUTRAL_MAX

        if fps is None:
            fps = self.fps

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
        min_duration_frames = int(min_duration_seconds * fps)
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

    def check_action_levels(self, metrics: Dict[str, float]) -> Dict[str, bool]:
        """
        Check if metrics exceed action levels from literature.

        Args:
            metrics: Dictionary of calculated metrics

        Returns:
            Dictionary of flags indicating exceedances
        """
        flags = {}

        # Arm >30° time
        if 'arm_time_above_30' in metrics:
            flags['arm_30_exceeded'] = bool(metrics['arm_time_above_30'] > ACTION_LEVELS['arm_30_exceed'])

        # Arm >60° time
        if 'arm_time_above_60' in metrics:
            flags['arm_60_exceeded'] = bool(metrics['arm_time_above_60'] > ACTION_LEVELS['arm_60_exceed'])

        # Arm median velocity
        if 'arm_median_velocity' in metrics:
            flags['arm_velocity_exceeded'] = bool(metrics['arm_median_velocity'] > ACTION_LEVELS[
                'arm_median_velocity_exceed'])

        # Trunk >45° time
        if 'trunk_time_above_45' in metrics:
            flags['trunk_45_exceeded'] = bool(metrics['trunk_time_above_45'] > ACTION_LEVELS['trunk_45_exceed'])

        return flags

    # ==================================================================
    # COMPREHENSIVE ANALYSIS
    # ==================================================================

    def analyze_angle_data(self, angle_df: pd.DataFrame,
                           velocity_df: pd.DataFrame = None,
                           fps: float = None,
                           joint_categories: Dict[str, List[str]] = None) -> Dict:
        """
        Perform comprehensive analysis on angle data.

        This combines all analysis methods into a single results dictionary.

        Args:
            angle_df: DataFrame of angles (columns: joints, rows: time)
            velocity_df: DataFrame of velocities (if None, calculated)
            fps: Frames per second (overrides self.fps if provided)
            joint_categories: Optional mapping of joint categories

        Returns:
            Dictionary with all analysis results
        """
        if fps is None:
            fps = self.fps

        if velocity_df is None:
            velocity_df = self.calculate_velocity_series(angle_df, fps)

        results = {
            'summary': {},
            'percentiles': {},
            'time_above': {},
            'velocity_categories': {},
            'recovery_metrics': {},
            'action_level_flags': {}
        }

        # Define joint groups for research metrics
        arm_joints = ['upper_arms', 'left_elbow', 'right_elbow']
        trunk_joints = ['trunk']

        # Get angle columns (exclude metadata)
        angle_cols = [col for col in angle_df.columns
                      if col not in ['frame_number', 'timestamp']]

        for joint in angle_cols:
            joint_angles = angle_df[joint].dropna()

            if len(joint_angles) == 0:
                continue

            # Percentiles
            results['percentiles'][joint] = self.calculate_angle_percentiles(joint_angles)

            # Time above thresholds (use appropriate thresholds)
            if any(arm in joint for arm in ['upper_arms', 'elbow']):
                thresholds = ARM_ELEVATION_THRESHOLDS
            elif any(trunk in joint for trunk in ['trunk']):
                thresholds = TRUNK_FLEXION_THRESHOLDS
            else:
                thresholds = self.angle_thresholds

            time_above = self.calculate_time_above_thresholds(joint_angles, thresholds)
            results['time_above'][joint] = time_above

            # Velocity categories if velocity data available
            # Note: velocity_df columns have '_velocity' suffix
            vel_col = f"{joint}_velocity"
            if vel_col in velocity_df.columns:
                joint_vel = velocity_df[vel_col].dropna()
                if len(joint_vel) > 0:
                    results['velocity_categories'][joint] = self.calculate_velocity_categories(joint_vel)

            # Recovery metrics for arm and trunk
            if 'upper_arms' in joint or 'elbow' in joint:
                recovery = self.calculate_neutral_recovery_frequency(
                    joint_angles, neutral_max=ARM_NEUTRAL_MAX, fps=fps
                )
                results['recovery_metrics'][f"{joint}_recovery"] = recovery
            elif 'trunk' in joint:
                recovery = self.calculate_neutral_recovery_frequency(
                    joint_angles, neutral_max=TRUNK_NEUTRAL_MAX, fps=fps
                )
                results['recovery_metrics'][f"{joint}_recovery"] = recovery

        # Calculate summary metrics for key joints
        for joint in ['upper_arms', 'trunk', 'left_elbow', 'right_elbow']:
            angle_col = f'{joint}_angle' if '_angle' not in joint else joint
            if angle_col in angle_df.columns:
                angles = angle_df[angle_col].dropna()
                if len(angles) > 0:
                    results['summary'][f"{joint}_mean"] = float(angles.mean())
                    results['summary'][f"{joint}_std"] = float(angles.std())
                    results['summary'][f"{joint}_p50"] = float(np.percentile(angles, 50))
                    results['summary'][f"{joint}_p90"] = float(np.percentile(angles, 90))

        # Calculate velocity summary
        for joint in velocity_df.columns:
            vel = velocity_df[joint].dropna()
            if len(vel) > 0:
                results['summary'][f"{joint}_vel_mean"] = float(np.abs(vel).mean())
                results['summary'][f"{joint}_vel_p50"] = float(np.percentile(np.abs(vel), 50))
                results['summary'][f"{joint}_vel_p90"] = float(np.percentile(np.abs(vel), 90))

        # Check action levels
        metrics_for_flags = {
            'arm_time_above_30': results['time_above'].get('upper_arms_angle', {}).get(30, 0),
            'arm_time_above_60': results['time_above'].get('upper_arms_angle', {}).get(60, 0),
            'arm_median_velocity': results['summary'].get('upper_arms_angle_vel_p50', 0),
            'trunk_time_above_45': results['time_above'].get('trunk_angle', {}).get(45, 0)
        }
        results['action_level_flags'] = self.check_action_levels(metrics_for_flags)

        return results

    # ==================================================================
    # MOVEMENT CHARACTERISTICS
    # ==================================================================

    def calculate_movement_characteristics(self, df: pd.DataFrame) -> Dict:
        """
        Calculate movement characteristics from angle DataFrame.

        Args:
            df: DataFrame with angle data

        Returns:
            Dictionary of movement characteristics
        """
        characteristics = {}

        # Get angle columns (exclude metadata)
        angle_cols = [col for col in df.columns
                      if col not in ['timestamp', 'frame_number'] and not col.endswith('_velocity')]

        for col in angle_cols:
            joint_name = col.replace('_angle', '')
            angles = df[col].dropna()

            if len(angles) == 0:
                continue

            char = {
                'mean_angle': float(angles.mean()),
                'angular_range': float(angles.max() - angles.min()),
                'std_angle': float(angles.std())
            }

            # Add velocity if available
            vel_col = f'{col}_velocity'
            if vel_col in df.columns:
                velocities = df[vel_col].dropna()
                if len(velocities) > 0:
                    char['mean_velocity'] = float(np.abs(velocities).mean())
                    char['max_velocity'] = float(np.abs(velocities).max())
                    char['movement_smoothness'] = self._calculate_smoothness(angles.values)

            characteristics[joint_name] = char

        return characteristics

    def _calculate_smoothness(self, signal_data: np.ndarray) -> float:
        """Calculate movement smoothness using jerk metric."""
        if len(signal_data) < 3:
            return 0.0

        # Calculate jerk (third derivative)
        velocity = np.diff(signal_data)
        acceleration = np.diff(velocity)
        jerk = np.diff(acceleration)

        # Return RMS of jerk as smoothness metric
        return float(np.sqrt(np.mean(jerk ** 2)))

    def detect_static_postures(self, df: pd.DataFrame,
                               velocity_threshold: float = 2.0,
                               min_duration: float = 1.0) -> pd.DataFrame:
        """
        Detect static posture periods.

        Args:
            df: DataFrame with velocity columns
            velocity_threshold: Maximum velocity for static posture (°/s)
            min_duration: Minimum duration for static period (seconds)

        Returns:
            DataFrame with static detection columns
        """
        result_df = df.copy()

        # Find velocity columns
        vel_cols = [col for col in df.columns if col.endswith('_velocity')]

        if not vel_cols:
            result_df['is_static'] = False
            result_df['is_static_frame'] = False
            return result_df

        # Check if all velocities below threshold (treat NaN as static/zero velocity)
        is_static_frame = pd.Series(True, index=df.index)
        for col in vel_cols:
            # Fill NaN with 0 (assume static if velocity unknown)
            vel_filled = df[col].fillna(0)
            is_static_frame &= (vel_filled.abs() < velocity_threshold)

        # Convert to Python bool
        result_df['is_static_frame'] = is_static_frame.astype(bool)

        # Apply minimum duration filter
        # Use a forward-backward check: a frame is static if it has min_frames consecutive static frames
        # either forward, backward, or centered around it
        min_frames = int(min_duration * self.fps)
        
        # Forward rolling: check if next min_frames are static
        forward_static = is_static_frame.rolling(window=min_frames, min_periods=min_frames).sum() >= min_frames
        # Backward rolling: check if previous min_frames were static  
        backward_static = is_static_frame[::-1].rolling(window=min_frames, min_periods=min_frames).sum()[::-1] >= min_frames
        
        # A frame is static if either forward or backward window is fully static
        is_static = forward_static | backward_static
        
        # Convert to Python bool, filling any remaining NaN with False
        result_df['is_static'] = is_static.fillna(False).astype(bool)

        return result_df

    # ==================================================================
    # SMOOTHING AND UTILITY METHODS
    # ==================================================================

    def smooth_angles(self, angle_df: pd.DataFrame) -> pd.DataFrame:
        """Apply temporal smoothing to angle data."""
        if self.filter_type == 'savgol':
            try:
                window = min(self.smoothing_window, len(angle_df))
                if window % 2 == 0:
                    window += 1
                if window >= 3:
                    return angle_df.apply(
                        lambda x: signal.savgol_filter(x, window, 2) if x.notna().any() else x
                    )
            except Exception as e:
                self.logger.debug(f"Smoothing failed: {e}")

        return angle_df

    def filter_by_visibility(self, angle_df: pd.DataFrame,
                             visibility_df: pd.DataFrame) -> pd.DataFrame:
        """Filter out angles with low visibility."""
        filtered = angle_df.copy()
        for joint in angle_df.columns:
            if joint in visibility_df.columns:
                low_vis = visibility_df[joint] < self.min_visibility
                filtered.loc[low_vis, joint] = np.nan
        return filtered

    # ==================================================================
    # TEST COMPATIBILITY ALIASES
    # ==================================================================

    def _calculate_percentiles(self, angle_series: pd.Series,
                               percentiles: List[int]) -> Dict[int, float]:
        """Alias for calculate_angle_percentiles() for test compatibility."""
        return self.calculate_angle_percentiles(angle_series, percentiles)

    def _calculate_time_above_thresholds(self, angle_series: pd.Series,
                                         thresholds: List[float]) -> Dict[float, float]:
        """Alias for calculate_time_above_thresholds() for test compatibility."""
        return self.calculate_time_above_thresholds(angle_series, thresholds)

    def _calculate_velocity_categories(self, velocity_series: pd.Series,
                                       low_thresh: float,
                                       high_thresh: float) -> Dict[str, float]:
        """Alias for calculate_velocity_categories() for test compatibility."""
        return self.calculate_velocity_categories(velocity_series, low_thresh, high_thresh)

    def _calculate_neutral_recovery_frequency(self, angle_series: pd.Series,
                                              neutral_max: float,
                                              min_duration_seconds: float,
                                              fps: float) -> Dict[str, float]:
        """Alias for calculate_neutral_recovery_frequency() for test compatibility."""
        return self.calculate_neutral_recovery_frequency(angle_series, neutral_max,
                                                         min_duration_seconds, fps)

    def _check_action_levels(self, metrics: Dict[str, float]) -> Dict[str, bool]:
        """Alias for check_action_levels() for test compatibility."""
        return self.check_action_levels(metrics)

    def _smooth_angles(self, angle_df: pd.DataFrame) -> pd.DataFrame:
        """Alias for smooth_angles() for test compatibility."""
        return self.smooth_angles(angle_df)

    def _calculate_velocities(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate velocities for all angle columns in DataFrame."""
        result_df = df.copy()
        angle_cols = [col for col in df.columns if col not in ['timestamp', 'frame_number']]

        for col in angle_cols:
            if 'timestamp' in df.columns:
                time_diffs = df['timestamp'].diff()
                angle_diffs = df[col].diff()
                result_df[f'{col}_velocity'] = angle_diffs / time_diffs
            else:
                # Assume constant frame rate
                result_df[f'{col}_velocity'] = df[col].diff() * self.fps

        return result_df

    def _calculate_frame_angles(self, landmarks: List[Tuple]) -> Dict[str, float]:
        """
        Calculate angles from landmark list for test compatibility.

        Args:
            landmarks: List of landmark tuples (x, y, z, visibility)

        Returns:
            Dictionary of angles
        """
        # Convert list to dictionary with NAMED landmarks for compatibility
        from src.constants import JOINT_INDICES
        index_to_name = {v: k for k, v in JOINT_INDICES.items()}
        
        landmark_dict = {}
        if landmarks and len(landmarks) > 0:
            for i, lm in enumerate(landmarks):
                landmark_name = index_to_name.get(i)
                if landmark_name and len(lm) >= 3:
                    landmark_dict[landmark_name] = (lm[0], lm[1], lm[2])

        # Create center points needed for trunk angle calculation
        enhanced_landmarks = self._create_center_points(landmark_dict)
        
        return self.calculate_all_angles(enhanced_landmarks)

    def _velocity_accelerometer_to_gyroscope(self, acc_velocity: float) -> float:
        """Convert accelerometer velocity to gyroscope velocity."""
        return acc_velocity / 2.0

    def _velocity_gyroscope_to_accelerometer(self, gyro_velocity: float) -> float:
        """Convert gyroscope velocity to accelerometer velocity."""
        return gyro_velocity * 2.0

    # Test compatibility aliases for public API
    def apply_smoothing(self, angle_df: pd.DataFrame) -> pd.DataFrame:
        """Alias for smooth_angles() for test compatibility."""
        return self.smooth_angles(angle_df)

    def calculate_velocities(self, angle_df: pd.DataFrame) -> pd.DataFrame:
        """Alias for calculate_velocity_series() for test compatibility."""
        return self.calculate_velocity_series(angle_df)

    def calculate_percentiles_analysis(self, angle_df: pd.DataFrame) -> Dict:
        """Calculate percentile analysis for all angle columns."""
        results = {}
        for col in angle_df.columns:
            if col.endswith('_angle'):
                # Keep the full column name with _angle suffix for consistency
                angle_series = angle_df[col].dropna()
                if len(angle_series) > 0:
                    percentiles = self.calculate_angle_percentiles(angle_series)
                    results[f'{col}_percentiles'] = percentiles
        return results

    def calculate_time_proportions_analysis(self, angle_df: pd.DataFrame) -> Dict:
        """Calculate time proportion analysis for all angle columns."""
        results = {}
        for col in angle_df.columns:
            # Skip metadata columns
            if col in ['frame_number', 'timestamp']:
                continue
            
            # Process angle columns - handle both formats:
            # 1. Standard format: 'trunk_angle' -> key 'trunk'  
            # 2. Test format: 'trunk_flexion' -> key 'trunk_flexion'
            angle_series = angle_df[col].dropna()
            if len(angle_series) > 0:
                # Determine the key name
                if col.endswith('_angle'):
                    # Standard format: remove '_angle' suffix
                    # But if the base name is just 'trunk', use 'trunk_flexion' for compatibility
                    base_name = col.replace('_angle', '')
                    if base_name == 'trunk':
                        joint_name = 'trunk_flexion'
                    else:
                        joint_name = base_name
                else:
                    # Non-standard format: use column name as-is
                    joint_name = col
                
                time_above = self.calculate_time_above_thresholds(
                    angle_series, self.angle_thresholds
                )
                results[joint_name] = time_above
        return results

    # ==================================================================
    # ANGLE VALIDATION METHODS
    # ==================================================================

    def validate_arm_elevation(self, angle: float, posture: str) -> Dict[str, Any]:
        """
        Validate arm elevation angle against expected ranges.

        Args:
            angle: Measured arm elevation angle (degrees)
            posture: Expected posture ('arms_at_sides', 'arms_horizontal', 'arms_overhead')

        Returns:
            Dictionary with validation results:
            - valid: Boolean indicating if angle is in expected range
            - expected_range: Tuple of (min, max) expected angles
            - error: Difference from expected range (0 if valid)
            - message: Human-readable validation message
        """
        if posture not in VALIDATION_THRESHOLDS['arm_elevation']:
            return {
                'valid': False,
                'expected_range': None,
                'error': None,
                'message': f"Unknown posture: {posture}"
            }

        expected_range = VALIDATION_THRESHOLDS['arm_elevation'][posture]
        min_angle, max_angle = expected_range

        valid = min_angle <= angle <= max_angle

        if valid:
            error = 0.0
            message = f"Arm elevation {angle:.1f}° is valid for {posture}"
        else:
            if angle < min_angle:
                error = min_angle - angle
                message = f"Arm elevation {angle:.1f}° is {error:.1f}° below expected range for {posture}"
            else:
                error = angle - max_angle
                message = f"Arm elevation {angle:.1f}° is {error:.1f}° above expected range for {posture}"

        return {
            'valid': valid,
            'expected_range': expected_range,
            'error': error,
            'message': message
        }

    def validate_trunk_inclination(self, angle: float, posture: str) -> Dict[str, Any]:
        """
        Validate trunk inclination angle against expected ranges.

        Args:
            angle: Measured trunk inclination angle (degrees)
            posture: Expected posture ('standing_upright', 'bent_45_forward', 'leaning_backward')

        Returns:
            Dictionary with validation results (same format as validate_arm_elevation)
        """
        if posture not in VALIDATION_THRESHOLDS['trunk_inclination']:
            return {
                'valid': False,
                'expected_range': None,
                'error': None,
                'message': f"Unknown posture: {posture}"
            }

        expected_range = VALIDATION_THRESHOLDS['trunk_inclination'][posture]
        min_angle, max_angle = expected_range

        valid = min_angle <= angle <= max_angle

        if valid:
            error = 0.0
            message = f"Trunk inclination {angle:.1f}° is valid for {posture}"
        else:
            if angle < min_angle:
                error = min_angle - angle
                message = f"Trunk inclination {angle:.1f}° is {abs(error):.1f}° below expected range for {posture}"
            else:
                error = angle - max_angle
                message = f"Trunk inclination {angle:.1f}° is {error:.1f}° above expected range for {posture}"

        return {
            'valid': valid,
            'expected_range': expected_range,
            'error': error,
            'message': message
        }

    def calculate_validation_metrics(self, measured_angles: pd.Series,
                                     ground_truth_angles: pd.Series) -> Dict[str, float]:
        """
        Calculate validation metrics comparing measured angles to ground truth.

        Metrics calculated:
        - MAE (Mean Absolute Error)
        - RMSE (Root Mean Square Error)
        - Correlation (Pearson r)
        - Bias (systematic over/under-estimation)
        - Percentile agreement (P50, P90)

        Args:
            measured_angles: Series of measured angles
            ground_truth_angles: Series of ground truth angles (same length)

        Returns:
            Dictionary of validation metrics
        """
        if len(measured_angles) != len(ground_truth_angles):
            raise ValueError("Measured and ground truth series must have same length")

        # Remove NaN values
        valid_mask = measured_angles.notna() & ground_truth_angles.notna()
        measured = measured_angles[valid_mask].values
        ground_truth = ground_truth_angles[valid_mask].values

        if len(measured) == 0:
            return {
                'mae': np.nan,
                'rmse': np.nan,
                'correlation': np.nan,
                'bias': np.nan,
                'p50_diff': np.nan,
                'p90_diff': np.nan,
                'n_samples': 0
            }

        # Calculate errors
        errors = measured - ground_truth
        abs_errors = np.abs(errors)

        # Mean Absolute Error
        mae = float(np.mean(abs_errors))

        # Root Mean Square Error
        rmse = float(np.sqrt(np.mean(errors ** 2)))

        # Correlation
        if len(measured) > 1:
            correlation = float(np.corrcoef(measured, ground_truth)[0, 1])
        else:
            correlation = np.nan

        # Bias (systematic error)
        bias = float(np.mean(errors))

        # Percentile differences
        p50_measured = np.percentile(measured, 50)
        p50_truth = np.percentile(ground_truth, 50)
        p50_diff = float(abs(p50_measured - p50_truth))

        p90_measured = np.percentile(measured, 90)
        p90_truth = np.percentile(ground_truth, 90)
        p90_diff = float(abs(p90_measured - p90_truth))

        return {
            'mae': mae,
            'rmse': rmse,
            'correlation': correlation,
            'bias': bias,
            'p50_diff': p50_diff,
            'p90_diff': p90_diff,
            'n_samples': len(measured)
        }

    def check_validation_targets(self, metrics: Dict[str, float],
                                 angle_type: str = 'arm_elevation') -> Dict[str, bool]:
        """
        Check if validation metrics meet target thresholds.

        Args:
            metrics: Dictionary of validation metrics from calculate_validation_metrics
            angle_type: Type of angle ('arm_elevation' or 'trunk_inclination')

        Returns:
            Dictionary of boolean flags indicating if targets are met
        """
        targets = VALIDATION_THRESHOLDS['accuracy_targets']

        # Determine MAE target based on angle type
        if angle_type == 'arm_elevation':
            mae_target = targets['mae_arm_elevation']
        elif angle_type == 'trunk_inclination':
            mae_target = targets['mae_trunk_inclination']
        else:
            mae_target = 10.0  # Default

        return {
            'mae_acceptable': metrics.get('mae', float('inf')) <= mae_target,
            'correlation_acceptable': metrics.get('correlation', 0.0) >= targets['correlation_min'],
            'bias_acceptable': abs(metrics.get('bias', float('inf'))) <= targets['bias_max'],
            'percentile_acceptable': (
                    metrics.get('p50_diff', float('inf')) <= targets['percentile_agreement'] and
                    metrics.get('p90_diff', float('inf')) <= targets['percentile_agreement']
            ),
            'all_targets_met': (
                    metrics.get('mae', float('inf')) <= mae_target and
                    metrics.get('correlation', 0.0) >= targets['correlation_min'] and
                    abs(metrics.get('bias', float('inf'))) <= targets['bias_max'] and
                    metrics.get('p50_diff', float('inf')) <= targets['percentile_agreement'] and
                    metrics.get('p90_diff', float('inf')) <= targets['percentile_agreement']
            )
        }


# ======================================================================
# CONVENIENCE FUNCTIONS
# ======================================================================

def create_biomechanics_calculator(config_path: str = DEFAULT_CONFIG_PATH) -> BiomechanicsCalculator:
    """Factory function to create a BiomechanicsCalculator instance."""
    return BiomechanicsCalculator(config_path)


def analyze_video_with_calibration(angle_df: pd.DataFrame,
                                   calibration_file: str,
                                   fps: float = 30.0,
                                   config_path: str = DEFAULT_CONFIG_PATH) -> Dict:
    """
    Convenience function to analyze angles with calibration.

    Args:
        angle_df: DataFrame of angles
        calibration_file: Path to calibration JSON file
        fps: Frames per second
        config_path: Path to config file

    Returns:
        Analysis results dictionary
    """
    calculator = BiomechanicsCalculator(config_path)
    calculator.load_calibration_from_file(calibration_file)

    # Apply calibration (subtract reference angles)
    # Note: This requires recalculating angles with calibration
    # which should be done at the landmark level before creating angle_df

    velocity_df = calculator.calculate_velocity_series(angle_df, fps)
    return calculator.analyze_angle_data(angle_df, velocity_df, fps)