"""
Biomechanical analysis module for AutoPostureCV.
Calculates joint angles, velocities, and movement characteristics from pose data.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union
import logging
from scipy import signal
from scipy.spatial.transform import Rotation
from .constants import (
    JOINT_INDICES, JOINT_PAIRS, THREE_POINT_JOINTS,
    TWO_POINT_JOINTS, REFERENCE_VECTORS
)
from .utils import setup_logging

logger = setup_logging()


class BiomechanicsCalculator:
    """
    Calculates biomechanical metrics from pose landmarks.

    This class handles:
    - Joint angle calculations (2-point and 3-point angles)
    - Angular velocity computation
    - Movement smoothness analysis
    - Posture classification
    """

    def __init__(self, config: Dict):
        """
        Initialize the biomechanics calculator.

        Args:
            config: Configuration dictionary containing:
                - smoothing_window: int (default: 5)
                - filter_type: str (default: 'savgol')
                - calculate_velocity: bool (default: True)
                - fps: int (default: 30)
        """
        self.config = config
        self.smoothing_window = config.get('smoothing_window', 5)
        self.filter_type = config.get('filter_type', 'savgol')
        self.calculate_velocity = config.get('calculate_velocity', True)
        self.fps = config.get('fps', 30)

        # Validate filter type
        if self.filter_type not in ['savgol', 'moving_average', 'none']:
            logger.warning(f"Unknown filter type '{self.filter_type}'. Using 'savgol'.")
            self.filter_type = 'savgol'

    def calculate_angles_from_poses(self, poses_data: List[Dict]) -> pd.DataFrame:
        """
        Calculate all joint angles from pose landmarks.

        Args:
            poses_data: List of pose dictionaries, each containing:
                - 'landmarks': list of (x, y, z, visibility) tuples
                - 'timestamp': float (seconds)
                - 'frame_number': int

        Returns:
            DataFrame with columns for each joint angle and metadata
        """
        if not poses_data:
            logger.warning("No pose data provided")
            return pd.DataFrame()

        logger.info(f"Calculating angles for {len(poses_data)} frames")

        # Initialize results dictionary
        results = {
            'frame_number': [],
            'timestamp': []
        }

        # Add columns for each joint angle
        all_joints = list(JOINT_PAIRS.keys())
        for joint in all_joints:
            results[f'{joint}_angle'] = []

        # Process each frame
        for frame_data in poses_data:
            frame_number = frame_data.get('frame_number', 0)
            timestamp = frame_data.get('timestamp', 0.0)
            landmarks = frame_data.get('landmarks', [])

            results['frame_number'].append(frame_number)
            results['timestamp'].append(timestamp)

            # Calculate angles for this frame
            frame_angles = self._calculate_frame_angles(landmarks)

            # Add angles to results
            for joint in all_joints:
                angle_key = f'{joint}_angle'
                results[angle_key].append(frame_angles.get(joint, np.nan))

        # Create DataFrame
        angles_df = pd.DataFrame(results)

        # Calculate derived centers (shoulder_center, hip_center)
        angles_df = self._calculate_body_centers(angles_df)

        # Apply smoothing if configured
        if self.filter_type != 'none':
            angles_df = self._smooth_angles(angles_df)

        # Calculate velocities if enabled
        if self.calculate_velocity:
            angles_df = self._calculate_velocities(angles_df)

        logger.info(f"Successfully calculated angles for {len(angles_df)} frames")
        return angles_df

    def _calculate_frame_angles(self, landmarks: List) -> Dict[str, float]:
        """
        Calculate all joint angles for a single frame.

        Args:
            landmarks: List of landmark objects from MediaPipe
                      Each landmark has x, y, z, visibility attributes

        Returns:
            Dictionary mapping joint names to angles in degrees
        """
        angles = {}

        if not landmarks or len(landmarks) < 33:
            logger.debug(f"Insufficient landmarks: {len(landmarks) if landmarks else 0}")
            return angles

        # Create a dictionary mapping landmark names to coordinates
        coords = {}
        visible_count = 0

        for name, idx in JOINT_INDICES.items():
            if idx < len(landmarks):
                landmark = landmarks[idx]

                try:
                    # Handle MediaPipe landmark objects (have x, y, z, visibility attributes)
                    if hasattr(landmark, 'visibility'):
                        # MediaPipe Python API uses 'visibility' attribute
                        visibility = getattr(landmark, 'visibility', 0)
                        if visibility > 0.5:  # visibility threshold
                            coords[name] = np.array([landmark.x, landmark.y, landmark.z])
                            visible_count += 1

                    # Handle dictionary format
                    elif isinstance(landmark, dict):
                        visibility = landmark.get('visibility', 1.0)
                        if visibility > 0.5:
                            coords[name] = np.array([
                                landmark.get('x', 0),
                                landmark.get('y', 0),
                                landmark.get('z', 0)
                            ])
                            visible_count += 1

                    # Handle tuple/list format (x, y, z, visibility)
                    elif isinstance(landmark, (tuple, list)) and len(landmark) >= 4:
                        if landmark[3] > 0.5:  # visibility threshold
                            coords[name] = np.array(landmark[:3])
                            visible_count += 1

                    # Handle simple coordinate objects without visibility (assume visible)
                    elif hasattr(landmark, 'x') and hasattr(landmark, 'y'):
                        z = getattr(landmark, 'z', 0)
                        coords[name] = np.array([landmark.x, landmark.y, z])
                        visible_count += 1

                except (AttributeError, IndexError, TypeError, KeyError) as e:
                    logger.debug(f"Error processing landmark {name}: {e}")
                    continue

        logger.debug(f"Detected {visible_count} visible landmarks")

        if visible_count < 10:  # Not enough landmarks detected
            logger.warning(f"Only {visible_count} landmarks detected with good visibility")
            return angles

        # Calculate 3-point angles (joint flexion/extension)
        for joint in THREE_POINT_JOINTS:
            if joint in JOINT_PAIRS:
                points = JOINT_PAIRS[joint]
                if len(points) == 3:
                    p1_name, p2_name, p3_name = points

                    if (p1_name in coords and p2_name in coords and p3_name in coords):
                        p1 = coords[p1_name]
                        p2 = coords[p2_name]
                        p3 = coords[p3_name]

                        angle = self._calculate_3point_angle(p1, p2, p3)
                        if not np.isnan(angle):
                            angles[joint] = angle

        # Calculate 2-point angles (relative to reference)
        for joint in TWO_POINT_JOINTS:
            if joint in JOINT_PAIRS:
                points = JOINT_PAIRS[joint]
                if len(points) == 2:
                    start_name, end_name = points

                    if start_name in coords and end_name in coords:
                        start = coords[start_name]
                        end = coords[end_name]

                        vector = end - start
                        reference = REFERENCE_VECTORS.get(joint, (0, 1, 0))

                        angle = self._calculate_2point_angle(vector, reference)
                        if not np.isnan(angle):
                            angles[joint] = angle

        # Special calculations for derived angles
        if 'left_shoulder' in coords and 'left_elbow' in coords and 'left_wrist' in coords:
            # Left elbow angle
            angles['left_elbow'] = self._calculate_3point_angle(
                coords['left_shoulder'], coords['left_elbow'], coords['left_wrist']
            )

            # Left shoulder abduction (using hip as reference)
            if 'left_hip' in coords:
                angles['left_shoulder_abduction'] = self._calculate_3point_angle(
                    coords['left_hip'], coords['left_shoulder'], coords['left_elbow']
                )

        if 'right_shoulder' in coords and 'right_elbow' in coords and 'right_wrist' in coords:
            # Right elbow angle
            angles['right_elbow'] = self._calculate_3point_angle(
                coords['right_shoulder'], coords['right_elbow'], coords['right_wrist']
            )

            # Right shoulder abduction (using hip as reference)
            if 'right_hip' in coords:
                angles['right_shoulder_abduction'] = self._calculate_3point_angle(
                    coords['right_hip'], coords['right_shoulder'], coords['right_elbow']
                )

        if 'left_hip' in coords and 'left_knee' in coords and 'left_ankle' in coords:
            angles['left_knee'] = self._calculate_3point_angle(
                coords['left_hip'], coords['left_knee'], coords['left_ankle']
            )

            angles['left_hip'] = self._calculate_3point_angle(
                coords['left_shoulder'] if 'left_shoulder' in coords else coords['left_hip'],
                coords['left_hip'],
                coords['left_knee']
            )

        if 'right_hip' in coords and 'right_knee' in coords and 'right_ankle' in coords:
            angles['right_knee'] = self._calculate_3point_angle(
                coords['right_hip'], coords['right_knee'], coords['right_ankle']
            )

            angles['right_hip'] = self._calculate_3point_angle(
                coords['right_shoulder'] if 'right_shoulder' in coords else coords['right_hip'],
                coords['right_hip'],
                coords['right_knee']
            )

        # Calculate neck angle
        if 'nose' in coords and 'left_shoulder' in coords and 'right_shoulder' in coords:
            shoulder_center = (coords['left_shoulder'] + coords['right_shoulder']) / 2
            vector = coords['nose'] - shoulder_center
            angles['neck'] = self._calculate_2point_angle(vector, (0, 1, 0))

        # Calculate trunk angle
        if 'left_hip' in coords and 'right_hip' in coords and 'left_shoulder' in coords and 'right_shoulder' in coords:
            hip_center = (coords['left_hip'] + coords['right_hip']) / 2
            shoulder_center = (coords['left_shoulder'] + coords['right_shoulder']) / 2
            vector = shoulder_center - hip_center
            angles['trunk'] = self._calculate_2point_angle(vector, (0, 1, 0))

        # Calculate upper arms (average shoulder abduction)
        if 'left_shoulder_abduction' in angles and 'right_shoulder_abduction' in angles:
            angles['upper_arms'] = (angles['left_shoulder_abduction'] + angles['right_shoulder_abduction']) / 2
        elif 'left_shoulder_abduction' in angles:
            angles['upper_arms'] = angles['left_shoulder_abduction']
        elif 'right_shoulder_abduction' in angles:
            angles['upper_arms'] = angles['right_shoulder_abduction']

        logger.debug(f"Calculated {len(angles)} angles for frame")
        return angles

    def _calculate_3point_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """
        Calculate angle between vectors p1-p2 and p3-p2.

        Args:
            p1: First point
            p2: Vertex point
            p3: Third point

        Returns:
            Angle in degrees (0-180)
        """
        v1 = p1 - p2
        v2 = p3 - p2

        # Handle zero vectors
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)

        if norm_v1 < 1e-6 or norm_v2 < 1e-6:
            return np.nan

        # Normalize
        v1_norm = v1 / norm_v1
        v2_norm = v2 / norm_v2

        # Calculate angle
        dot_product = np.clip(np.dot(v1_norm, v2_norm), -1.0, 1.0)
        angle_rad = np.arccos(dot_product)
        angle_deg = np.degrees(angle_rad)

        return float(angle_deg)

    def _calculate_2point_angle(self, vector: np.ndarray, reference: Tuple) -> float:
        """
        Calculate angle between a vector and a reference direction.

        Args:
            vector: The vector to measure
            reference: Reference direction (x, y, z)

        Returns:
            Angle in degrees (0-180)
        """
        ref_array = np.array(reference)

        # Normalize
        norm_vector = np.linalg.norm(vector)
        norm_ref = np.linalg.norm(ref_array)

        if norm_vector < 1e-6 or norm_ref < 1e-6:
            return np.nan

        vector_norm = vector / norm_vector
        ref_norm = ref_array / norm_ref

        # Calculate angle
        dot_product = np.clip(np.dot(vector_norm, ref_norm), -1.0, 1.0)
        angle_rad = np.arccos(dot_product)
        angle_deg = np.degrees(angle_rad)

        return float(angle_deg)

    def _calculate_body_centers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate body center points from joint angles.

        Args:
            df: DataFrame with joint angles

        Returns:
            DataFrame with added center columns
        """
        # Make a copy to avoid SettingWithCopyWarning
        df = df.copy()

        # Calculate shoulder center (average of left and right shoulder angles if available)
        shoulder_cols = []
        if 'left_shoulder_abduction_angle' in df.columns:
            shoulder_cols.append('left_shoulder_abduction_angle')
        if 'right_shoulder_abduction_angle' in df.columns:
            shoulder_cols.append('right_shoulder_abduction_angle')

        if shoulder_cols:
            df['shoulder_center_angle'] = df[shoulder_cols].mean(axis=1)

        # Calculate hip center (average of left and right hip angles if available)
        hip_cols = []
        if 'left_hip_angle' in df.columns:
            hip_cols.append('left_hip_angle')
        if 'right_hip_angle' in df.columns:
            hip_cols.append('right_hip_angle')

        if hip_cols:
            df['hip_center_angle'] = df[hip_cols].mean(axis=1)

        return df

    def _smooth_angles(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply temporal smoothing to angle time series.

        Args:
            df: DataFrame with angle columns

        Returns:
            Smoothed DataFrame
        """
        if self.smoothing_window < 3:
            return df

        df = df.copy()
        angle_columns = [col for col in df.columns if col.endswith('_angle')]

        for col in angle_columns:
            series = df[col].values
            valid_mask = ~np.isnan(series)

            if np.sum(valid_mask) < self.smoothing_window:
                continue

            # Extract valid data
            valid_indices = np.where(valid_mask)[0]
            valid_data = series[valid_mask]

            try:
                if self.filter_type == 'savgol':
                    # Savitzky-Golay filter
                    window_length = min(self.smoothing_window, len(valid_data))
                    if window_length % 2 == 0:
                        window_length += 1  # Must be odd

                    if window_length >= 5:
                        smoothed = signal.savgol_filter(valid_data, window_length, 2)
                        series[valid_indices] = smoothed

                elif self.filter_type == 'moving_average':
                    # Moving average filter
                    window = np.ones(self.smoothing_window) / self.smoothing_window
                    smoothed = np.convolve(valid_data, window, mode='same')
                    series[valid_indices] = smoothed

                df[col] = series

            except Exception as e:
                logger.debug(f"Could not smooth column {col}: {e}")
                continue

        return df

    def _calculate_velocities(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate angular velocities from angle time series.

        Args:
            df: DataFrame with angle columns and timestamps

        Returns:
            DataFrame with added velocity columns
        """
        df = df.copy()

        # Get time differences
        if 'timestamp' in df.columns:
            times = df['timestamp'].values
            dt = np.diff(times, prepend=times[0])
        else:
            # Assume constant frame rate
            dt = np.ones(len(df)) / self.fps

        angle_columns = [col for col in df.columns if col.endswith('_angle')]

        for col in angle_columns:
            velocity_col = col.replace('_angle', '_angle_velocity')
            angles = df[col].values

            # Calculate velocity (degrees per second)
            velocity = np.zeros_like(angles)
            velocity[1:] = np.diff(angles) / dt[1:]
            velocity[0] = velocity[1] if len(velocity) > 1 else 0

            # Apply simple smoothing to velocities
            if self.smoothing_window >= 3:
                valid_mask = ~np.isnan(velocity)
                if np.sum(valid_mask) > self.smoothing_window:
                    valid_indices = np.where(valid_mask)[0]
                    valid_vel = velocity[valid_mask]

                    # Moving average on velocity
                    window = np.ones(min(3, self.smoothing_window)) / min(3, self.smoothing_window)
                    smoothed = np.convolve(valid_vel, window, mode='same')
                    velocity[valid_indices] = smoothed

            df[velocity_col] = velocity

        return df

    def calculate_movement_characteristics(self, angles_df: pd.DataFrame) -> Dict:
        """
        Calculate movement characteristics for each joint.

        Args:
            angles_df: DataFrame with angle time series

        Returns:
            Dictionary with movement metrics per joint
        """
        characteristics = {}

        angle_columns = [col for col in angles_df.columns if col.endswith('_angle')]

        for col in angle_columns:
            joint = col.replace('_angle', '')
            angles = angles_df[col].dropna().values
            velocity_col = f'{joint}_angle_velocity'

            if len(angles) == 0:
                continue

            joint_char = {
                'mean_angle': float(np.mean(angles)),
                'std_angle': float(np.std(angles)),
                'min_angle': float(np.min(angles)),
                'max_angle': float(np.max(angles)),
                'angular_range': float(np.max(angles) - np.min(angles)),
                'angle_variability': float(np.percentile(angles, 75) - np.percentile(angles, 25))
            }

            # Add velocity metrics if available
            if velocity_col in angles_df.columns:
                velocities = angles_df[velocity_col].dropna().values
                abs_velocities = np.abs(velocities)

                if len(velocities) > 0:
                    joint_char.update({
                        'mean_velocity': float(np.mean(abs_velocities)),
                        'max_velocity': float(np.max(abs_velocities)),
                        'velocity_variability': float(np.std(abs_velocities)),
                        'movement_smoothness': self._calculate_smoothness(angles)
                    })

            characteristics[joint] = joint_char

        return characteristics

    def _calculate_smoothness(self, signal: np.ndarray) -> float:
        """
        Calculate movement smoothness (lower is smoother).

        Args:
            signal: Time series signal

        Returns:
            Smoothness metric (dimensionless)
        """
        if len(signal) < 3:
            return 0.0

        # Calculate jerk (derivative of acceleration)
        velocity = np.diff(signal)
        acceleration = np.diff(velocity)
        if len(acceleration) < 2:
            return 0.0

        jerk = np.diff(acceleration)

        # Normalized jerk squared
        signal_range = np.max(signal) - np.min(signal)
        if signal_range < 1e-6:
            return 0.0

        duration = len(signal)
        normalized_jerk = np.mean(jerk ** 2) * (duration ** 3) / (signal_range ** 2)

        return float(normalized_jerk)

    def detect_static_postures(self, angles_df: pd.DataFrame,
                               velocity_threshold: float = 5.0,
                               min_duration: float = 2.0) -> pd.DataFrame:
        """
        Detect periods of static posture (low movement).

        Args:
            angles_df: DataFrame with angle time series
            velocity_threshold: Maximum velocity for static posture (deg/s)
            min_duration: Minimum duration for static period (seconds)

        Returns:
            DataFrame with static posture flags
        """
        df = angles_df.copy()

        # Get all velocity columns
        velocity_cols = [col for col in df.columns if col.endswith('_angle_velocity')]

        if not velocity_cols:
            logger.warning("No velocity data available for static detection")
            df['is_static'] = False
            return df

        # Calculate maximum absolute velocity across all joints
        max_velocity = np.zeros(len(df))
        for col in velocity_cols:
            velocities = np.abs(df[col].values)
            max_velocity = np.maximum(max_velocity, np.nan_to_num(velocities, nan=0.0))

        # Detect static frames
        df['is_static_frame'] = max_velocity < velocity_threshold

        # Find continuous static periods
        df['static_period_id'] = (df['is_static_frame'] != df['is_static_frame'].shift()).cumsum()

        # Calculate duration for each period
        if 'timestamp' in df.columns:
            period_durations = df.groupby('static_period_id')['timestamp'].agg(lambda x: x.max() - x.min())
            df['static_period_duration'] = df['static_period_id'].map(period_durations)
        else:
            # Estimate duration from frame count
            frames_per_period = df.groupby('static_period_id').size()
            df['static_period_duration'] = df['static_period_id'].map(frames_per_period) / self.fps

        # Mark as static only if duration meets minimum
        df['is_static'] = (df['is_static_frame'] &
                           (df['static_period_duration'] >= min_duration))

        return df