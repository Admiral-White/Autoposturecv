import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from scipy import signal, interpolate
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import euclidean
from .utils import setup_logging, angular_velocity, calculate_percentiles, time_proportion
from .constants import JOINT_INDICES, JOINT_PAIRS
import warnings

warnings.filterwarnings('ignore')

logger = setup_logging()


class JointAngleCalculator:
    """Calculate joint angles from 3D landmarks"""

    def __init__(self, config: Dict):
        self.config = config
        self.smoothing_window = config.get('smoothing_window', 5)

    def calculate_all_angles(self, landmarks_3d: Dict, frame_idx: int) -> Dict:
        """Calculate all biomechanically relevant angles"""
        angles = {
            'frame_idx': frame_idx,
            'timestamp': frame_idx / self.config.get('fps', 30)
        }

        # Calculate center points
        centers = self.calculate_centers(landmarks_3d)

        # Neck angles
        angles.update(self.calculate_neck_angles(landmarks_3d, centers))

        # Trunk angles
        angles.update(self.calculate_trunk_angles(centers))

        # Upper arm angles
        angles.update(self.calculate_arm_angles(landmarks_3d, centers))

        # Shoulder angles
        angles.update(self.calculate_shoulder_angles(landmarks_3d, centers))

        # Leg angles
        angles.update(self.calculate_leg_angles(landmarks_3d))

        return angles

    def calculate_centers(self, landmarks_3d: Dict) -> Dict[str, np.ndarray]:
        """Calculate center points for body segments"""
        centers = {}

        # Shoulder center
        left_shoulder = self.get_landmark_3d(landmarks_3d, 'left_shoulder')
        right_shoulder = self.get_landmark_3d(landmarks_3d, 'right_shoulder')
        if left_shoulder is not None and right_shoulder is not None:
            centers['shoulder_center'] = (left_shoulder + right_shoulder) / 2

        # Hip center
        left_hip = self.get_landmark_3d(landmarks_3d, 'left_hip')
        right_hip = self.get_landmark_3d(landmarks_3d, 'right_hip')
        if left_hip is not None and right_hip is not None:
            centers['hip_center'] = (left_hip + right_hip) / 2

        # Neck base (between shoulders)
        centers['neck_base'] = centers.get('shoulder_center', np.zeros(3))

        return centers

    def calculate_neck_angles(self, landmarks_3d: Dict, centers: Dict) -> Dict:
        """Calculate neck flexion, extension, and lateral bending"""
        angles = {}

        nose = self.get_landmark_3d(landmarks_3d, 'nose')
        shoulder_center = centers.get('shoulder_center')

        if nose is not None and shoulder_center is not None:
            # Neck vector
            neck_vector = nose - shoulder_center

            # Calculate angles relative to vertical
            angles['neck_flexion'] = self.angle_with_vertical(neck_vector, plane='sagittal')
            angles['neck_lateral'] = self.angle_with_vertical(neck_vector, plane='frontal')
            angles['neck_angle'] = self.angle_with_vertical(neck_vector, plane='3d')

            # Calculate neck rotation (simplified)
            left_ear = self.get_landmark_3d(landmarks_3d, 'left_ear')
            right_ear = self.get_landmark_3d(landmarks_3d, 'right_ear')

            if left_ear is not None and right_ear is not None:
                ear_vector = right_ear - left_ear
                angles['neck_rotation'] = self.angle_with_horizontal(ear_vector, reference_axis='x')

        return angles

    def calculate_trunk_angles(self, centers: Dict) -> Dict:
        """Calculate trunk angles in sagittal, frontal, and transverse planes"""
        angles = {}

        shoulder_center = centers.get('shoulder_center')
        hip_center = centers.get('hip_center')

        if shoulder_center is not None and hip_center is not None:
            # Trunk vector
            trunk_vector = shoulder_center - hip_center

            # Calculate angles
            angles['trunk_flexion'] = self.angle_with_vertical(trunk_vector, plane='sagittal')
            angles['trunk_lateral'] = self.angle_with_vertical(trunk_vector, plane='frontal')
            angles['trunk_rotation'] = self.angle_with_horizontal(trunk_vector, reference_axis='z')
            angles['trunk_angle'] = self.angle_with_vertical(trunk_vector, plane='3d')

        return angles

    def calculate_arm_angles(self, landmarks_3d: Dict, centers: Dict) -> Dict:
        """Calculate upper arm angles relative to trunk"""
        angles = {}

        shoulder_center = centers.get('shoulder_center')

        # Left arm
        left_shoulder = self.get_landmark_3d(landmarks_3d, 'left_shoulder')
        left_elbow = self.get_landmark_3d(landmarks_3d, 'left_elbow')

        if left_shoulder is not None and left_elbow is not None and shoulder_center is not None:
            left_arm_vector = left_elbow - left_shoulder
            trunk_vector = shoulder_center - centers.get('hip_center', np.zeros(3))

            angles['left_arm_flexion'] = self.angle_between_planes(
                left_arm_vector, trunk_vector, reference_plane='sagittal'
            )
            angles['left_arm_abduction'] = self.angle_between_planes(
                left_arm_vector, trunk_vector, reference_plane='frontal'
            )
            angles['left_arm_angle'] = self.angle_between_vectors(left_arm_vector, trunk_vector)

        # Right arm
        right_shoulder = self.get_landmark_3d(landmarks_3d, 'right_shoulder')
        right_elbow = self.get_landmark_3d(landmarks_3d, 'right_elbow')

        if right_shoulder is not None and right_elbow is not None and shoulder_center is not None:
            right_arm_vector = right_elbow - right_shoulder
            trunk_vector = shoulder_center - centers.get('hip_center', np.zeros(3))

            angles['right_arm_flexion'] = self.angle_between_planes(
                right_arm_vector, trunk_vector, reference_plane='sagittal'
            )
            angles['right_arm_abduction'] = self.angle_between_planes(
                right_arm_vector, trunk_vector, reference_plane='frontal'
            )
            angles['right_arm_angle'] = self.angle_between_vectors(right_arm_vector, trunk_vector)

        # Combined upper arms angle (worst case)
        angles['upper_arms_angle'] = max(
            angles.get('left_arm_angle', 0),
            angles.get('right_arm_angle', 0)
        )

        return angles

    def calculate_shoulder_angles(self, landmarks_3d: Dict, centers: Dict) -> Dict:
        """Calculate shoulder elevation and protraction"""
        angles = {}

        # Shoulder elevation (vertical displacement)
        left_shoulder = self.get_landmark_3d(landmarks_3d, 'left_shoulder')
        right_shoulder = self.get_landmark_3d(landmarks_3d, 'right_shoulder')
        hip_center = centers.get('hip_center')

        if left_shoulder is not None and hip_center is not None:
            left_shoulder_height = left_shoulder[2] - hip_center[2]
            angles['left_shoulder_elevation'] = left_shoulder_height

        if right_shoulder is not None and hip_center is not None:
            right_shoulder_height = right_shoulder[2] - hip_center[2]
            angles['right_shoulder_elevation'] = right_shoulder_height

        return angles

    def calculate_leg_angles(self, landmarks_3d: Dict) -> Dict:
        """Calculate leg angles for posture stability"""
        angles = {}

        # Knee angles
        left_hip = self.get_landmark_3d(landmarks_3d, 'left_hip')
        left_knee = self.get_landmark_3d(landmarks_3d, 'left_knee')
        left_ankle = self.get_landmark_3d(landmarks_3d, 'left_ankle')

        if left_hip is not None and left_knee is not None and left_ankle is not None:
            thigh_vector = left_knee - left_hip
            shank_vector = left_ankle - left_knee
            angles['left_knee_angle'] = self.angle_between_vectors(thigh_vector, shank_vector)

        right_hip = self.get_landmark_3d(landmarks_3d, 'right_hip')
        right_knee = self.get_landmark_3d(landmarks_3d, 'right_knee')
        right_ankle = self.get_landmark_3d(landmarks_3d, 'right_ankle')

        if right_hip is not None and right_knee is not None and right_ankle is not None:
            thigh_vector = right_knee - right_hip
            shank_vector = right_ankle - right_knee
            angles['right_knee_angle'] = self.angle_between_vectors(thigh_vector, shank_vector)

        return angles

    def angle_with_vertical(self, vector: np.ndarray, plane: str = '3d') -> float:
        """Calculate angle between vector and vertical axis"""
        vertical = np.array([0, 0, 1])

        if plane == 'sagittal':
            # Project to XZ plane (forward/backward)
            v_proj = np.array([vector[0], 0, vector[2]])
        elif plane == 'frontal':
            # Project to YZ plane (side bending)
            v_proj = np.array([0, vector[1], vector[2]])
        else:
            # Full 3D vector
            v_proj = vector

        if np.linalg.norm(v_proj) < 1e-10 or np.linalg.norm(vertical) < 1e-10:
            return 0.0

        dot_product = np.dot(v_proj, vertical)
        magnitudes = np.linalg.norm(v_proj) * np.linalg.norm(vertical)
        angle_rad = np.arccos(np.clip(dot_product / magnitudes, -1.0, 1.0))

        return np.degrees(angle_rad)

    def angle_with_horizontal(self, vector: np.ndarray, reference_axis: str = 'x') -> float:
        """Calculate angle between vector and horizontal plane"""
        if reference_axis == 'x':
            horizontal = np.array([1, 0, 0])
        elif reference_axis == 'y':
            horizontal = np.array([0, 1, 0])
        else:
            horizontal = np.array([0, 0, 0])

        if np.linalg.norm(vector) < 1e-10 or np.linalg.norm(horizontal) < 1e-10:
            return 0.0

        dot_product = np.dot(vector, horizontal)
        magnitudes = np.linalg.norm(vector) * np.linalg.norm(horizontal)
        angle_rad = np.arccos(np.clip(dot_product / magnitudes, -1.0, 1.0))

        return np.degrees(angle_rad)

    def angle_between_vectors(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Calculate angle between two vectors in degrees"""
        if np.linalg.norm(v1) < 1e-10 or np.linalg.norm(v2) < 1e-10:
            return 0.0

        dot_product = np.dot(v1, v2)
        magnitudes = np.linalg.norm(v1) * np.linalg.norm(v2)
        angle_rad = np.arccos(np.clip(dot_product / magnitudes, -1.0, 1.0))

        return np.degrees(angle_rad)

    def angle_between_planes(self, v1: np.ndarray, v2: np.ndarray,
                             reference_plane: str = 'sagittal') -> float:
        """Calculate angle between vectors projected onto specified plane"""
        if reference_plane == 'sagittal':
            # Project to XZ plane
            v1_proj = np.array([v1[0], 0, v1[2]])
            v2_proj = np.array([v2[0], 0, v2[2]])
        elif reference_plane == 'frontal':
            # Project to YZ plane
            v1_proj = np.array([0, v1[1], v1[2]])
            v2_proj = np.array([0, v2[1], v2[2]])
        else:
            v1_proj = v1
            v2_proj = v2

        return self.angle_between_vectors(v1_proj, v2_proj)

    def get_landmark_3d(self, landmarks_3d: Dict, landmark_name: str) -> Optional[np.ndarray]:
        """Get 3D coordinates for specified landmark"""
        idx = JOINT_INDICES.get(landmark_name)
        if idx is not None and idx in landmarks_3d:
            lm = landmarks_3d[idx]
            return np.array([lm['x'], lm['y'], lm['z']])
        return None


class BiomechanicsCalculator:
    """Complete biomechanical analysis with percentiles and time proportions"""

    def __init__(self, config: Dict):
        self.config = config
        self.angle_calculator = JointAngleCalculator(config)
        self.percentile_levels = config.get('percentile_levels', [50, 90, 95])
        self.time_thresholds = config.get('time_thresholds', [20, 30, 45, 60])

    def calculate_angles_from_poses(self, poses_data: List[Dict]) -> pd.DataFrame:
        """Calculate joint angles from pose data"""
        angle_records = []

        for pose in poses_data:
            # Handle both 'landmarks' and 'landmarks_3d' keys
            landmarks = pose.get('landmarks_3d') or pose.get('landmarks')
            
            if landmarks:
                angles = self.angle_calculator.calculate_all_angles(
                    landmarks,
                    pose['frame_idx']
                )
                angle_records.append(angles)

        df = pd.DataFrame(angle_records)

        # Sort by frame index
        if not df.empty and 'frame_idx' in df.columns:
            df = df.sort_values('frame_idx').reset_index(drop=True)

        return df

    def calculate_velocities(self, angles_df: pd.DataFrame) -> pd.DataFrame:
        """Calculate angular velocities for all joint angles"""
        if angles_df.empty or 'timestamp' not in angles_df.columns:
            return angles_df

        # Get angle columns (excluding metadata)
        angle_columns = [col for col in angles_df.columns
                         if col not in ['frame_idx', 'timestamp']
                         and not col.endswith('_velocity')]

        # Calculate velocities
        velocities_df = angles_df.copy()
        timestamps = angles_df['timestamp'].values

        for angle_col in angle_columns:
            if angle_col in angles_df.columns:
                angles = angles_df[angle_col].values
                velocities = angular_velocity(angles, timestamps)
                velocities_df[f'{angle_col}_velocity'] = velocities

        return velocities_df

    def apply_smoothing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply smoothing to angle and velocity data"""
        if df.empty:
            return df

        window_size = self.config.get('smoothing_window', 5)
        if window_size % 2 == 0:
            window_size += 1  # Ensure odd window size

        smoothed_df = df.copy()

        # Identify numeric columns for smoothing
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        # Exclude frame_idx and timestamp from smoothing
        numeric_cols = [col for col in numeric_cols
                        if col not in ['frame_idx', 'timestamp']]

        for col in numeric_cols:
            if col in df.columns:
                try:
                    # Handle NaN values
                    data = df[col].ffill().bfill().values

                    if len(data) > window_size:
                        smoothed = signal.savgol_filter(
                            data,
                            window_length=window_size,
                            polyorder=2
                        )
                        smoothed_df[col] = smoothed
                except Exception as e:
                    logger.warning(f"Failed to smooth column {col}: {str(e)}")

        return smoothed_df

    def calculate_percentiles_analysis(self, df: pd.DataFrame) -> Dict:
        """Calculate percentile analysis for key angles and velocities"""
        analysis = {}

        # Key angles for percentile analysis
        key_angles = [
            'neck_angle', 'neck_flexion', 'neck_lateral',
            'trunk_angle', 'trunk_flexion', 'trunk_lateral',
            'upper_arms_angle', 'left_arm_angle', 'right_arm_angle'
        ]

        # Calculate percentiles for angles
        for angle_name in key_angles:
            if angle_name in df.columns:
                data = df[angle_name].dropna().values
                if len(data) > 0:
                    percentiles = calculate_percentiles(data, self.percentile_levels)
                    analysis[f'{angle_name}_percentiles'] = percentiles

        # Calculate percentiles for velocities
        for angle_name in key_angles:
            velocity_name = f'{angle_name}_velocity'
            if velocity_name in df.columns:
                data = np.abs(df[velocity_name].dropna().values)
                if len(data) > 0:
                    percentiles = calculate_percentiles(data, self.percentile_levels)
                    analysis[f'{angle_name}_velocity_percentiles'] = percentiles

        return analysis

    def calculate_time_proportions_analysis(self, df: pd.DataFrame) -> Dict:
        """Calculate time proportion analysis for key angles"""
        analysis = {}

        # Key angles for time proportion analysis
        key_angles = {
            'neck_angle': 'Neck Angle',
            'trunk_flexion': 'Trunk Flexion',
            'trunk_angle': 'Trunk Angle',
            'upper_arms_angle': 'Upper Arms Angle'
        }

        for angle_name, display_name in key_angles.items():
            if angle_name in df.columns:
                data = df[angle_name].values
                time_props = time_proportion(data, self.time_thresholds)
                analysis[angle_name] = {
                    'display_name': display_name,
                    'time_proportions': time_props
                }

        return analysis

    def calculate_movement_characteristics(self, df: pd.DataFrame) -> Dict:
        """Calculate movement speed characteristics"""
        movement_stats = {}

        # Key joints for movement analysis
        key_joints = ['neck', 'trunk', 'upper_arms']

        for joint in key_joints:
            angle_name = f'{joint}_angle'
            velocity_name = f'{joint}_angle_velocity'

            if velocity_name in df.columns:
                velocities = df[velocity_name].dropna().values
                abs_velocities = np.abs(velocities)

                if len(abs_velocities) > 0:
                    movement_stats[joint] = {
                        'mean_speed': float(np.mean(abs_velocities)),
                        'max_speed': float(np.max(abs_velocities)),
                        'std_speed': float(np.std(abs_velocities)),
                        'p50_speed': float(np.percentile(abs_velocities, 50)),
                        'p90_speed': float(np.percentile(abs_velocities, 90)),
                        'p95_speed': float(np.percentile(abs_velocities, 95)),
                        'time_static': float(np.sum(abs_velocities < 5) / len(velocities)),
                        'time_slow': float(np.sum((abs_velocities >= 5) & (abs_velocities < 15)) / len(velocities)),
                        'time_fast': float(np.sum(abs_velocities >= 15) / len(velocities))
                    }

        return movement_stats

    def complete_analysis(self, poses_data: List[Dict]) -> Dict:
        """Perform complete biomechanical analysis"""
        logger.info("Starting complete biomechanical analysis")

        # Calculate angles
        angles_df = self.calculate_angles_from_poses(poses_data)
        if angles_df.empty:
            logger.warning("No angle data calculated")
            return {}

        # Apply smoothing
        angles_df = self.apply_smoothing(angles_df)

        # Calculate velocities
        angles_df = self.calculate_velocities(angles_df)

        # Perform analyses
        results = {
            'angle_data': angles_df.to_dict('records')[:100],  # Sample for JSON
            'percentiles': self.calculate_percentiles_analysis(angles_df),
            'time_proportions': self.calculate_time_proportions_analysis(angles_df),
            'movement_characteristics': self.calculate_movement_characteristics(angles_df),
            'summary_statistics': self.calculate_summary_statistics(angles_df)
        }

        logger.info("Biomechanical analysis completed")
        return results

    def calculate_summary_statistics(self, df: pd.DataFrame) -> Dict:
        """Calculate summary statistics for key metrics"""
        stats = {}

        key_metrics = [
            'neck_angle', 'trunk_flexion', 'trunk_angle', 'upper_arms_angle',
            'neck_angle_velocity', 'trunk_angle_velocity', 'upper_arms_angle_velocity'
        ]

        for metric in key_metrics:
            if metric in df.columns:
                data = df[metric].dropna().values
                if len(data) > 0:
                    stats[metric] = {
                        'mean': float(np.mean(data)),
                        'std': float(np.std(data)),
                        'min': float(np.min(data)),
                        'max': float(np.max(data)),
                        'median': float(np.median(data)),
                        'iqr': float(np.percentile(data, 75) - np.percentile(data, 25)),
                        'skewness': float(pd.Series(data).skew()),
                        'kurtosis': float(pd.Series(data).kurtosis())
                    }

        return stats