"""
Ergonomic assessment module for AutoPostureCV.
Implements RULA, REBA, and RAMP scoring systems for comprehensive posture analysis.

Version: 1.1.1
Last Updated: 2026-03-14
----------------------------------------------------------------------
CHANGES IN THIS VERSION (1.1.1):
- FIXED: Research analysis now receives velocity DataFrame
- FIXED: Velocity data properly flows to ResearchExposureAnalyzer
- FIXED: Action level flags now use actual velocity data
- All original functionality preserved unchanged
----------------------------------------------------------------------
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
import logging
from scipy import stats, integrate, ndimage
from .utils import setup_logging
from .constants import (
    ANGLE_THRESHOLDS, VELOCITY_THRESHOLDS,
    RULA_SCORING, REBA_SCORING,
    RAMP_THRESHOLDS, RAMP_RISK_MATRIX,
    TIME_PROPORTION_THRESHOLDS, PERCENTILE_LEVELS,
    # NEW: Import research-aligned thresholds
    ARM_ELEVATION_THRESHOLDS, TRUNK_FLEXION_THRESHOLDS,
    ARM_NEUTRAL_MAX, TRUNK_NEUTRAL_MAX,
    VELOCITY_LOW_MAX, VELOCITY_HIGH_MIN, VELOCITY_ACTION_MEDIAN,
    ACTION_LEVELS
)

logger = setup_logging()


# ======================================================================
# NEW: Research Exposure Analyzer (HIPE Study Compliance)
# ======================================================================

class ResearchExposureAnalyzer:
    """
    Research-aligned exposure analysis for HIPE study compliance.

    This class provides metrics specifically aligned with the HIPE manuscript
    and Wergonics logic, enabling comparison with IMU-based studies.

    Metrics provided:
    - Time spent above arm elevation thresholds (30°, 60°, 90°)
    - Time spent above trunk flexion thresholds (30°, 45°, 60°, 90°)
    - 10th, 50th, and 90th percentiles of angle distributions
    - Low velocity time (<2.5 °/s) and high velocity time (>45 °/s)
    - Neutral recovery frequency (>3s periods in neutral posture)
    - Action level exceedance flags from literature
    """

    def __init__(self, config: Dict):
        """
        Initialize the research exposure analyzer.

        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.logger = logging.getLogger('research_exposure')

        # Load research thresholds from constants
        self.arm_elevation_thresholds = ARM_ELEVATION_THRESHOLDS
        self.trunk_flexion_thresholds = TRUNK_FLEXION_THRESHOLDS
        self.arm_neutral_max = ARM_NEUTRAL_MAX
        self.trunk_neutral_max = TRUNK_NEUTRAL_MAX
        self.velocity_low_max = VELOCITY_LOW_MAX
        self.velocity_high_min = VELOCITY_HIGH_MIN
        self.velocity_action_median = VELOCITY_ACTION_MEDIAN
        self.action_levels = ACTION_LEVELS

        # Get FPS from config
        self.fps = config.get('system', {}).get('fps', 30)

        self.logger.info("ResearchExposureAnalyzer initialized")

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

    def calculate_time_in_bins(self, angle_series: pd.Series,
                               thresholds: List[float]) -> Dict[str, float]:
        """
        Calculate percentage of time in discrete angle bins (sums to 100%).

        This provides a complementary view to cumulative thresholds by showing
        the exact time distribution across angle ranges.

        Args:
            angle_series: Series of angle values
            thresholds: List of threshold angles in degrees (must be sorted)

        Returns:
            Dictionary mapping bin ranges to percentage of time in that bin.
            Keys are formatted as "0-20", "20-30", "30-45", etc.
            Values sum to 100%.
        """
        if angle_series.empty or len(angle_series) == 0:
            return {}

        total_samples = len(angle_series)
        results = {}

        # Sort thresholds to ensure proper binning
        sorted_thresholds = sorted(thresholds)

        # Create bins: [0, thresh1), [thresh1, thresh2), ..., [threshN, inf)
        for i in range(len(sorted_thresholds)):
            if i == 0:
                # First bin: 0 to first threshold
                lower = 0
                upper = sorted_thresholds[i]
                count = ((angle_series >= lower) & (angle_series < upper)).sum()
                bin_key = f"0-{int(upper)}"
            else:
                # Middle bins: threshold[i-1] to threshold[i]
                lower = sorted_thresholds[i - 1]
                upper = sorted_thresholds[i]
                count = ((angle_series >= lower) & (angle_series < upper)).sum()
                bin_key = f"{int(lower)}-{int(upper)}"

            percentage = (count / total_samples) * 100.0
            results[bin_key] = round(percentage, 2)

        # Last bin: last threshold to infinity
        lower = sorted_thresholds[-1]
        count = (angle_series >= lower).sum()
        bin_key = f"{int(lower)}+"
        percentage = (count / total_samples) * 100.0
        results[bin_key] = round(percentage, 2)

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
            percentiles = [10, 50, 90]  # Research standard

        if angle_series.empty:
            return {p: 0.0 for p in percentiles}

        results = {}
        for p in percentiles:
            results[p] = float(np.percentile(angle_series.dropna(), p))

        return results

    def calculate_velocity_categories(self, velocity_series: pd.Series) -> Dict[str, float]:
        """
        Calculate percentage of time in low, medium, and high velocity categories.

        Args:
            velocity_series: Series of angular velocities

        Returns:
            Dictionary with keys:
            - 'low': percentage of time below low_max
            - 'medium': percentage between low_max and high_min
            - 'high': percentage above high_min
        """
        if velocity_series.empty:
            return {'low': 0.0, 'medium': 0.0, 'high': 0.0}

        total = len(velocity_series)
        abs_velocity = velocity_series.abs()  # Use absolute velocity

        low = (abs_velocity < self.velocity_low_max).sum()
        high = (abs_velocity > self.velocity_high_min).sum()
        medium = total - low - high

        return {
            'low': (low / total) * 100.0,
            'medium': (medium / total) * 100.0,
            'high': (high / total) * 100.0
        }

    def calculate_neutral_recovery_frequency(self, angle_series: pd.Series,
                                            neutral_max: float,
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
            fps: Frames per second (optional, uses self.fps if not provided)

        Returns:
            Dictionary with:
            - 'frequency_per_minute': Number of recovery periods per minute
            - 'total_recovery_time': Total time spent in recovery (seconds)
            - 'avg_recovery_duration': Average duration of recovery periods (seconds)
            - 'num_recovery_periods': Number of recovery periods detected
        """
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

        # Find transitions (add 0 at boundaries to detect start/end)
        diff = np.diff(np.concatenate([[0], is_neutral.values, [0]]))
        starts = np.where(diff == 1)[0]
        ends = np.where(diff == -1)[0]

        # Calculate durations
        min_duration_frames = int(min_duration_seconds * self.fps)
        recovery_periods = []

        for start, end in zip(starts, ends):
            duration_frames = end - start
            if duration_frames >= min_duration_frames:
                recovery_periods.append(duration_frames / self.fps)  # Convert to seconds

        total_minutes = len(angle_series) / self.fps / 60.0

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
            metrics: Dictionary of calculated metrics containing:
                - 'arm_time_above_30': Percentage time with arm >30°
                - 'arm_time_above_60': Percentage time with arm >60°
                - 'arm_median_velocity': Median arm velocity (°/s)
                - 'trunk_time_above_45': Percentage time with trunk >45°

        Returns:
            Dictionary of boolean flags indicating exceedances
        """
        flags = {}

        # Arm >30° time (action level: >50% of workday)
        if 'arm_time_above_30' in metrics:
            flags['arm_30_exceeded'] = bool(metrics['arm_time_above_30'] > self.action_levels['arm_30_exceed'])

        # Arm >60° time (action level: >10% of workday)
        if 'arm_time_above_60' in metrics:
            flags['arm_60_exceeded'] = bool(metrics['arm_time_above_60'] > self.action_levels['arm_60_exceed'])

        # Arm median velocity (action level: >30 °/s, converted from 60 °/s)
        if 'arm_median_velocity' in metrics:
            flags['arm_velocity_exceeded'] = bool(metrics['arm_median_velocity'] > self.action_levels['arm_median_velocity_exceed'])

        # Trunk >45° time (action level: >12.5% of workday, equivalent to 1 hour)
        if 'trunk_time_above_45' in metrics:
            flags['trunk_45_exceeded'] = bool(metrics['trunk_time_above_45'] > self.action_levels['trunk_45_exceed'])

        return flags

    def analyze_joint_exposure(self, angles_df: pd.DataFrame,
                               velocity_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """
        Perform comprehensive research-aligned exposure analysis.

        Args:
            angles_df: DataFrame with angle time series
            velocity_df: DataFrame with velocity time series (optional)

        Returns:
            Dictionary with research metrics for all joints
        """
        # results = {
        #     'arm_elevation': {},
        #     'trunk_flexion': {},
        #     'velocity_metrics': {},
        #     'recovery_metrics': {},
        #     'action_level_flags': {},
        #     'summary': {}
        # }
        #
        # # Define joint groups
        # arm_joints = ['upper_arms', 'left_elbow', 'right_elbow',
        #               'left_shoulder', 'right_shoulder']
        # trunk_joints = ['trunk']
        #
        # # Process each joint
        # for joint in angles_df.columns:
        #     if not joint.endswith('_angle'):
        #         continue
        #
        #     joint_name = joint.replace('_angle', '')
        #     angle_series = angles_df[joint].dropna()
        #
        #     if len(angle_series) == 0:
        #         continue
        #
        #     # Determine which thresholds to use
        #     if joint_name in arm_joints or 'shoulder' in joint_name or 'arm' in joint_name:
        #         thresholds = self.arm_elevation_thresholds
        #         neutral_max = self.arm_neutral_max
        #         target_dict = 'arm_elevation'
        #     elif joint_name in trunk_joints:
        #         thresholds = self.trunk_flexion_thresholds
        #         neutral_max = self.trunk_neutral_max
        #         target_dict = 'trunk_flexion'
        #     else:
        #         # Skip other joints for research metrics
        #         continue
        #
        #     # Calculate time above thresholds
        #     time_above = self.calculate_time_above_thresholds(angle_series, thresholds)
        #     results[target_dict][joint_name] = time_above
        #
        #     # Calculate percentiles
        #     percentiles = self.calculate_angle_percentiles(angle_series, [10, 50, 90])
        #     results.setdefault('percentiles', {})[joint_name] = percentiles
        #
        #     # Calculate recovery metrics
        #     recovery = self.calculate_neutral_recovery_frequency(
        #         angle_series, neutral_max, min_duration_seconds=3.0
        #     )
        #     results['recovery_metrics'][joint_name] = recovery
        #
        #     # Calculate velocity metrics if available
        #     if velocity_df is not None:
        #         # Try different velocity column naming conventions
        #         vel_col_candidates = [
        #             f'{joint_name}_angle_velocity',
        #             f'{joint}_velocity',
        #             f'{joint_name}_velocity'
        #         ]
        #
        #         vel_series = None
        #         for vel_col in vel_col_candidates:
        #             if vel_col in velocity_df.columns:
        #                 vel_series = velocity_df[vel_col].dropna()
        #                 break
        #
        #         if vel_series is not None and len(vel_series) > 0:
        #             vel_categories = self.calculate_velocity_categories(vel_series)
        #             results['velocity_metrics'][joint_name] = vel_categories
        #
        #             # Store median velocity for action level checking
        #             median_vel = float(np.percentile(vel_series.abs(), 50))
        #             results.setdefault('median_velocities', {})[joint_name] = median_vel

        """
                Perform comprehensive research-aligned exposure analysis.
                """
        results = {
            'arm_elevation': {}, 'trunk_flexion': {}, 'velocity_metrics': {},
            'recovery_metrics': {}, 'action_level_flags': {}, 'summary': {}
        }

        arm_joints = ['upper_arms', 'left_elbow', 'right_elbow', 'left_shoulder', 'right_shoulder']
        trunk_joints = ['trunk']
        neck_joints = ['neck']
        
        # Joints to track velocity for (arm, trunk, and neck)
        velocity_tracked_joints = arm_joints + trunk_joints + neck_joints
        
        self.logger.info(f"Velocity tracked joints: {velocity_tracked_joints}")
        self.logger.info(f"Angle columns in DataFrame: {[col for col in angles_df.columns if col.endswith('_angle')]}")

        # Determine a safe interpolation limit (e.g., 0.5 seconds of missing data)
        # If FPS is 30, this allows interpolating gaps of up to 15 frames.
        interp_limit = max(1, int(self.fps * 0.5))

        for joint in angles_df.columns:
            if not joint.endswith('_angle'):
                continue

            joint_name = joint.replace('_angle', '')
            self.logger.debug(f"Processing joint: {joint_name}")

            # FIXED: Interpolate small gaps to maintain time-domain integrity,
            # then drop the remaining unfillable NaNs (massive occlusions).
            angle_series = angles_df[joint].interpolate(
                method='linear',
                limit=interp_limit,
                limit_direction='forward'
            ).dropna()

            if len(angle_series) == 0:
                self.logger.debug(f"  Skipping {joint_name} - no valid angle data")
                continue

            if joint_name in arm_joints or 'shoulder' in joint_name or 'arm' in joint_name:
                thresholds = self.arm_elevation_thresholds
                neutral_max = self.arm_neutral_max
                target_dict = 'arm_elevation'
            elif joint_name in trunk_joints:
                thresholds = self.trunk_flexion_thresholds
                neutral_max = self.trunk_neutral_max
                target_dict = 'trunk_flexion'
            elif joint_name in neck_joints:
                # Neck uses trunk thresholds (similar flexion patterns)
                thresholds = self.trunk_flexion_thresholds
                neutral_max = self.trunk_neutral_max
                target_dict = None  # Don't add to arm/trunk categories
            else:
                continue

            # Calculate time above thresholds (only for arm/trunk, not neck)
            if target_dict is not None:
                time_above = self.calculate_time_above_thresholds(angle_series, thresholds)
                results[target_dict][joint_name] = time_above

                # NEW: Calculate discrete bins (sums to 100%)
                time_bins = self.calculate_time_in_bins(angle_series, thresholds)
                results.setdefault(f'{target_dict}_bins', {})[joint_name] = time_bins

            # Calculate percentiles (for all joints including neck)
            percentiles = self.calculate_angle_percentiles(angle_series, [10, 50, 90])
            results.setdefault('percentiles', {})[joint_name] = percentiles

            # Calculate recovery metrics (for all joints including neck)
            recovery = self.calculate_neutral_recovery_frequency(
                angle_series, neutral_max, min_duration_seconds=3.0
            )
            results['recovery_metrics'][joint_name] = recovery

            # Calculate velocity metrics if available (for arm, trunk, AND neck)
            if joint_name in velocity_tracked_joints:
                # Check velocity_df first, then fall back to angles_df
                df_to_check = velocity_df if velocity_df is not None else angles_df
                
                self.logger.debug(f"  {joint_name} is in velocity_tracked_joints - checking for velocity data")
                vel_col_candidates = [
                    f'{joint_name}_angle_velocity',
                    f'{joint}_velocity',
                    f'{joint_name}_velocity'
                ]

                vel_series = None
                for vel_col in vel_col_candidates:
                    if vel_col in df_to_check.columns:
                        self.logger.debug(f"    Found velocity column: {vel_col}")
                        # Apply the same interpolation safety to velocity
                        vel_series = df_to_check[vel_col].interpolate(
                            method='linear', limit=interp_limit
                        ).dropna()
                        break
                    else:
                        self.logger.debug(f"    Velocity column not found: {vel_col}")

                if vel_series is not None and len(vel_series) > 0:
                    self.logger.info(f"  ✓ Adding velocity metrics for {joint_name}")
                    vel_categories = self.calculate_velocity_categories(vel_series)
                    results['velocity_metrics'][joint_name] = vel_categories

                    # Calculate velocity percentiles (p50, p90)
                    vel_p50 = float(np.percentile(vel_series.abs(), 50))
                    vel_p90 = float(np.percentile(vel_series.abs(), 90))
                    
                    results.setdefault('velocity_percentiles', {})[joint_name] = {
                        'p50': vel_p50,
                        'p90': vel_p90
                    }
                    results.setdefault('median_velocities', {})[joint_name] = vel_p50
                else:
                    self.logger.warning(f"  ✗ No velocity data found for {joint_name}")

        # Calculate summary metrics for action level checking
        summary_metrics = {}

        # Arm metrics (use upper_arms if available, otherwise average of arm joints)
        arm_joints_found = [j for j in results['arm_elevation'].keys()
                           if 'upper' in j or 'shoulder' in j]
        if arm_joints_found:
            # Time above 30 and 60
            thirty_values = [results['arm_elevation'][j].get(30, 0) for j in arm_joints_found]
            sixty_values = [results['arm_elevation'][j].get(60, 0) for j in arm_joints_found]
            summary_metrics['arm_time_above_30'] = max(thirty_values) if thirty_values else 0
            summary_metrics['arm_time_above_60'] = max(sixty_values) if sixty_values else 0

            # Median velocity
            if 'median_velocities' in results:
                arm_vels = [results['median_velocities'].get(j, 0) for j in arm_joints_found]
                summary_metrics['arm_median_velocity'] = max(arm_vels) if arm_vels else 0

        # Trunk metrics
        if 'trunk' in results.get('trunk_flexion', {}):
            trunk_data = results['trunk_flexion']['trunk']
            summary_metrics['trunk_time_above_45'] = trunk_data.get(45, 0)

        # Check action levels
        results['action_level_flags'] = self.check_action_levels(summary_metrics)

        # Add summary
        results['summary'] = summary_metrics

        return results


# ======================================================================
# ORIGINAL RiskAssessor CLASS (Unchanged)
# ======================================================================

class RiskAssessor:
    """Base class for ergonomic risk assessment"""

    def __init__(self, config: Dict):
        """
        Initialize the base risk assessor.

        Args:
            config: Configuration dictionary containing thresholds and settings
        """
        self.config = config
        self.thresholds = config.get('thresholds', {})

        # Import bilateral joint mappings
        from .constants import PLURAL_TO_SINGULAR, BILATERAL_JOINTS
        self.plural_to_singular = PLURAL_TO_SINGULAR
        self.bilateral_joints = BILATERAL_JOINTS

    def classify_posture(self, angles: Dict) -> Dict[str, str]:
        """
        Classify posture based on angle thresholds.

        FIXED: Now uses singular joint names for bilateral joints (left_elbow, not left_elbows)

        Args:
            angles: Dictionary of joint angles

        Returns:
            Dictionary mapping joint names to posture classifications
        """
        classifications = {}

        for joint, thresholds in ANGLE_THRESHOLDS.items():
            # Handle bilateral joints
            if joint in ['elbows', 'wrists', 'hips', 'knees', 'ankles']:
                # Convert plural to singular for consistent naming
                singular = self.plural_to_singular.get(joint, joint.rstrip('s'))

                for side in ['left', 'right']:
                    specific_joint = f'{side}_{singular}'
                    angle_key = f'{specific_joint}_angle'
                    if angle_key in angles:
                        angle_value = angles[angle_key]
                        classifications[specific_joint] = self._classify_single_angle(
                            angle_value, thresholds
                        )
            else:
                angle_key = f'{joint}_angle'
                if angle_key in angles:
                    angle_value = angles[angle_key]
                    classifications[joint] = self._classify_single_angle(
                        angle_value, thresholds
                    )

        return classifications

    def _classify_single_angle(self, angle: float, thresholds: Dict) -> str:
        """
        Classify a single angle based on thresholds.

        Args:
            angle: Angle value in degrees
            thresholds: Dictionary of threshold ranges

        Returns:
            Classification string
        """
        if angle < thresholds['neutral'][1]:
            return 'neutral'
        elif angle < thresholds['moderate'][1]:
            return 'moderate'
        elif angle < thresholds['high'][1]:
            return 'high'
        else:
            return 'extreme'

    def calculate_exposure_index(self, angles_df: pd.DataFrame,
                                 joint: str, threshold: float) -> float:
        """
        Calculate exposure index for a joint at specific threshold.

        Args:
            angles_df: DataFrame with angle time series
            joint: Joint name
            threshold: Angle threshold in degrees

        Returns:
            Exposure index (0-1 scale)
        """
        # Handle bilateral joints
        if joint in ['elbows', 'wrists', 'hips', 'knees', 'ankles']:
            left_key = f'left_{joint}_angle'
            right_key = f'right_{joint}_angle'

            left_exposure = self._calculate_single_exposure(angles_df, left_key, threshold)
            right_exposure = self._calculate_single_exposure(angles_df, right_key, threshold)

            return max(left_exposure, right_exposure)
        else:
            angle_key = f'{joint}_angle'
            return self._calculate_single_exposure(angles_df, angle_key, threshold)

    def _calculate_single_exposure(self, angles_df: pd.DataFrame,
                                   angle_key: str, threshold: float) -> float:
        """
        Calculate exposure index for a single angle column.

        Args:
            angles_df: DataFrame with angle time series
            angle_key: Column name for the angle
            threshold: Angle threshold in degrees

        Returns:
            Exposure index (0-1 scale)
        """
        if angle_key not in angles_df.columns:
            return 0.0

        angles = angles_df[angle_key].dropna().values
        if len(angles) == 0:
            return 0.0

        # Time above threshold
        time_above = np.sum(angles > threshold)
        exposure = time_above / len(angles)

        # Magnitude of exposure (average angle above threshold)
        angles_above = angles[angles > threshold]
        magnitude = np.mean(angles_above) - threshold if len(angles_above) > 0 else 0

        # Combined exposure index (normalized to 0-1 scale)
        exposure_index = min(exposure * (magnitude / 45), 1.0)  # 45° is typical high-risk threshold

        return float(exposure_index)


# ======================================================================
# ORIGINAL RULAAssessor CLASS (Unchanged)
# ======================================================================

class RULAAssessor(RiskAssessor):
    """
    Rapid Upper Limb Assessment implementation.

    RULA scores range from 1-7:
    1-2: Acceptable posture
    3-4: Further investigation needed
    5-6: Investigation and changes needed soon
    7: Immediate investigation and changes required
    """

    def __init__(self, config: Dict):
        """Initialize the RULA assessor."""
        super().__init__(config)
        self.scoring_tables = RULA_SCORING

    def calculate_rula_score(self, angles: Dict, force_score: int = 1,
                             muscle_use_score: int = 1, load_score: int = 0) -> int:
        """
        Calculate RULA score for a single posture.

        Args:
            angles: Dictionary of joint angles
            force_score: Force/Load score (0-3)
            muscle_use_score: Muscle use score (0-1)
            load_score: Additional load score (0-1)

        Returns:
            RULA score (1-7)
        """
        # Table A: Upper arm, forearm, wrist scores
        table_a_score = self._calculate_table_a_score(angles)

        # Table B: Neck, trunk, leg scores
        table_b_score = self._calculate_table_b_score(angles)

        # Table C: Combined score from Tables A and B
        combined_score = self._get_combined_score(table_a_score, table_b_score)

        # Apply force and load adjustments
        final_score = combined_score + force_score + muscle_use_score + load_score

        return min(final_score, 7)

    def _calculate_table_a_score(self, angles: Dict) -> int:
        """
        Calculate Table A score (Upper arm, forearm, wrist).

        Returns:
            Score (1-6)
        """
        score = 1  # Base score

        # Upper arm score (using average of both arms if available)
        upper_arm_score = self._score_upper_arm(angles)
        score += upper_arm_score

        # Forearm (elbow) score
        forearm_score = self._score_forearm(angles)
        score += forearm_score

        # Wrist score
        wrist_score = self._score_wrist(angles)
        score += wrist_score

        # Wrist twist (simplified - assume neutral)
        score += 1

        return min(score, 6)

    def _score_upper_arm(self, angles: Dict) -> int:
        """
        Score upper arm position.

        Returns:
            Upper arm score component (0-4)
        """
        left_angle = angles.get('left_shoulder_abduction_angle', np.nan)
        right_angle = angles.get('right_shoulder_abduction_angle', np.nan)

        # Use the more deviated arm
        angles_to_check = []
        if not np.isnan(left_angle):
            angles_to_check.append(left_angle)
        if not np.isnan(right_angle):
            angles_to_check.append(right_angle)

        if not angles_to_check:
            return 0

        max_angle = max(angles_to_check)

        # Score based on RULA scoring tables
        for (lower, upper), score in RULA_SCORING['upper_arms'].items():
            if lower < max_angle <= upper:
                return score - 1  # Subtract base score of 1

        return 3  # Default for extreme angles

    def _score_forearm(self, angles: Dict) -> int:
        """
        Score forearm (elbow) position.

        Returns:
            Forearm score component (0-2, where 0 = ideal)
        """
        left_angle = angles.get('left_elbow_angle', np.nan)
        right_angle = angles.get('right_elbow_angle', np.nan)

        # Use the more deviated arm
        angles_to_check = []
        if not np.isnan(left_angle):
            angles_to_check.append(left_angle)
        if not np.isnan(right_angle):
            angles_to_check.append(right_angle)

        if not angles_to_check:
            return 0

        # For RULA, we want the angle that gives the highest score
        max_score = 0
        for angle in angles_to_check:
            for (lower, upper), score in RULA_SCORING['forearms'].items():
                if lower < angle <= upper:
                    max_score = max(max_score, score)
                    break

        return max_score - 1 if max_score > 0 else 0

    def _score_wrist(self, angles: Dict) -> int:
        """
        Score wrist position.

        Returns:
            Wrist score component (0-3)
        """
        left_angle = angles.get('left_wrist_angle', np.nan)
        right_angle = angles.get('right_wrist_angle', np.nan)

        # Use the more deviated wrist
        angles_to_check = []
        if not np.isnan(left_angle):
            angles_to_check.append(left_angle)
        if not np.isnan(right_angle):
            angles_to_check.append(right_angle)

        if not angles_to_check:
            return 0

        max_score = 0
        for angle in angles_to_check:
            for (lower, upper), score in RULA_SCORING['wrists'].items():
                # Handle both positive (flexion) and negative (extension)
                if isinstance(lower, (int, float)) and isinstance(upper, (int, float)):
                    if lower < angle <= upper:
                        max_score = max(max_score, score)
                        break

        return max_score - 1 if max_score > 0 else 0

    def _calculate_table_b_score(self, angles: Dict) -> int:
        """
        Calculate Table B score (Neck, trunk, legs).

        Returns:
            Score (1-6)
        """
        score = 1  # Base score

        # Neck score
        neck_score = self._score_neck(angles)
        score += neck_score

        # Trunk score
        trunk_score = self._score_trunk(angles)
        score += trunk_score

        # Leg score
        leg_score = self._score_legs(angles)
        score += leg_score

        return min(score, 6)

    def _score_neck(self, angles: Dict) -> int:
        """
        Score neck position.

        Returns:
            Neck score component (0-4)
        """
        neck_angle = angles.get('neck_angle', np.nan)

        if np.isnan(neck_angle):
            return 0

        for (lower, upper), score in RULA_SCORING['neck'].items():
            if lower < neck_angle <= upper:
                return score - 1  # Subtract base score

        return 3  # Default for extreme angles

    def _score_trunk(self, angles: Dict) -> int:
        """
        Score trunk position.

        Returns:
            Trunk score component (0-4)
        """
        trunk_angle = angles.get('trunk_angle', np.nan)

        if np.isnan(trunk_angle):
            return 0

        for (lower, upper), score in RULA_SCORING['trunk'].items():
            if lower < trunk_angle <= upper:
                return score - 1

        return 3  # Default for extreme angles

    def _score_legs(self, angles: Dict) -> int:
        """
        Score leg position.

        Returns:
            Leg score component (0-2)
        """
        # Check knee angles to determine leg posture
        left_knee = angles.get('left_knee_angle', np.nan)
        right_knee = angles.get('right_knee_angle', np.nan)

        # Determine if standing or sitting
        standing = True
        if not np.isnan(left_knee) and left_knee > 30:
            standing = False
        if not np.isnan(right_knee) and right_knee > 30:
            standing = False

        # Check balance/support
        supported = self._check_leg_support(angles)

        if standing and supported:
            return 0  # Standing, supported
        elif standing and not supported:
            return 1  # Standing, unsupported
        else:
            return 1  # Sitting (typically scores 1)

    def _check_leg_support(self, angles: Dict) -> bool:
        """
        Check if legs are supported/balanced.

        Returns:
            True if supported, False otherwise
        """
        # This would ideally use foot position data
        # For now, return True as default
        return True

    def _get_combined_score(self, table_a_score: int, table_b_score: int) -> int:
        """
        Get combined score from Table C.

        Args:
            table_a_score: Score from Table A (1-6)
            table_b_score: Score from Table B (1-6)

        Returns:
            Combined score (1-7)
        """
        # Comprehensive Table C from RULA documentation
        combined_scores = {
            # Table C matrix [table_a][table_b]
            1: {1: 1, 2: 2, 3: 3, 4: 3, 5: 4, 6: 5},
            2: {1: 2, 2: 2, 3: 3, 4: 4, 5: 4, 6: 5},
            3: {1: 3, 2: 3, 3: 3, 4: 4, 5: 4, 6: 5},
            4: {1: 3, 2: 4, 3: 4, 4: 4, 5: 5, 6: 6},
            5: {1: 4, 2: 4, 3: 4, 4: 5, 5: 6, 6: 6},
            6: {1: 5, 2: 5, 3: 6, 4: 6, 5: 7, 6: 7},
        }

        return combined_scores.get(table_a_score, {}).get(table_b_score, 3)

    def analyze_time_series(self, angles_df: pd.DataFrame) -> Dict:
        """
        Analyze RULA scores over time series.

        Args:
            angles_df: DataFrame with angle time series

        Returns:
            Dictionary with RULA analysis results
        """
        if angles_df.empty:
            return {}

        scores = []
        posture_classifications = []
        detailed_scores = []

        for _, row in angles_df.iterrows():
            angles_dict = row.to_dict()
            score = self.calculate_rula_score(angles_dict)
            scores.append(score)

            # Get detailed component scores
            detailed = {
                'table_a': self._calculate_table_a_score(angles_dict),
                'table_b': self._calculate_table_b_score(angles_dict),
                'total': score
            }
            detailed_scores.append(detailed)

            # Classify based on score
            if score <= 3:
                posture_classifications.append('acceptable')
            elif score <= 5:
                posture_classifications.append('investigation_needed')
            else:
                posture_classifications.append('investigation_and_changes_needed')

        scores_array = np.array(scores)

        return {
            'scores': scores_array.tolist(),
            'detailed_scores': detailed_scores,
            'mean_score': float(np.mean(scores_array)),
            'median_score': float(np.median(scores_array)),
            'max_score': float(np.max(scores_array)),
            'min_score': float(np.min(scores_array)),
            'p90_score': float(np.percentile(scores_array, 90)),
            'p95_score': float(np.percentile(scores_array, 95)),
            'std_score': float(np.std(scores_array)),
            'time_acceptable': float(np.sum(scores_array <= 3) / len(scores_array)),
            'time_investigation': float(np.sum((scores_array > 3) & (scores_array <= 5)) / len(scores_array)),
            'time_changes_needed': float(np.sum(scores_array > 5) / len(scores_array)),
            'posture_classifications': posture_classifications,
            'score_distribution': self._calculate_score_distribution(scores_array)
        }

    def _calculate_score_distribution(self, scores: np.ndarray) -> Dict:
        """
        Calculate distribution of RULA scores.

        Args:
            scores: Array of RULA scores

        Returns:
            Dictionary with score distribution
        """
        score_counts = {}
        for score in range(1, 8):
            count = np.sum(scores == score)
            proportion = count / len(scores) if len(scores) > 0 else 0
            score_counts[score] = {
                'count': int(count),
                'proportion': float(proportion),
                'percentage': float(proportion * 100)
            }
        return score_counts


# ======================================================================
# ORIGINAL REBAAssessor CLASS (Unchanged)
# ======================================================================

class REBAAssessor(RiskAssessor):
    """
    Rapid Entire Body Assessment implementation.

    REBA scores range from 1-15:
    1: Negligible risk
    2-3: Low risk, change may be needed
    4-7: Medium risk, further investigation
    8-10: High risk, investigate and implement change
    11-15: Very high risk, implement change now
    """

    def __init__(self, config: Dict):
        """Initialize the REBA assessor."""
        super().__init__(config)
        self.scoring_tables = REBA_SCORING

    def calculate_reba_score(self, angles: Dict, coupling_score: int = 0,
                             load_score: int = 0, activity_score: int = 0) -> int:
        """
        Calculate REBA score for a single posture.

        Args:
            angles: Dictionary of joint angles
            coupling_score: Coupling score (0-3)
            load_score: Load/Force score (0-3)
            activity_score: Activity score (0-3)

        Returns:
            REBA score (1-15)
        """
        # Group A: Neck, trunk, legs
        group_a_score = self._calculate_group_a_score(angles)

        # Group B: Upper arms, lower arms, wrists
        group_b_score = self._calculate_group_b_score(angles)

        # Table C: Combined score
        combined_score = self._get_reba_combined_score(group_a_score, group_b_score)

        # Apply adjustments
        final_score = combined_score + coupling_score + load_score + activity_score

        return min(final_score, 15)

    def _calculate_group_a_score(self, angles: Dict) -> int:
        """
        Calculate Group A score (Neck, trunk, legs).

        Returns:
            Group A score (1-5)
        """
        score = 0

        # Trunk score
        trunk_score = self._score_reba_trunk(angles)
        score += trunk_score

        # Neck score
        neck_score = self._score_reba_neck(angles)
        score += neck_score

        # Leg score
        leg_score = self._score_reba_legs(angles)
        score += leg_score

        return min(score, 5)

    def _score_reba_trunk(self, angles: Dict) -> int:
        """
        Score trunk position for REBA.

        Returns:
            Trunk score component
        """
        trunk_angle = angles.get('trunk_angle', np.nan)

        if np.isnan(trunk_angle):
            return 0

        for (lower, upper), score in REBA_SCORING['trunk'].items():
            if lower < trunk_angle <= upper:
                return score

        return 3  # Default

    def _score_reba_neck(self, angles: Dict) -> int:
        """
        Score neck position for REBA.

        Returns:
            Neck score component
        """
        neck_angle = angles.get('neck_angle', np.nan)

        if np.isnan(neck_angle):
            return 0

        for (lower, upper), score in REBA_SCORING['neck'].items():
            if lower < neck_angle <= upper:
                return score

        return 2  # Default

    def _score_reba_legs(self, angles: Dict) -> int:
        """
        Score leg position for REBA using knee and ankle angles.

        Returns:
            Leg score component (1-4)
        """
        left_knee = angles.get('left_knee_angle', np.nan)
        right_knee = angles.get('right_knee_angle', np.nan)
        left_ankle = angles.get('left_ankle_angle', np.nan)
        right_ankle = angles.get('right_ankle_angle', np.nan)

        # Determine leg posture based on knee angles
        max_knee = max([k for k in [left_knee, right_knee] if not np.isnan(k)], default=0)

        # Check for kneeling first (specific posture)
        if self._check_kneeling_posture(angles):
            return 3
        
        if max_knee < 10:
            # Standing with knees nearly straight
            return 1  # Bilateral weight bearing
        elif max_knee < 30:
            # Slight knee flexion
            # Check if one leg is bearing weight
            if self._check_unilateral_weight_bearing(angles):
                return 2
            return 1
        elif max_knee < 60:
            # Moderate knee flexion (squatting)
            return 2
        else:
            # Deep knee flexion (not kneeling)
            return 4

    def _check_unilateral_weight_bearing(self, angles: Dict) -> bool:
        """
        Check if weight is borne on one leg.

        Returns:
            True if unilateral weight bearing
        """
        # This would ideally use foot pressure data
        # For now, check if one knee is more flexed
        left_knee = angles.get('left_knee_angle', np.nan)
        right_knee = angles.get('right_knee_angle', np.nan)

        if np.isnan(left_knee) or np.isnan(right_knee):
            return False

        knee_diff = abs(left_knee - right_knee)
        return knee_diff > 15  # Significant difference suggests unilateral

    def _check_kneeling_posture(self, angles: Dict) -> bool:
        """
        Check if in kneeling posture.

        Returns:
            True if kneeling
        """
        left_knee = angles.get('left_knee_angle', np.nan)
        right_knee = angles.get('right_knee_angle', np.nan)
        left_ankle = angles.get('left_ankle_angle', np.nan)
        right_ankle = angles.get('right_ankle_angle', np.nan)

        # Kneeling typically has high knee flexion and ankle plantarflexion
        knee_flexed = (not np.isnan(left_knee) and left_knee > 90) or \
                     (not np.isnan(right_knee) and right_knee > 90)

        ankle_extended = (not np.isnan(left_ankle) and left_ankle > 30) or \
                        (not np.isnan(right_ankle) and right_ankle > 30)

        return knee_flexed and ankle_extended

    def _calculate_group_b_score(self, angles: Dict) -> int:
        """
        Calculate Group B score (Upper arms, lower arms, wrists).

        Returns:
            Group B score (1-5)
        """
        score = 0

        # Upper arm score
        upper_arm_score = self._score_reba_upper_arms(angles)
        score += upper_arm_score

        # Lower arm (elbow) score
        lower_arm_score = self._score_reba_lower_arms(angles)
        score += lower_arm_score

        # Wrist score
        wrist_score = self._score_reba_wrists(angles)
        score += wrist_score

        return min(score, 5)

    def _score_reba_upper_arms(self, angles: Dict) -> int:
        """
        Score upper arm position for REBA.

        Returns:
            Upper arm score component
        """
        left_angle = angles.get('left_shoulder_abduction_angle', np.nan)
        right_angle = angles.get('right_shoulder_abduction_angle', np.nan)

        angles_to_check = []
        if not np.isnan(left_angle):
            angles_to_check.append(left_angle)
        if not np.isnan(right_angle):
            angles_to_check.append(right_angle)

        if not angles_to_check:
            return 0

        max_angle = max(angles_to_check)

        for (lower, upper), score in REBA_SCORING['upper_arms'].items():
            if lower < max_angle <= upper:
                return score

        return 3  # Default

    def _score_reba_lower_arms(self, angles: Dict) -> int:
        """
        Score lower arm (elbow) position for REBA.

        Returns:
            Lower arm score component
        """
        left_angle = angles.get('left_elbow_angle', np.nan)
        right_angle = angles.get('right_elbow_angle', np.nan)

        angles_to_check = []
        if not np.isnan(left_angle):
            angles_to_check.append(left_angle)
        if not np.isnan(right_angle):
            angles_to_check.append(right_angle)

        if not angles_to_check:
            return 0

        # For REBA, we want the angle that gives the highest score
        max_score = 0
        for angle in angles_to_check:
            for (lower, upper), score in REBA_SCORING['lower_arms'].items():
                if lower < angle <= upper:
                    max_score = max(max_score, score)
                    break

        return max_score

    def _score_reba_wrists(self, angles: Dict) -> int:
        """
        Score wrist position for REBA.

        Returns:
            Wrist score component
        """
        left_angle = angles.get('left_wrist_angle', np.nan)
        right_angle = angles.get('right_wrist_angle', np.nan)

        angles_to_check = []
        if not np.isnan(left_angle):
            angles_to_check.append(left_angle)
        if not np.isnan(right_angle):
            angles_to_check.append(right_angle)

        if not angles_to_check:
            return 0

        max_score = 0
        for angle in angles_to_check:
            for (lower, upper), score in REBA_SCORING['wrists'].items():
                if isinstance(lower, (int, float)) and isinstance(upper, (int, float)):
                    if lower < angle <= upper:
                        max_score = max(max_score, score)
                        break

        return max_score

    def _get_reba_combined_score(self, group_a_score: int, group_b_score: int) -> int:
        """
        Get combined score from REBA Table C.

        Args:
            group_a_score: Score from Group A (1-5)
            group_b_score: Score from Group B (1-5)

        Returns:
            Combined score (1-12)
        """
        # Comprehensive Table C from REBA documentation
        combined_scores = {
            # Table C matrix [group_a][group_b]
            1: {1: 1, 2: 1, 3: 2, 4: 3, 5: 4},
            2: {1: 1, 2: 2, 3: 3, 4: 4, 5: 5},
            3: {1: 2, 2: 3, 3: 4, 4: 5, 5: 6},
            4: {1: 3, 2: 4, 3: 5, 4: 6, 5: 7},
            5: {1: 4, 2: 5, 3: 6, 4: 7, 5: 8},
            6: {1: 6, 2: 7, 3: 7, 4: 8, 5: 9},
            7: {1: 7, 2: 8, 3: 8, 4: 9, 5: 10},
            8: {1: 8, 2: 9, 3: 10, 4: 10, 5: 11},
            9: {1: 9, 2: 10, 3: 11, 4: 11, 5: 12},
            10: {1: 10, 2: 11, 3: 11, 4: 12, 5: 12},
            11: {1: 11, 2: 11, 3: 12, 4: 12, 5: 12},
            12: {1: 12, 2: 12, 3: 12, 4: 12, 5: 12},
        }

        return combined_scores.get(group_a_score, {}).get(group_b_score, 4)

    def analyze_time_series(self, angles_df: pd.DataFrame) -> Dict:
        """
        Analyze REBA scores over time series.

        Args:
            angles_df: DataFrame with angle time series

        Returns:
            Dictionary with REBA analysis results
        """
        if angles_df.empty:
            return {}

        scores = []
        risk_levels = []
        detailed_scores = []

        for _, row in angles_df.iterrows():
            angles_dict = row.to_dict()
            score = self.calculate_reba_score(angles_dict)
            scores.append(score)

            # Get detailed component scores
            detailed = {
                'group_a': self._calculate_group_a_score(angles_dict),
                'group_b': self._calculate_group_b_score(angles_dict),
                'total': score
            }
            detailed_scores.append(detailed)

            # Determine risk level
            if score <= 3:
                risk_levels.append('negligible')
            elif score <= 5:
                risk_levels.append('low')
            elif score <= 7:
                risk_levels.append('medium')
            elif score <= 10:
                risk_levels.append('high')
            else:
                risk_levels.append('very_high')

        scores_array = np.array(scores)

        return {
            'scores': scores_array.tolist(),
            'detailed_scores': detailed_scores,
            'mean_score': float(np.mean(scores_array)),
            'median_score': float(np.median(scores_array)),
            'max_score': float(np.max(scores_array)),
            'min_score': float(np.min(scores_array)),
            'p90_score': float(np.percentile(scores_array, 90)),
            'p95_score': float(np.percentile(scores_array, 95)),
            'risk_level_distribution': self._calculate_risk_distribution(risk_levels),
            'action_levels': self._calculate_action_levels(scores_array)
        }

    def _calculate_risk_distribution(self, risk_levels: List[str]) -> Dict:
        """
        Calculate distribution of risk levels.

        Args:
            risk_levels: List of risk level strings

        Returns:
            Dictionary with risk level distribution
        """
        risk_counts = {}
        total = len(risk_levels)

        for level in ['negligible', 'low', 'medium', 'high', 'very_high']:
            count = risk_levels.count(level)
            proportion = count / total if total > 0 else 0
            risk_counts[level] = {
                'count': count,
                'proportion': float(proportion),
                'percentage': float(proportion * 100)
            }

        return risk_counts

    def _calculate_action_levels(self, scores: np.ndarray) -> Dict:
        """
        Calculate REBA action levels.

        Args:
            scores: Array of REBA scores

        Returns:
            Dictionary with action level distribution
        """
        action_levels = {
            'level_0': {'min': 1, 'max': 1, 'action': 'No action required'},
            'level_1': {'min': 2, 'max': 3, 'action': 'Change may be needed'},
            'level_2': {'min': 4, 'max': 7, 'action': 'Further investigation, change soon'},
            'level_3': {'min': 8, 'max': 10, 'action': 'Investigate and implement change'},
            'level_4': {'min': 11, 'max': 15, 'action': 'Implement change now'}
        }

        distribution = {}
        for level, info in action_levels.items():
            count = np.sum((scores >= info['min']) & (scores <= info['max']))
            proportion = count / len(scores) if len(scores) > 0 else 0
            distribution[level] = {
                'count': int(count),
                'proportion': float(proportion),
                'percentage': float(proportion * 100),
                'action': info['action']
            }

        return distribution


# ======================================================================
# ORIGINAL RAMPAssessor CLASS (Unchanged)
# ======================================================================

class RAMPAssessor(RiskAssessor):
    """
    RAMP (Risk Assessment and Management Process) independent assessment.

    RAMP scores range from 1-5:
    1: Acceptable (Green)
    2: Low Risk (Yellow)
    3: Medium Risk (Orange)
    4: High Risk (Red)
    5: Very High Risk (Dark Red)
    """

    def __init__(self, config: Dict):
        """Initialize the RAMP assessor."""
        super().__init__(config)
        self.ramp_thresholds = RAMP_THRESHOLDS
        self.risk_matrix = RAMP_RISK_MATRIX

    def calculate_ramp_score(self, angles: Dict, duration_factor: float = 1.0,
                             frequency_factor: float = 1.0) -> Dict:
        """
        Calculate RAMP score independent of RULA/REBA.

        Args:
            angles: Dictionary of joint angles
            duration_factor: Duration factor (0-1, % of time)
            frequency_factor: Frequency factor (repetitions per minute)

        Returns:
            Dictionary with RAMP scores and risk level
        """
        # Assess all body parts comprehensively
        neck_score = self._assess_neck(angles.get('neck_angle', 0))
        trunk_score = self._assess_trunk(angles.get('trunk_angle', 0))

        # Upper extremity scores
        left_arm_score = self._assess_arm(angles, 'left')
        right_arm_score = self._assess_arm(angles, 'right')
        arm_score = max(left_arm_score, right_arm_score)

        # Lower extremity scores
        left_leg_score = self._assess_leg(angles, 'left')
        right_leg_score = self._assess_leg(angles, 'right')
        leg_score = max(left_leg_score, right_leg_score)

        # Base score (worst of all body parts)
        base_score = max(neck_score, trunk_score, arm_score, leg_score)

        # Apply duration and frequency modifiers
        duration_modifier = self._get_duration_modifier(duration_factor)
        frequency_modifier = self._get_frequency_modifier(frequency_factor)

        # Final RAMP score (1-5 scale)
        final_score = min(base_score + duration_modifier + frequency_modifier, 5)

        return {
            'ramp_score': int(final_score),
            'neck_score': neck_score,
            'trunk_score': trunk_score,
            'left_arm_score': left_arm_score,
            'right_arm_score': right_arm_score,
            'left_leg_score': left_leg_score,
            'right_leg_score': right_leg_score,
            'duration_modifier': duration_modifier,
            'frequency_modifier': frequency_modifier,
            'risk_level': self._get_risk_level(final_score)
        }

    def _assess_neck(self, angle: float) -> int:
        """
        Assess neck flexion risk (1-5).

        Args:
            angle: Neck angle in degrees

        Returns:
            Risk score (1-5)
        """
        thresholds = self.ramp_thresholds['neck_flexion']

        if angle <= thresholds['acceptable'][1]:
            return 1
        elif angle <= thresholds['low_risk'][1]:
            return 2
        elif angle <= thresholds['medium_risk'][1]:
            return 3
        elif angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5

    def _assess_trunk(self, angle: float) -> int:
        """
        Assess trunk flexion risk (1-5).

        Args:
            angle: Trunk angle in degrees

        Returns:
            Risk score (1-5)
        """
        thresholds = self.ramp_thresholds['trunk_flexion']

        if angle <= thresholds['acceptable'][1]:
            return 1
        elif angle <= thresholds['low_risk'][1]:
            return 2
        elif angle <= thresholds['medium_risk'][1]:
            return 3
        elif angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5

    def _assess_arm(self, angles: Dict, side: str) -> int:
        """
        Assess arm risk including shoulder, elbow, and wrist.

        Args:
            angles: Dictionary of joint angles
            side: 'left' or 'right'

        Returns:
            Risk score (1-5)
        """
        # Shoulder/arm elevation
        arm_angle = angles.get(f'{side}_shoulder_abduction_angle', 0)
        arm_score = self._assess_arm_elevation(arm_angle)

        # Elbow flexion
        elbow_angle = angles.get(f'{side}_elbow_angle', 60)  # Default to ideal
        elbow_score = self._assess_elbow_flexion(elbow_angle)

        # Wrist posture
        wrist_angle = angles.get(f'{side}_wrist_angle', 0)
        wrist_score = self._assess_wrist_posture(wrist_angle)

        # Return worst score
        return max(arm_score, elbow_score, wrist_score)

    def _assess_arm_elevation(self, angle: float) -> int:
        """
        Assess arm elevation risk (1-5).

        Args:
            angle: Arm elevation angle

        Returns:
            Risk score (1-5)
        """
        thresholds = self.ramp_thresholds['arm_elevation']

        if angle <= thresholds['acceptable'][1]:
            return 1
        elif angle <= thresholds['low_risk'][1]:
            return 2
        elif angle <= thresholds['medium_risk'][1]:
            return 3
        elif angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5

    def _assess_elbow_flexion(self, angle: float) -> int:
        """
        Assess elbow flexion risk (1-5).

        Args:
            angle: Elbow angle in degrees

        Returns:
            Risk score (1-5)
        """
        thresholds = self.ramp_thresholds['elbow_flexion']

        # Elbow has two risk zones: extended and deeply flexed
        if thresholds['acceptable'][0] < angle <= thresholds['acceptable'][1]:
            return 1
        elif thresholds['low_risk'][0] < angle <= thresholds['low_risk'][1]:
            return 2
        elif thresholds['medium_risk'][0] < angle <= thresholds['medium_risk'][1]:
            return 3
        elif thresholds['high_risk'][0] < angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5

    def _assess_wrist_posture(self, angle: float) -> int:
        """
        Assess wrist posture risk (1-5).

        Args:
            angle: Wrist angle (positive = flexion, negative = extension)

        Returns:
            Risk score (1-5)
        """
        thresholds = self.ramp_thresholds['wrist_posture']
        abs_angle = abs(angle)  # Use absolute value for risk assessment

        if abs_angle <= thresholds['acceptable'][1]:
            return 1
        elif abs_angle <= thresholds['low_risk'][1]:
            return 2
        elif abs_angle <= thresholds['medium_risk'][1]:
            return 3
        elif abs_angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5

    def _assess_leg(self, angles: Dict, side: str) -> int:
        """
        Assess leg risk including hip, knee, and ankle.

        Args:
            angles: Dictionary of joint angles
            side: 'left' or 'right'

        Returns:
            Risk score (1-5)
        """
        # Hip flexion
        hip_angle = angles.get(f'{side}_hip_angle', 0)
        hip_score = self._assess_hip_flexion(hip_angle)

        # Knee flexion
        knee_angle = angles.get(f'{side}_knee_angle', 0)
        knee_score = self._assess_knee_flexion(knee_angle)

        # Ankle posture
        ankle_angle = angles.get(f'{side}_ankle_angle', 0)
        ankle_score = self._assess_ankle_posture(ankle_angle)

        # Return worst score
        return max(hip_score, knee_score, ankle_score)

    def _assess_hip_flexion(self, angle: float) -> int:
        """
        Assess hip flexion risk (1-5).

        Args:
            angle: Hip angle in degrees

        Returns:
            Risk score (1-5)
        """
        thresholds = self.ramp_thresholds['hip_flexion']

        if angle <= thresholds['acceptable'][1]:
            return 1
        elif angle <= thresholds['low_risk'][1]:
            return 2
        elif angle <= thresholds['medium_risk'][1]:
            return 3
        elif angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5

    def _assess_knee_flexion(self, angle: float) -> int:
        """
        Assess knee flexion risk (1-5).

        Args:
            angle: Knee angle in degrees

        Returns:
            Risk score (1-5)
        """
        thresholds = self.ramp_thresholds['knee_flexion']

        if angle <= thresholds['acceptable'][1]:
            return 1
        elif angle <= thresholds['low_risk'][1]:
            return 2
        elif angle <= thresholds['medium_risk'][1]:
            return 3
        elif angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5

    def _assess_ankle_posture(self, angle: float) -> int:
        """
        Assess ankle posture risk (1-5).

        Args:
            angle: Ankle angle (positive = plantarflexion)

        Returns:
            Risk score (1-5)
        """
        thresholds = self.ramp_thresholds['ankle_posture']
        abs_angle = abs(angle)

        if abs_angle <= thresholds['acceptable'][1]:
            return 1
        elif abs_angle <= thresholds['low_risk'][1]:
            return 2
        elif abs_angle <= thresholds['medium_risk'][1]:
            return 3
        elif abs_angle <= thresholds['high_risk'][1]:
            return 4
        else:
            return 5

    def _get_duration_modifier(self, duration_factor: float) -> int:
        """
        Get duration modifier (0-2).

        Args:
            duration_factor: Percentage of time (0-1)

        Returns:
            Duration modifier (0, 1, or 2)
        """
        thresholds = self.ramp_thresholds['duration_thresholds']
        duration_pct = duration_factor * 100

        if duration_pct < thresholds['short'][1]:
            return 0
        elif duration_pct < thresholds['moderate'][1]:
            return 1
        elif duration_pct < thresholds['long'][1]:
            return 1
        else:
            return 2

    def _get_frequency_modifier(self, frequency_factor: float) -> int:
        """
        Get frequency modifier (0-1).

        Args:
            frequency_factor: Repetitions per minute

        Returns:
            Frequency modifier (0 or 1)
        """
        thresholds = self.ramp_thresholds['frequency_thresholds']

        if frequency_factor < thresholds['moderate'][0]:
            return 0
        elif frequency_factor < thresholds['high'][0]:
            return 1
        else:
            return 1

    def _get_risk_level(self, score: int) -> Dict:
        """
        Get risk level details from score.

        Args:
            score: RAMP score (1-5)

        Returns:
            Dictionary with risk level information
        """
        level_key = f'level_{score}'
        if level_key in self.risk_matrix:
            return self.risk_matrix[level_key]
        return {'level': 'level_3', 'name': 'Medium Risk', 'color': 'orange'}

    def analyze_time_series(self, angles_df: pd.DataFrame) -> Dict:
        """
        Analyze RAMP scores over time series.

        Args:
            angles_df: DataFrame with angle time series

        Returns:
            Dictionary with RAMP analysis results
        """
        if angles_df.empty:
            return {}

        scores = []
        risk_levels = []
        detailed_scores = []

        total_frames = len(angles_df)
        fps = self._estimate_fps(angles_df)

        for idx, row in angles_df.iterrows():
            angles_dict = row.to_dict()

            # Calculate duration factor (percentage of time in this posture)
            duration_factor = 1.0 / total_frames

            # Calculate frequency (movement changes per minute)
            frequency_factor = self._calculate_frequency_at_frame(angles_df, idx, fps)

            ramp_result = self.calculate_ramp_score(angles_dict, duration_factor, frequency_factor)
            scores.append(ramp_result['ramp_score'])
            risk_levels.append(ramp_result['risk_level']['name'])
            detailed_scores.append(ramp_result)

        scores_array = np.array(scores)

        return {
            'scores': scores_array.tolist(),
            'mean_score': float(np.mean(scores_array)),
            'median_score': float(np.median(scores_array)),
            'max_score': int(np.max(scores_array)),
            'min_score': int(np.min(scores_array)),
            'p90_score': float(np.percentile(scores_array, 90)),
            'p95_score': float(np.percentile(scores_array, 95)),
            'score_distribution': self._calculate_ramp_distribution(scores_array),
            'risk_level_distribution': self._calculate_risk_level_distribution(risk_levels),
            'time_by_risk_level': self._calculate_time_by_risk(scores_array),
            'detailed_scores': detailed_scores[:100]  # Limit for JSON size
        }

    def _estimate_fps(self, df: pd.DataFrame) -> float:
        """
        Estimate frames per second from timestamp data.

        Args:
            df: DataFrame with timestamps

        Returns:
            Estimated FPS
        """
        if 'timestamp' in df.columns and len(df) > 1:
            time_diff = df['timestamp'].diff().median()
            if time_diff > 0:
                return 1.0 / time_diff
        return 30.0  # Default

    def _calculate_frequency_at_frame(self, df: pd.DataFrame,
                                      frame_idx: int, fps: float) -> float:
        """
        Calculate movement frequency around a specific frame.

        Args:
            df: DataFrame with angle data
            frame_idx: Frame index
            fps: Frames per second

        Returns:
            Frequency in movements per minute
        """
        # Look at window around frame (30 seconds worth)
        window_frames = int(30 * fps)
        start_idx = max(0, frame_idx - window_frames // 2)
        end_idx = min(len(df), frame_idx + window_frames // 2)

        window_df = df.iloc[start_idx:end_idx]

        # Count direction changes in key joints
        movement_count = 0
        for joint in ['neck_angle', 'trunk_angle', 'left_elbow_angle', 'right_elbow_angle']:
            if joint in window_df.columns:
                series = window_df[joint].dropna().values
                if len(series) > 2:
                    # Detect direction changes
                    diff = np.diff(series)
                    sign_changes = np.sum(np.diff(np.sign(diff)) != 0)
                    movement_count += sign_changes

        # Convert to movements per minute
        window_duration = (end_idx - start_idx) / fps
        if window_duration > 0:
            return movement_count / (window_duration / 60)  # per minute
        return 0

    def _calculate_ramp_distribution(self, scores: np.ndarray) -> Dict:
        """
        Calculate distribution of RAMP scores (1-5).

        Args:
            scores: Array of RAMP scores

        Returns:
            Dictionary with score distribution
        """
        distribution = {}
        for score in range(1, 6):
            count = np.sum(scores == score)
            proportion = count / len(scores) if len(scores) > 0 else 0
            distribution[f'level_{score}'] = {
                'score': score,
                'count': int(count),
                'proportion': float(proportion),
                'percentage': float(proportion * 100),
                'name': self.risk_matrix[f'level_{score}']['name']
            }
        return distribution

    def _calculate_risk_level_distribution(self, risk_levels: List[str]) -> Dict:
        """
        Calculate distribution of risk level names.

        Args:
            risk_levels: List of risk level strings

        Returns:
            Dictionary with risk level distribution
        """
        distribution = {}
        total = len(risk_levels)

        for level_name in ['Acceptable', 'Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk']:
            count = risk_levels.count(level_name)
            proportion = count / total if total > 0 else 0
            key = level_name.lower().replace(' ', '_')
            distribution[key] = {
                'count': count,
                'proportion': float(proportion),
                'percentage': float(proportion * 100)
            }

        return distribution

    def _calculate_time_by_risk(self, scores: np.ndarray) -> Dict:
        """
        Calculate time spent in each risk category.

        Args:
            scores: Array of RAMP scores

        Returns:
            Dictionary with time proportions by risk level
        """
        total = len(scores)

        return {
            'acceptable': float(np.sum(scores == 1) / total),
            'low_risk': float(np.sum(scores == 2) / total),
            'medium_risk': float(np.sum(scores == 3) / total),
            'high_risk': float(np.sum(scores == 4) / total),
            'very_high_risk': float(np.sum(scores == 5) / total),
            'action_required': float(np.sum(scores >= 3) / total),  # Medium or higher
            'urgent_action': float(np.sum(scores >= 4) / total)  # High or very high
        }


# ======================================================================
# ORIGINAL ErgonomicAnalyzer CLASS (Unchanged except for integration)
# ======================================================================

class ErgonomicAnalyzer:
    """
    Complete ergonomic analysis with all scoring systems.

    This class coordinates RULA, REBA, and RAMP assessments
    and provides comprehensive analysis and recommendations.

    The analyzer processes time-series angle data and produces:
    - RULA scores and risk classifications
    - REBA scores and risk classifications
    - RAMP scores and risk levels
    - Joint-specific exposure analysis
    - Movement analysis (velocity, frequency, smoothness)
    - Static posture detection
    - Comprehensive risk summaries
    - Actionable recommendations
    """

    def __init__(self, config: Dict):
        """
        Initialize the ergonomic analyzer with configuration.

        Args:
            config: Configuration dictionary containing:
                - analysis: Analysis settings (percentiles, thresholds)
                - thresholds: Ergonomic thresholds for all joints
                - output: Output settings
                - system: System configuration
        """
        self.config = config
        logger.info("Initializing ErgonomicAnalyzer")

        # Load analysis settings
        analysis_config = config.get('analysis', {})
        self.percentile_levels = analysis_config.get('percentile_levels', [50, 75, 90, 95])
        self.angle_thresholds = analysis_config.get('angle_thresholds', [20, 30, 45, 60])
        self.velocity_thresholds = analysis_config.get('velocity_thresholds', [10, 20, 30, 45])

        # Initialize assessors based on config
        self.rula_assessor = RULAAssessor(config) if analysis_config.get('rula_enabled', True) else None
        self.reba_assessor = REBAAssessor(config) if analysis_config.get('reba_enabled', True) else None
        self.ramp_assessor = RAMPAssessor(config) if analysis_config.get('ramp_enabled', True) else None

        # NEW: Initialize research exposure analyzer
        self.research_analyzer = ResearchExposureAnalyzer(config) if analysis_config.get('research_metrics_enabled', True) else None

        # Load thresholds from config
        self.thresholds = config.get('thresholds', {})

        # Load angle thresholds for classification
        self.angle_classification = self.thresholds.get('angle', {})

        # Load velocity risk thresholds
        self.velocity_risk = self.thresholds.get('velocity_risk', {})
        if not self.velocity_risk:
            # Fallback to VELOCITY_THRESHOLDS from constants
            self.velocity_risk = VELOCITY_THRESHOLDS

        # Load posture classification thresholds
        self.posture_classification = self.thresholds.get('posture_classification', {
            'neutral': 20,
            'moderate': 45,
            'high': 60,
            'extreme': 180
        })

        # Load risk weights for overall scoring
        self.risk_weights = self.thresholds.get('risk_weights', {})

        # Load exposure configuration
        self.exposure_config = self.thresholds.get('exposure', {})

        # Static posture settings
        static_config = analysis_config.get('static_posture', {})
        self.static_velocity_threshold = static_config.get('velocity_threshold', 5.0)
        self.static_min_duration = static_config.get('min_duration', 2.0)

        # Frequency analysis settings
        freq_config = analysis_config.get('frequency_analysis', {})
        self.freq_window_seconds = freq_config.get('window_seconds', 30)
        self.freq_min_amplitude = freq_config.get('min_movement_amplitude', 5.0)

        # Output settings
        self.output_config = config.get('output', {})

        logger.info(f"ErgonomicAnalyzer initialized with {len(self.percentile_levels)} percentile levels")
        if self.rula_assessor:
            logger.debug("RULA assessment enabled")
        if self.reba_assessor:
            logger.debug("REBA assessment enabled")
        if self.ramp_assessor:
            logger.debug("RAMP assessment enabled")
        if self.research_analyzer:
            logger.debug("Research exposure analysis enabled")

    def analyze_angles_data(self, angles_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Complete ergonomic analysis of angle data using all configured methods.

        This is the main entry point for ergonomic analysis. It processes the
        time-series angle data and produces comprehensive results including:
        - Posture classification
        - Exposure analysis
        - Movement analysis
        - RULA/REBA/RAMP scores
        - Risk summaries
        - Recommendations

        Args:
            angles_df: DataFrame with angle time series.
                      Must contain columns with '_angle' suffix for each joint.
                      May contain 'timestamp' column for temporal analysis.

        Returns:
            Dictionary with comprehensive analysis results containing:
            - metadata: Analysis metadata (frames, duration, FPS)
            - posture_classification: Classification of postures by severity
            - exposure_analysis: Joint-specific exposure indices
            - movement_analysis: Velocity, frequency, and smoothness metrics
            - risk_summary: Summary statistics for all joints
            - time_series_stats: Statistical summaries per joint
            - static_posture_analysis: Detection of static periods
            - rula_analysis: RULA scores (if enabled)
            - reba_analysis: REBA scores (if enabled)
            - ramp_analysis: RAMP scores (if enabled)
            - research_analysis: HIPE-compliant exposure metrics (if enabled)
            - recommendations: Actionable ergonomic recommendations
            - overall_risk_score: Combined risk score (0-1)
        """
        if angles_df.empty:
            logger.warning("Empty angle data provided to ErgonomicAnalyzer")
            return {}

        logger.info(f"Starting ergonomic analysis on {len(angles_df)} data points")

        # Calculate basic metadata
        duration = self._calculate_duration(angles_df)
        fps = self._estimate_fps(angles_df)

        # Get list of successfully analyzed joints
        analyzed_joints = self._get_analyzed_joints(angles_df)
        logger.info(f"Analyzed joints: {', '.join(analyzed_joints)}")

        # Build comprehensive results dictionary
        results = {
            'metadata': {
                'num_frames': len(angles_df),
                'duration_seconds': duration,
                'fps': fps,
                'analyzed_joints': analyzed_joints,
                'analysis_timestamp': pd.Timestamp.now().isoformat()
            }
        }

        # Core analyses (always run)
        logger.debug("Performing posture classification")
        results['posture_classification'] = self.classify_postures(angles_df)

        logger.debug("Performing exposure analysis")
        results['exposure_analysis'] = self.calculate_exposure_analysis(angles_df)

        logger.debug("Performing movement analysis")
        results['movement_analysis'] = self.analyze_movement(angles_df)

        logger.debug("Generating risk summary")
        results['risk_summary'] = self.generate_risk_summary(angles_df)

        logger.debug("Calculating time series statistics")
        results['time_series_stats'] = self.calculate_time_series_stats(angles_df)

        logger.debug("Analyzing static postures")
        results['static_posture_analysis'] = self.analyze_static_postures(angles_df)

        # Add RULA analysis if enabled
        if self.rula_assessor:
            logger.debug("Performing RULA analysis")
            try:
                rula_results = self.rula_assessor.analyze_time_series(angles_df)
                results['rula_analysis'] = rula_results
                results['metadata']['rula_enabled'] = True
            except Exception as e:
                logger.error(f"RULA analysis failed: {e}")
                results['rula_analysis'] = {'error': str(e)}

        # Add REBA analysis if enabled
        if self.reba_assessor:
            logger.debug("Performing REBA analysis")
            try:
                reba_results = self.reba_assessor.analyze_time_series(angles_df)
                results['reba_analysis'] = reba_results
                results['metadata']['reba_enabled'] = True
            except Exception as e:
                logger.error(f"REBA analysis failed: {e}")
                results['reba_analysis'] = {'error': str(e)}

        # Add RAMP analysis if enabled
        if self.ramp_assessor:
            logger.debug("Performing RAMP analysis")
            try:
                ramp_results = self.ramp_assessor.analyze_time_series(angles_df)
                results['ramp_analysis'] = ramp_results
                results['metadata']['ramp_enabled'] = True
            except Exception as e:
                logger.error(f"RAMP analysis failed: {e}")
                results['ramp_analysis'] = {'error': str(e)}

        # NEW: Add research exposure analysis if enabled
        if self.research_analyzer:
            logger.debug("Performing research-aligned exposure analysis")
            try:
                # FIXED: Calculate velocities if not already present
                velocity_cols = [col for col in angles_df.columns if col.endswith('_velocity')]
                
                if velocity_cols:
                    # Extract existing velocity columns
                    velocity_df = angles_df[velocity_cols]
                    logger.debug(f"Using existing {len(velocity_cols)} velocity columns")
                    logger.debug(f"Velocity columns: {velocity_cols[:5]}...")  # Show first 5
                    logger.debug(f"'neck_angle_velocity' in velocity_df: {'neck_angle_velocity' in velocity_df.columns}")
                else:
                    # Calculate velocities using biomechanics calculator
                    logger.info("Velocity columns not found - calculating velocities")
                    from .biomechanics import BiomechanicsCalculator
                    
                    bio_calc = BiomechanicsCalculator(self.config)
                    velocity_df = bio_calc.calculate_velocity_series(angles_df, fps)
                    
                    # Merge velocities into angles_df for future use
                    for col in velocity_df.columns:
                        angles_df[col] = velocity_df[col]
                    
                    logger.info(f"Calculated {len(velocity_df.columns)} velocity columns")

                # Pass both angles and velocities to research analyzer
                research_results = self.research_analyzer.analyze_joint_exposure(
                    angles_df, velocity_df
                )
                results['research_analysis'] = research_results
                results['metadata']['research_metrics_enabled'] = True
                results['metadata']['has_velocity_data'] = len(velocity_df.columns) > 0

                # Add action level flags to metadata for quick reference
                if 'action_level_flags' in research_results:
                    results['metadata']['action_levels_exceeded'] = research_results['action_level_flags']

                    # Log any exceedances
                    exceeded = [k for k, v in research_results['action_level_flags'].items() if v]
                    if exceeded:
                        logger.info(f"Action levels exceeded: {', '.join(exceeded)}")

            except Exception as e:
                logger.error(f"Research exposure analysis failed: {e}", exc_info=True)
                results['research_analysis'] = {'error': str(e)}

        # Generate recommendations if enabled
        if self.output_config.get('generate_recommendations', True):
            logger.debug("Generating recommendations")
            results['recommendations'] = self.generate_recommendations(results)

        # Calculate overall risk score
        results['overall_risk_score'] = self._calculate_overall_risk_score(results)

        logger.info(f"Analysis complete. Overall risk score: {results['overall_risk_score']:.2f}")

        return results

    # ==================================================================
    # ALL ORIGINAL METHODS BELOW REMAIN COMPLETELY UNCHANGED
    # ==================================================================

    def classify_postures(self, angles_df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Classify postures based on maximum joint angles.

        Args:
            angles_df: DataFrame with angle time series

        Returns:
            Dictionary with posture classification counts and proportions
        """
        classifications = {
            'neutral': 0,
            'moderate': 0,
            'high': 0,
            'extreme': 0
        }

        total_frames = len(angles_df)

        if total_frames == 0:
            return {k: {'count': 0, 'proportion': 0, 'percentage': 0} for k in classifications}

        # Define key joints to monitor for overall posture
        monitor_joints = [
            'neck_angle', 'trunk_angle', 'upper_arms_angle',
            'left_elbow_angle', 'right_elbow_angle',
            'left_knee_angle', 'right_knee_angle',
            'left_hip_angle', 'right_hip_angle'
        ]

        for _, row in angles_df.iterrows():
            # Get maximum angle across monitored joints
            max_angle = 0
            for joint in monitor_joints:
                if joint in row and pd.notna(row[joint]):
                    max_angle = max(max_angle, abs(row[joint]))

            # Classify based on thresholds
            if max_angle < self.posture_classification['neutral']:
                classifications['neutral'] += 1
            elif max_angle < self.posture_classification['moderate']:
                classifications['moderate'] += 1
            elif max_angle < self.posture_classification['high']:
                classifications['high'] += 1
            else:
                classifications['extreme'] += 1

        # Convert to proportions and percentages
        for key in classifications:
            count = classifications[key]
            classifications[key] = {
                'count': count,
                'proportion': float(count / total_frames),
                'percentage': float(count / total_frames * 100)
            }

        return classifications

    def calculate_exposure_analysis(self, angles_df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Calculate exposure analysis for all joints.

        Args:
            angles_df: DataFrame with angle time series

        Returns:
            Dictionary with exposure analysis per joint
        """
        exposure = {}

        # All joints to analyze
        all_joints = ['neck', 'trunk', 'upper_arms', 'elbows', 'wrists',
                      'hips', 'knees', 'ankles']

        for joint in all_joints:
            joint_exposure = {}

            # Get joint-specific thresholds from config or use defaults
            joint_thresholds = self.angle_thresholds
            if 'exposure' in self.thresholds:
                joint_specific = self.thresholds['exposure'].get('time_above_threshold', {})
                if joint in joint_specific:
                    joint_thresholds = joint_specific[joint]

            # Calculate exposure for each threshold
            assessor = self.rula_assessor if self.rula_assessor else RiskAssessor(self.config)

            for threshold in joint_thresholds:
                exposure_index = assessor.calculate_exposure_index(
                    angles_df, joint, threshold
                )

                joint_exposure[f'>{threshold}deg'] = {
                    'exposure_index': exposure_index,
                    'risk_level': self._classify_exposure_risk(exposure_index)
                }

            # Calculate cumulative exposure
            cumulative = self._calculate_cumulative_exposure(angles_df, joint)
            if cumulative is not None:
                joint_exposure['cumulative'] = cumulative

            if joint_exposure:
                exposure[joint] = joint_exposure

        return exposure

    def _calculate_cumulative_exposure(self, angles_df: pd.DataFrame,
                                       joint: str) -> Optional[Dict]:
        """
        Calculate cumulative exposure for a joint.

        Args:
            angles_df: DataFrame with angle time series
            joint: Joint name

        Returns:
            Dictionary with cumulative exposure value and risk level, or None
        """
        # Get angle column
        if joint in ['neck', 'trunk', 'upper_arms']:
            angle_key = f'{joint}_angle'
            if angle_key not in angles_df.columns:
                return None
            angles = angles_df[angle_key].dropna().values
        else:
            # For bilateral joints, use the worse side
            left_key = f'left_{joint}_angle'
            right_key = f'right_{joint}_angle'

            if left_key in angles_df.columns and right_key in angles_df.columns:
                left_angles = angles_df[left_key].dropna().values
                right_angles = angles_df[right_key].dropna().values

                if len(left_angles) > 0 and len(right_angles) > 0:
                    # Take element-wise maximum if same length
                    if len(left_angles) == len(right_angles):
                        angles = np.maximum(left_angles, right_angles)
                    else:
                        # Otherwise use the longer array with max of means
                        if len(left_angles) > len(right_angles):
                            angles = np.maximum(left_angles, np.mean(right_angles))
                        else:
                            angles = np.maximum(np.mean(left_angles), right_angles)
                elif len(left_angles) > 0:
                    angles = left_angles
                elif len(right_angles) > 0:
                    angles = right_angles
                else:
                    return None
            elif left_key in angles_df.columns:
                angles = angles_df[left_key].dropna().values
            elif right_key in angles_df.columns:
                angles = angles_df[right_key].dropna().values
            else:
                return None

        if len(angles) == 0:
            return None

        # Get neutral angle from config
        neutral_angle = self.exposure_config.get('cumulative', {}).get('neutral_angle', 20)
        max_risk_angle = self.exposure_config.get('cumulative', {}).get('max_risk_angle', 45)

        # Calculate cumulative exposure using trapezoidal integration
        try:
            from scipy.integrate import trapezoid
            exposure_above = np.maximum(angles - neutral_angle, 0)
            cumulative_exposure = trapezoid(exposure_above) / len(angles)
        except:
            # Fallback to simple average
            cumulative_exposure = np.mean(np.maximum(angles - neutral_angle, 0))

        # Normalize and classify risk
        normalized_exposure = min(cumulative_exposure / max_risk_angle, 1.0)

        return {
            'value': float(cumulative_exposure),
            'normalized': float(normalized_exposure),
            'risk_level': self._classify_exposure_risk(normalized_exposure)
        }

    def _classify_exposure_risk(self, exposure_index: float) -> str:
        """
        Classify exposure risk level.

        Args:
            exposure_index: Exposure index (0-1 scale)

        Returns:
            Risk level string
        """
        if exposure_index < 0.1:
            return 'negligible'
        elif exposure_index < 0.3:
            return 'low'
        elif exposure_index < 0.6:
            return 'moderate'
        elif exposure_index < 0.9:
            return 'high'
        else:
            return 'very_high'

    def analyze_movement(self, angles_df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Analyze movement characteristics for all joints.

        Args:
            angles_df: DataFrame with angle time series

        Returns:
            Dictionary with movement analysis results
        """
        movement = {
            'velocity_stats': {},
            'frequency_analysis': {},
            'smoothness_metrics': {}
        }

        fps = self._estimate_fps(angles_df)

        # Analyze each joint
        for joint in self._get_all_joints():
            angle_key = f'{joint}_angle'
            velocity_key = f'{joint}_angle_velocity'

            if angle_key not in angles_df.columns:
                continue

            angles = angles_df[angle_key].dropna().values
            if len(angles) < 2:
                continue

            # Velocity analysis
            if velocity_key in angles_df.columns:
                velocities = angles_df[velocity_key].dropna().values
                abs_velocities = np.abs(velocities)

                if len(velocities) > 0:
                    # Calculate velocity statistics
                    movement['velocity_stats'][joint] = {
                        'mean_velocity': float(np.mean(abs_velocities)),
                        'median_velocity': float(np.median(abs_velocities)),
                        'max_velocity': float(np.max(abs_velocities)),
                        'p90_velocity': float(np.percentile(abs_velocities, 90)),
                        'p95_velocity': float(np.percentile(abs_velocities, 95)),
                        'velocity_variability': float(np.std(abs_velocities))
                    }

                    # Classify velocity risk
                    movement['velocity_stats'][joint]['risk_classification'] = \
                        self._classify_velocity_risk(joint, abs_velocities)

            # Frequency analysis (movements per minute)
            movement_freq = self._calculate_movement_frequency(angles, fps)
            if movement_freq > 0:
                movement['frequency_analysis'][joint] = {
                    'movements_per_minute': movement_freq,
                    'risk_level': self._classify_frequency_risk(movement_freq)
                }

            # Smoothness analysis
            if len(angles) > 10:
                smoothness = self._calculate_smoothness(angles)
                movement['smoothness_metrics'][joint] = {
                    'smoothness_score': smoothness,
                    'interpretation': self._interpret_smoothness(smoothness)
                }

        return movement

    def _classify_velocity_risk(self, joint: str, velocities: np.ndarray) -> Dict:
        """
        Classify velocity risk based on thresholds.

        Args:
            joint: Joint name
            velocities: Array of absolute velocities

        Returns:
            Risk classification dictionary
        """
        # Get joint-specific thresholds
        joint_risk = self.velocity_risk.get(joint, {})

        # Default thresholds if not found
        slow_thresh = joint_risk.get('slow', 15)
        if isinstance(slow_thresh, (list, tuple)):
            slow_thresh = slow_thresh[1] if len(slow_thresh) > 1 else 15

        moderate_thresh = joint_risk.get('moderate', 30)
        if isinstance(moderate_thresh, (list, tuple)):
            moderate_thresh = moderate_thresh[1] if len(moderate_thresh) > 1 else 30

        # Calculate time in each category
        time_slow = np.sum(velocities <= slow_thresh) / len(velocities)
        time_moderate = np.sum((velocities > slow_thresh) & (velocities <= moderate_thresh)) / len(velocities)
        time_fast = np.sum(velocities > moderate_thresh) / len(velocities)

        # Determine overall risk level
        if time_fast > 0.2:
            level = 'high'
        elif time_moderate > 0.3:
            level = 'moderate'
        else:
            level = 'low'

        return {
            'level': level,
            'time_slow': float(time_slow),
            'time_moderate': float(time_moderate),
            'time_fast': float(time_fast)
        }

    def _calculate_movement_frequency(self, angles: np.ndarray, fps: float) -> float:
        """
        Calculate movement frequency (movements per minute).

        Args:
            angles: Array of angle values
            fps: Frames per second

        Returns:
            Movements per minute
        """
        if len(angles) < 10:
            return 0

        # Find peaks and valleys (direction changes)
        diff = np.diff(angles)

        # Find where velocity changes sign (movement direction changes)
        sign_changes = np.where(np.diff(np.sign(diff)) != 0)[0]

        # Filter out small movements
        significant_movements = 0
        for i in range(len(sign_changes) - 1):
            start = sign_changes[i]
            end = sign_changes[i + 1]
            if end - start > 2:  # At least 3 frames
                amplitude = np.max(angles[start:end]) - np.min(angles[start:end])
                if amplitude >= self.freq_min_amplitude:
                    significant_movements += 1

        # Convert to movements per minute
        duration_minutes = len(angles) / fps / 60
        if duration_minutes > 0:
            return significant_movements / duration_minutes
        return 0

    def _classify_frequency_risk(self, freq: float) -> str:
        """
        Classify frequency risk level.

        Args:
            freq: Movements per minute

        Returns:
            Risk level string
        """
        if freq < 2:
            return 'low'
        elif freq < 4:
            return 'moderate'
        else:
            return 'high'

    def _calculate_smoothness(self, signal: np.ndarray) -> float:
        """
        Calculate movement smoothness (lower is smoother).

        Args:
            signal: Time series signal

        Returns:
            Smoothness metric
        """
        if len(signal) < 5:
            return 0.0

        # Calculate jerk (derivative of acceleration)
        velocity = np.diff(signal)
        acceleration = np.diff(velocity)
        if len(acceleration) < 2:
            return 0.0

        jerk = np.diff(acceleration)

        # Normalized jerk squared (lower is smoother)
        signal_range = np.max(signal) - np.min(signal)
        if signal_range < 1e-6:
            return 0.0

        duration = len(signal)
        normalized_jerk = np.mean(jerk**2) * (duration**3) / (signal_range**2)

        return float(normalized_jerk)

    def _interpret_smoothness(self, smoothness: float) -> str:
        """
        Interpret smoothness score.

        Args:
            smoothness: Smoothness metric

        Returns:
            Interpretation string
        """
        if smoothness < 10:
            return 'very_smooth'
        elif smoothness < 50:
            return 'smooth'
        elif smoothness < 200:
            return 'moderate'
        elif smoothness < 500:
            return 'jerky'
        else:
            return 'very_jerky'

    def analyze_static_postures(self, angles_df: pd.DataFrame) -> Dict:
        """
        Analyze static posture periods.

        Args:
            angles_df: DataFrame with angle time series

        Returns:
            Dictionary with static posture analysis
        """
        # Get all velocity columns
        velocity_cols = [col for col in angles_df.columns if col.endswith('_angle_velocity')]

        if not velocity_cols:
            return {
                'static_periods': 0,
                'time_static': 0,
                'proportion_static': 0,
                'avg_static_duration': 0,
                'max_static_duration': 0
            }

        # Calculate maximum absolute velocity across all joints
        max_velocity = np.zeros(len(angles_df))
        for col in velocity_cols:
            velocities = np.abs(angles_df[col].values)
            # Replace NaN with infinity so they don't count as static
            velocities_clean = np.nan_to_num(velocities, nan=np.inf)
            max_velocity = np.maximum(max_velocity, velocities_clean)

        # Detect static frames
        is_static_frame = max_velocity < self.static_velocity_threshold

        # Find continuous static periods
        labeled, num_periods = ndimage.label(is_static_frame)

        # Calculate period durations
        if 'timestamp' in angles_df.columns:
            times = angles_df['timestamp'].values
            period_durations = []
            for i in range(1, num_periods + 1):
                period_frames = np.where(labeled == i)[0]
                if len(period_frames) > 0:
                    duration = times[period_frames[-1]] - times[period_frames[0]]
                    period_durations.append(duration)
        else:
            # Estimate from frame count
            fps = self._estimate_fps(angles_df)
            period_durations = []
            for i in range(1, num_periods + 1):
                period_frames = np.where(labeled == i)[0]
                if len(period_frames) > 0:
                    duration = len(period_frames) / fps
                    period_durations.append(duration)

        # Filter periods by minimum duration
        significant_periods = [d for d in period_durations if d >= self.static_min_duration]

        # Calculate time in static postures
        time_static = sum(significant_periods)
        total_time = self._calculate_duration(angles_df)

        return {
            'static_periods': len(significant_periods),
            'time_static': float(time_static),
            'proportion_static': float(time_static / total_time) if total_time > 0 else 0,
            'avg_static_duration': float(np.mean(significant_periods)) if significant_periods else 0,
            'max_static_duration': float(np.max(significant_periods)) if significant_periods else 0
        }

    def generate_risk_summary(self, angles_df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Generate comprehensive risk summary for all joints.

        Args:
            angles_df: DataFrame with angle time series

        Returns:
            Dictionary with risk summary per joint
        """
        summary = {}

        # All joints to analyze
        all_joints = self._get_all_joints()

        for joint in all_joints:
            angle_key = f'{joint}_angle'
            velocity_key = f'{joint}_angle_velocity'

            if angle_key not in angles_df.columns:
                continue

            angles = angles_df[angle_key].dropna().values

            if len(angles) == 0:
                continue

            # Basic angle statistics
            joint_summary = {
                'mean_angle': float(np.mean(angles)),
                'median_angle': float(np.median(angles)),
                'std_angle': float(np.std(angles)),
                'min_angle': float(np.min(angles)),
                'max_angle': float(np.max(angles)),
                'angular_range': float(np.max(angles) - np.min(angles)),
                'p90_angle': float(np.percentile(angles, 90)),
                'p95_angle': float(np.percentile(angles, 95))
            }

            # Calculate time above thresholds
            for thresh in [20, 30, 45, 60]:
                time_above = np.sum(angles > thresh) / len(angles)
                joint_summary[f'time_above_{thresh}'] = float(time_above)

            # Add velocity metrics if available
            if velocity_key in angles_df.columns:
                velocities = angles_df[velocity_key].dropna().values
                abs_velocities = np.abs(velocities)

                if len(velocities) > 0:
                    joint_summary.update({
                        'mean_velocity': float(np.mean(abs_velocities)),
                        'max_velocity': float(np.max(abs_velocities)),
                        'p95_velocity': float(np.percentile(abs_velocities, 95)),
                        'velocity_variability': float(np.std(abs_velocities)),
                        'time_fast_movement': float(np.sum(abs_velocities > 30) / len(velocities))
                    })

            summary[joint] = joint_summary

        # Add overall risk assessment
        summary['overall'] = self._calculate_overall_risk_from_summary(summary)

        return summary

    def _calculate_overall_risk_from_summary(self, joint_summaries: Dict) -> Dict:
        """
        Calculate overall risk score from joint summaries.

        Args:
            joint_summaries: Dictionary of joint summaries

        Returns:
            Dictionary with overall risk assessment
        """
        risk_factors = []

        for joint, summary in joint_summaries.items():
            if joint == 'overall':
                continue

            # Get joint weight
            weight = self.risk_weights.get(joint, 1.0)

            # Angle-based risk (normalized to 0-1)
            if 'p95_angle' in summary:
                angle_risk = min(summary['p95_angle'] / 90, 1.0) * weight
                risk_factors.append(angle_risk)

            # Time-based risk
            if 'time_above_45' in summary:
                time_risk = summary['time_above_45'] * weight
                risk_factors.append(time_risk)

            # Velocity-based risk
            if 'time_fast_movement' in summary:
                risk_factors.append(summary['time_fast_movement'] * weight)

        if risk_factors:
            overall_risk = np.mean(risk_factors)

            if overall_risk < 0.2:
                risk_level = 'low'
                action = 'No action required'
            elif overall_risk < 0.4:
                risk_level = 'moderate'
                action = 'Monitor and consider improvements'
            elif overall_risk < 0.6:
                risk_level = 'high'
                action = 'Investigate and implement changes soon'
            else:
                risk_level = 'very_high'
                action = 'Immediate action required'
        else:
            overall_risk = 0.0
            risk_level = 'low'
            action = 'Insufficient data for assessment'

        return {
            'score': float(overall_risk),
            'level': risk_level,
            'action': action,
            'factors_considered': len(risk_factors)
        }

    def calculate_time_series_stats(self, angles_df: pd.DataFrame) -> Dict[str, Dict]:
        """
        Calculate comprehensive time series statistics for all joints.

        Args:
            angles_df: DataFrame with angle time series

        Returns:
            Dictionary with time series statistics per joint
        """
        stats = {}

        for joint in self._get_all_joints():
            angle_key = f'{joint}_angle'
            if angle_key not in angles_df.columns:
                continue

            angles = angles_df[angle_key].dropna().values
            if len(angles) == 0:
                continue

            # Basic statistics
            joint_stats = {
                'count': len(angles),
                'mean': float(np.mean(angles)),
                'std': float(np.std(angles)),
                'min': float(np.min(angles)),
                'max': float(np.max(angles)),
                'range': float(np.max(angles) - np.min(angles)),
                'q1': float(np.percentile(angles, 25)),
                'median': float(np.median(angles)),
                'q3': float(np.percentile(angles, 75)),
                'iqr': float(np.percentile(angles, 75) - np.percentile(angles, 25))
            }

            # Add requested percentiles
            for p in self.percentile_levels:
                joint_stats[f'p{p}'] = float(np.percentile(angles, p))

            # Calculate time above thresholds
            for thresh in self.angle_thresholds:
                time_above = np.sum(angles > thresh) / len(angles)
                joint_stats[f'time_above_{thresh}'] = float(time_above)

            stats[joint] = joint_stats

        return stats

    def generate_recommendations(self, analysis_results: Dict) -> List[str]:
        """
        Generate ergonomic recommendations based on analysis.

        Args:
            analysis_results: Results from analyze_angles_data()

        Returns:
            List of prioritized recommendation strings
        """
        recommendations = []

        # Priority levels for sorting
        priority_keywords = {
            'IMMEDIATE': 1,
            'URGENT': 1,
            'HIGH': 2,
            'INVESTIGATION': 3,
            'MONITOR': 4,
            'CONSIDER': 5
        }

        # NEW: Check research analysis action levels first (highest priority)
        if 'research_analysis' in analysis_results:
            research = analysis_results['research_analysis']
            if 'action_level_flags' in research:
                flags = research['action_level_flags']

                if flags.get('arm_60_exceeded', False):
                    recommendations.append(
                        "IMMEDIATE ACTION: Arm elevation >60° exceeds recommended action level (>10% of workday). "
                        "Redesign work to lower arm positions and provide adjustable workstations."
                    )

                if flags.get('arm_30_exceeded', False):
                    recommendations.append(
                        "HIGH PRIORITY: Arm elevation >30° exceeds recommended action level (>50% of workday). "
                        "Implement task rotation and raise awareness of arm positioning."
                    )

                if flags.get('trunk_45_exceeded', False):
                    recommendations.append(
                        "HIGH PRIORITY: Trunk flexion >45° exceeds recommended action level (>1 hour/day). "
                        "Provide lift assists and review work methods to reduce forward bending."
                    )

                if flags.get('arm_velocity_exceeded', False):
                    recommendations.append(
                        "INVESTIGATION NEEDED: Arm movement velocity exceeds recommended level. "
                        "Review work pace and consider task automation for high-speed movements."
                    )

        # Check RULA analysis
        if 'rula_analysis' in analysis_results:
            rula = analysis_results['rula_analysis']
            if rula.get('time_changes_needed', 0) > 0.2:
                recommendations.append(
                    "IMMEDIATE ACTION: Implement postural adjustments - High RULA scores indicate significant "
                    "ergonomic risk requiring intervention."
                )
            elif rula.get('time_investigation', 0) > 0.3:
                recommendations.append(
                    "INVESTIGATION NEEDED: RULA scores indicate moderate risk in upper limbs. "
                    "Review work methods and consider ergonomic improvements."
                )

        # Check REBA analysis
        if 'reba_analysis' in analysis_results:
            reba = analysis_results['reba_analysis']
            if 'risk_level_distribution' in reba:
                high_risk = reba['risk_level_distribution'].get('high', {}).get('percentage', 0)
                very_high = reba['risk_level_distribution'].get('very_high', {}).get('percentage', 0)

                if very_high > 5:
                    recommendations.append(
                        "URGENT INTERVENTION REQUIRED: Very high REBA risk levels detected for entire body. "
                        "Immediate ergonomic assessment and workplace redesign needed."
                    )
                elif high_risk > 15:
                    recommendations.append(
                        "HIGH RISK: Significant whole-body postural issues detected. "
                        "Schedule comprehensive ergonomic assessment and training."
                    )

        # Check RAMP analysis
        if 'ramp_analysis' in analysis_results:
            ramp = analysis_results['ramp_analysis']
            if ramp.get('time_by_risk_level', {}).get('urgent_action', 0) > 0.1:
                recommendations.append(
                    "RAMP INDICATES URGENT ACTION: More than 10% of time spent in high/very high risk postures. "
                    "Immediate workplace modifications required."
                )

        # Joint-specific recommendations from exposure analysis
        if 'exposure_analysis' in analysis_results:
            exposure = analysis_results['exposure_analysis']

            for joint, joint_exposure in exposure.items():
                for threshold, data in joint_exposure.items():
                    if isinstance(data, dict) and data.get('risk_level') in ['high', 'very_high']:
                        if joint == 'neck':
                            recommendations.append(
                                f"NECK RISK: Prolonged neck {threshold.replace('>', '').replace('deg', '')}° "
                                f"flexion detected. Adjust monitor height or task positioning."
                            )
                        elif joint == 'trunk':
                            recommendations.append(
                                f"TRUNK RISK: Extended periods of trunk flexion >{threshold.replace('>', '').replace('deg', '')}°. "
                                f"Consider lift assists or task redesign."
                            )
                        elif joint == 'upper_arms' or joint == 'shoulders':
                            recommendations.append(
                                f"SHOULDER RISK: Sustained arm elevation >{threshold.replace('>', '').replace('deg', '')}°. "
                                f"Lower work surfaces or use supports."
                            )
                        elif joint == 'elbows':
                            recommendations.append(
                                f"ELBOW RISK: Awkward elbow postures detected. Review tool positioning and work height."
                            )
                        elif joint == 'wrists':
                            recommendations.append(
                                f"WRIST RISK: Deviated wrist postures observed. Consider ergonomic tools and neutral wrist positioning."
                            )
                        elif joint in ['hips', 'knees', 'ankles']:
                            recommendations.append(
                                f"LOWER BODY RISK: Prolonged awkward {joint} postures detected. "
                                f"Review standing/sitting arrangements and provide anti-fatigue mats if standing."
                            )

        # Movement-based recommendations
        if 'movement_analysis' in analysis_results:
            movement = analysis_results['movement_analysis']

            # Check for high frequency movements
            for joint, freq_data in movement.get('frequency_analysis', {}).items():
                if freq_data.get('risk_level') == 'high':
                    recommendations.append(
                        f"HIGH MOVEMENT FREQUENCY: {joint} shows repetitive movements "
                        f"({freq_data['movements_per_minute']:.1f}/min). Consider task rotation to reduce repetition."
                    )

            # Check for jerky movements
            for joint, smooth_data in movement.get('smoothness_metrics', {}).items():
                if smooth_data.get('interpretation') in ['jerky', 'very_jerky']:
                    recommendations.append(
                        f"JERKY MOVEMENTS: {joint} movements are not smooth. "
                        f"Review work technique and consider training on smooth motion patterns."
                    )

        # Static posture recommendations
        if 'static_posture_analysis' in analysis_results:
            static = analysis_results['static_posture_analysis']
            if static.get('proportion_static', 0) > 0.3:
                recommendations.append(
                    f"PROLONGED STATIC POSTURES: {static['proportion_static']*100:.1f}% of time in static postures. "
                    f"Implement micro-breaks every 20-30 minutes."
                )

        # Posture classification recommendations
        if 'posture_classification' in analysis_results:
            posture = analysis_results['posture_classification']
            if posture.get('extreme', {}).get('percentage', 0) > 10:
                recommendations.append(
                    f"EXTREME POSTURES: {posture['extreme']['percentage']:.1f}% of time in extreme postures. "
                    "Implement job rotation and task variation to reduce exposure."
                )
            if posture.get('high', {}).get('percentage', 0) > 30:
                recommendations.append(
                    f"HIGH-RISK POSTURES: {posture['high']['percentage']:.1f}% of time in high-risk positions. "
                    "Provide adjustable workstations and ergonomic training."
                )

        # Overall risk recommendation
        if 'overall_risk_score' in analysis_results:
            risk_score = analysis_results['overall_risk_score']
            if risk_score > 0.6:
                recommendations.append(
                    f"OVERALL RISK LEVEL: HIGH ({risk_score:.2f}). Comprehensive ergonomic intervention required."
                )
            elif risk_score > 0.4:
                recommendations.append(
                    f"OVERALL RISK LEVEL: MODERATE ({risk_score:.2f}). Monitor and implement improvements gradually."
                )

        # Add general wellness recommendations (always include these)
        general_recs = [
            "MICROBREAKS: Implement frequent micro-breaks (30-60 seconds every 20-30 minutes).",
            "STRETCHING: Incorporate stretching exercises for affected body regions.",
            "WORKSTATION ADJUSTMENT: Ensure workstations are properly adjusted to individual anthropometry.",
            "TASK VARIETY: Rotate between different tasks to vary physical demands.",
            "POSTURE AWARENESS: Maintain awareness of neutral postures throughout the workday."
        ]

        for rec in general_recs:
            if rec not in recommendations:
                recommendations.append(rec)

        # Remove duplicates and sort by priority
        unique_recommendations = []
        seen = set()

        for rec in recommendations:
            if rec not in seen:
                seen.add(rec)
                unique_recommendations.append(rec)

        # Sort by priority (keywords at beginning)
        def priority_score(rec):
            for keyword, score in priority_keywords.items():
                if keyword in rec.upper():
                    return score
            return 6  # Lowest priority

        unique_recommendations.sort(key=priority_score)

        return unique_recommendations[:15]  # Limit to top 15 recommendations

    def _calculate_overall_risk_score(self, results: Dict) -> float:
        """
        Calculate overall risk score combining all assessment methods.

        Args:
            results: Complete analysis results

        Returns:
            Overall risk score (0-1)
        """
        risk_scores = []
        weights = []

        # NEW: Add research analysis risk
        if 'research_analysis' in results:
            research = results['research_analysis']
            if 'summary' in research:
                # Use arm and trunk exceedances as risk indicators
                arm_60_risk = research['summary'].get('arm_time_above_60', 0) / 100.0
                trunk_45_risk = research['summary'].get('trunk_time_above_45', 0) / 100.0
                research_risk = max(arm_60_risk, trunk_45_risk)
                risk_scores.append(research_risk)
                weights.append(1.5)  # High weight for research metrics

        # Add RULA risk
        if 'rula_analysis' in results:
            rula = results['rula_analysis']
            if rula.get('mean_score', 0) > 0:
                # Normalize RULA (1-7) to 0-1
                rula_risk = (rula['mean_score'] - 1) / 6
                risk_scores.append(rula_risk)
                weights.append(1.5)  # Higher weight for established method

        # Add REBA risk
        if 'reba_analysis' in results:
            reba = results['reba_analysis']
            if reba.get('mean_score', 0) > 0:
                # Normalize REBA (1-15) to 0-1
                reba_risk = (reba['mean_score'] - 1) / 14
                risk_scores.append(reba_risk)
                weights.append(1.5)

        # Add RAMP risk
        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']
            if ramp.get('mean_score', 0) > 0:
                # RAMP already 1-5, normalize to 0-1
                ramp_risk = (ramp['mean_score'] - 1) / 4
                risk_scores.append(ramp_risk)
                weights.append(1.5)

        # Add posture classification risk
        if 'posture_classification' in results:
            posture = results['posture_classification']
            extreme_pct = posture.get('extreme', {}).get('proportion', 0)
            high_pct = posture.get('high', {}).get('proportion', 0)
            posture_risk = (extreme_pct * 1.0 + high_pct * 0.7)
            risk_scores.append(min(posture_risk, 1.0))
            weights.append(1.0)

        # Add exposure risk
        if 'exposure_analysis' in results:
            exposure = results['exposure_analysis']
            exposure_risks = []
            for joint, data in exposure.items():
                for key, value in data.items():
                    if isinstance(value, dict) and 'risk_level' in value:
                        risk_map = {'negligible': 0.1, 'low': 0.3,
                                  'moderate': 0.6, 'high': 0.8, 'very_high': 1.0}
                        exposure_risks.append(risk_map.get(value['risk_level'], 0))

            if exposure_risks:
                risk_scores.append(np.mean(exposure_risks))
                weights.append(1.0)

        # Add static posture risk
        if 'static_posture_analysis' in results:
            static = results['static_posture_analysis']
            static_risk = static.get('proportion_static', 0)
            risk_scores.append(min(static_risk, 1.0))
            weights.append(0.8)  # Lower weight for static posture

        if risk_scores and weights:
            # Weighted average
            weighted_risk = np.average(risk_scores, weights=weights[:len(risk_scores)])
            return float(np.clip(weighted_risk, 0, 1))
        elif risk_scores:
            return float(np.mean(risk_scores))

        return 0.5  # Default moderate risk

    def _get_all_joints(self) -> List[str]:
        """
        Get list of all possible joints.

        Returns:
            List of joint names
        """
        return [
            'neck', 'trunk', 'upper_arms',
            'left_shoulder', 'right_shoulder',
            'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist',
            'left_hip', 'right_hip',
            'left_knee', 'right_knee',
            'left_ankle', 'right_ankle'
        ]

    def _estimate_fps(self, df: pd.DataFrame) -> float:
        """
        Estimate frames per second from timestamp data.

        Args:
            df: DataFrame with timestamps

        Returns:
            Estimated FPS
        """
        if 'timestamp' in df.columns and len(df) > 1:
            time_diff = df['timestamp'].diff().median()
            if time_diff and time_diff > 0:
                return float(1.0 / time_diff)
        return float(self.config.get('system', {}).get('fps', 30.0))

    def _calculate_duration(self, df: pd.DataFrame) -> float:
        """
        Calculate total duration of analysis.

        Args:
            df: DataFrame with timestamps

        Returns:
            Duration in seconds
        """
        if 'timestamp' in df.columns and len(df) > 1:
            return float(df['timestamp'].iloc[-1] - df['timestamp'].iloc[0])
        return float(len(df) / self._estimate_fps(df))

    def _get_analyzed_joints(self, angles_df: pd.DataFrame) -> List[str]:
        """
        Get list of joints that were successfully analyzed.

        Args:
            angles_df: DataFrame with angle columns

        Returns:
            List of joint names
        """
        joints = []
        for col in angles_df.columns:
            if col.endswith('_angle'):
                joint = col.replace('_angle', '')
                if angles_df[col].notna().any():
                    joints.append(joint)
        return sorted(joints)