# src/frameworks/modules/hipe_module.py
"""
HIPE Research Metrics Framework
================================

Implements research-grade exposure metrics aligned with the HIPE study
and Arvidsson et al. (2021) action levels.

Key Metrics:
    - Arm elevation time above 30°, 60°, 90°
    - Trunk flexion time above 30°, 45°, 60°, 90°
    - Velocity categories (low: <2.5°/s, high: >45°/s)
    - Neutral recovery periods (>3 seconds)
    - Percentiles (P10, P50, P90)
    - Action level flags from literature

References:
    Arvidsson et al. (2021) - Action levels for prevention
    Lind et al. (2020) - RAMP development
    Forsman et al. (2022) - Velocity conversion
    HIPE Study (Lewis et al. 2024) - Occupational exposure
"""

from typing import Dict, List, Optional, Any, Tuple
import pandas as pd
import numpy as np
from datetime import datetime
import logging

from ..base import BaseFramework
from src.constants import (
    ARM_ELEVATION_THRESHOLDS,
    TRUNK_FLEXION_THRESHOLDS,
    ARM_NEUTRAL_MAX,
    TRUNK_NEUTRAL_MAX,
    VELOCITY_LOW_MAX,
    VELOCITY_HIGH_MIN,
    ACTION_LEVELS,
    RESEARCH_THRESHOLDS
)

# Setup module logger
logger = logging.getLogger(__name__)


class HIPEModule(BaseFramework):
    """
    HIPE Research Metrics Framework.

    This module implements pure research-grade exposure metrics without
    any ergonomic scoring (RULA/REBA/RAMP). It's designed to produce
    results comparable to wearable sensor studies (Wergonics).

    Example:
        >>> hipe = HIPEModule()
        >>> hipe.configure(config)
        >>> results = hipe.analyze(angles_df, velocity_df)
        >>> print(results['action_levels'])
    """

    def __init__(self):
        """Initialize HIPE framework with defaults from constants."""
        super().__init__()
        self._name = "HIPE"
        self._version = "1.1.0"  # Updated version

        # Define required angles for HIPE analysis
        self._required_angles = [
            'left_elbow_angle',
            'right_elbow_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle',
            'trunk_angle'
        ]

        # Optional angles (will be used if available)
        self._optional_angles = [
            'neck_angle',
            'left_knee_angle',
            'right_knee_angle',
            'left_hip_angle',
            'right_hip_angle'
        ]

        # HIPE-specific thresholds (will be loaded from config)
        self.arm_thresholds = ARM_ELEVATION_THRESHOLDS  # [30, 60, 90]
        self.trunk_thresholds = TRUNK_FLEXION_THRESHOLDS  # [30, 45, 60, 90]
        self.arm_neutral_max = ARM_NEUTRAL_MAX  # 20°
        self.trunk_neutral_max = TRUNK_NEUTRAL_MAX  # 20°
        self.velocity_low_max = VELOCITY_LOW_MAX  # 2.5 °/s
        self.velocity_high_min = VELOCITY_HIGH_MIN  # 45 °/s
        self.action_levels = ACTION_LEVELS

        # Recovery period parameters
        self.recovery_min_duration = 3.0  # seconds

        logger.info(f"✅ HIPE Module initialized with thresholds: "
                    f"arm={self.arm_thresholds}°, trunk={self.trunk_thresholds}°")

    @property
    def requires_velocity(self) -> bool:
        """HIPE module requires velocity data for velocity categories."""
        return True

    def _load_framework_config(self) -> None:
        """
        Load HIPE-specific configuration from self._config.

        This method is called by configure() to extract HIPE settings
        from the main configuration dictionary.
        """
        # Get research-aligned section from config
        research_config = self._config.get('research_aligned', {})

        # Override thresholds if provided in config
        if 'arm_elevation_thresholds' in research_config:
            self.arm_thresholds = research_config['arm_elevation_thresholds']
            logger.debug(f"Loaded custom arm thresholds: {self.arm_thresholds}")

        if 'trunk_flexion_thresholds' in research_config:
            self.trunk_thresholds = research_config['trunk_flexion_thresholds']
            logger.debug(f"Loaded custom trunk thresholds: {self.trunk_thresholds}")

        # Override velocity thresholds
        velocity_config = research_config.get('velocity', {})
        if 'low_max' in velocity_config:
            self.velocity_low_max = velocity_config['low_max']
        if 'high_min' in velocity_config:
            self.velocity_high_min = velocity_config['high_min']

        # Override action levels
        if 'action_levels' in research_config:
            self.action_levels.update(research_config['action_levels'])

        # Override recovery duration if specified
        if 'neutral_recovery' in research_config:
            recovery_config = research_config['neutral_recovery']
            if 'min_duration' in recovery_config:
                self.recovery_min_duration = recovery_config['min_duration']

        logger.debug(f"HIPE framework configured with custom thresholds")

    def analyze(self,
                angles_df: pd.DataFrame,
                velocity_df: Optional[pd.DataFrame] = None,
                metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Run HIPE research metrics analysis.

        Args:
            angles_df: DataFrame with angle time series
            velocity_df: Optional DataFrame with angular velocities
            metadata: Optional metadata (fps, calibration, etc.)

        Returns:
            Dictionary containing:
                - framework: Name of framework
                - version: Framework version
                - timestamp: ISO timestamp
                - metrics: All HIPE metrics
                - action_levels: Exceedance flags
                - exports: Data for CSV export
                - metadata: Analysis metadata
        """
        logger.info(f"\n{'='*60}")
        logger.info(f"🔬 Starting HIPE research analysis...")
        logger.info(f"{'='*60}")

        # Log input data info
        logger.info(f"📊 Angles DataFrame: {len(angles_df)} frames, {len(angles_df.columns)} columns")
        logger.info(f"📊 Available angle columns: {[c for c in angles_df.columns if '_angle' in c]}")

        if velocity_df is not None:
            logger.info(f"📊 Velocity DataFrame: {len(velocity_df)} frames, {len(velocity_df.columns)} columns")
            logger.info(f"📊 Available velocity columns: {list(velocity_df.columns)}")
        else:
            logger.warning("⚠️ No velocity data provided - velocity categories will be missing")

        # Validate that required angles are present
        is_valid, missing = self.validate_angles(angles_df)
        logger.info(f"✅ Validation result: is_valid={is_valid}, missing={missing}")

        if not is_valid:
            error_msg = f"Missing required angles: {missing}"
            logger.error(error_msg)
            # Return partial results with error info
            return {
                'framework': self.name,
                'version': self.version,
                'timestamp': datetime.now().isoformat(),
                'error': error_msg,
                'metrics': {},
                'action_levels': {},
                'exports': {},
                'metadata': {
                    'error': error_msg,
                    'fps': self._get_fps(angles_df, metadata),
                    'total_frames': len(angles_df),
                    'duration_seconds': len(angles_df) / self._get_fps(angles_df, metadata) if self._get_fps(angles_df, metadata) > 0 else 0,
                    'calibration_applied': metadata.get('calibration_applied', False) if metadata else False
                }
            }

        # Get FPS from metadata or estimate
        fps = self._get_fps(angles_df, metadata)
        logger.info(f"📊 Using FPS: {fps}")

        # Prepare results structure
        results = {
            'framework': self.name,
            'version': self.version,
            'timestamp': datetime.now().isoformat(),
            'metrics': {},
            'action_levels': {},
            'exports': {},
            'metadata': {
                'fps': fps,
                'total_frames': len(angles_df),
                'duration_seconds': len(angles_df) / fps if fps > 0 else 0,
                'calibration_applied': metadata.get('calibration_applied', False) if metadata else False,
                'thresholds': {
                    'arm_elevation': self.arm_thresholds,
                    'trunk_flexion': self.trunk_thresholds,
                    'velocity_low': self.velocity_low_max,
                    'velocity_high': self.velocity_high_min,
                    'action_levels': self.action_levels,
                    'recovery_min_duration': self.recovery_min_duration
                }
            }
        }

        # 1. Calculate arm elevation metrics
        logger.info("\n📊 Calculating arm elevation metrics...")
        results['metrics']['arm_elevation'] = self._calculate_arm_elevation(angles_df)

        # 2. Calculate trunk flexion metrics
        logger.info("📊 Calculating trunk flexion metrics...")
        results['metrics']['trunk_flexion'] = self._calculate_trunk_flexion(angles_df)

        # 3. Calculate velocity categories (if velocity data available)
        if velocity_df is not None and not velocity_df.empty:
            logger.info("📊 Calculating velocity categories...")
            results['metrics']['velocity_categories'] = self._calculate_velocity_categories(
                angles_df, velocity_df
            )
        else:
            logger.warning("⚠️ Velocity categories skipped - no velocity data")
            results['metrics']['velocity_categories'] = {}

        # 4. Calculate recovery metrics
        logger.info("📊 Calculating neutral recovery metrics...")
        results['metrics']['recovery'] = self._calculate_recovery_metrics(angles_df, fps)

        # 5. Calculate percentiles (including P10 for research)
        logger.info("📊 Calculating angle percentiles...")
        results['metrics']['percentiles'] = self._calculate_percentiles(angles_df)

        # 6. Check action levels
        logger.info("📊 Checking action level exceedances...")
        results['action_levels'] = self._check_action_levels(results['metrics'])

        # 7. Prepare CSV exports
        logger.info("📊 Preparing data exports...")
        results['exports'] = self._prepare_exports(results['metrics'])

        # Log summary
        self._log_results_summary(results)

        return results

    def _calculate_arm_elevation(self, angles_df: pd.DataFrame) -> Dict[str, Dict[int, float]]:
        """
        Calculate time spent above arm elevation thresholds.

        For each arm joint, computes percentage of time above each threshold
        (30°, 60°, 90° by default).

        Args:
            angles_df: DataFrame with angle data

        Returns:
            Dictionary mapping joint names to threshold percentages
        """
        arm_joints = [
            'left_elbow_angle',
            'right_elbow_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle'
        ]

        arm_elevation = {}
        logger.debug("=" * 40)
        logger.debug("Arm Elevation Calculations:")
        logger.debug("=" * 40)

        for joint in arm_joints:
            if joint in angles_df.columns:
                # Get valid angles (drop NaN)
                angles = angles_df[joint].dropna()

                if len(angles) == 0:
                    logger.warning(f"  No valid data for {joint}")
                    continue

                total_frames = len(angles)
                logger.debug(f"\n  {joint}: {total_frames} frames")

                # Calculate percentage above each threshold
                thresholds = {}
                for thresh in self.arm_thresholds:
                    frames_above = (angles > thresh).sum()
                    percentage = (frames_above / total_frames) * 100.0
                    thresholds[int(thresh)] = round(percentage, 2)

                    logger.debug(f"    >{thresh}°: {percentage:.1f}% ({frames_above}/{total_frames} frames)")

                arm_elevation[joint] = thresholds
            else:
                logger.debug(f"  {joint} not found in DataFrame")

        return arm_elevation

    def _calculate_trunk_flexion(self, angles_df: pd.DataFrame) -> Dict[int, float]:
        """
        Calculate time spent above trunk flexion thresholds.

        Computes percentage of time above each threshold
        (30°, 45°, 60°, 90° by default).

        Args:
            angles_df: DataFrame with angle data

        Returns:
            Dictionary mapping thresholds to percentages
        """
        if 'trunk_angle' not in angles_df.columns:
            logger.warning("Trunk angle not available")
            return {}

        # Get valid trunk angles
        trunk_angles = angles_df['trunk_angle'].dropna()

        if len(trunk_angles) == 0:
            logger.warning("No valid trunk angle data")
            return {}

        total_frames = len(trunk_angles)
        logger.debug("=" * 40)
        logger.debug("Trunk Flexion Calculations:")
        logger.debug("=" * 40)
        logger.debug(f"  Trunk: {total_frames} frames")

        # Calculate percentage above each threshold
        trunk_flexion = {}
        for thresh in self.trunk_thresholds:
            frames_above = (trunk_angles > thresh).sum()
            percentage = (frames_above / total_frames) * 100.0
            trunk_flexion[int(thresh)] = round(percentage, 2)

            logger.debug(f"    >{thresh}°: {percentage:.1f}% ({frames_above}/{total_frames} frames)")

        return trunk_flexion

    def _calculate_velocity_categories(self,
                                       angles_df: pd.DataFrame,
                                       velocity_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """
        Categorize movement velocities into low/medium/high.

        Low: < 2.5°/s (static postures)
        Medium: 2.5-45°/s (normal movements)
        High: > 45°/s (fast, jerky movements)

        Args:
            angles_df: DataFrame with angle data
            velocity_df: DataFrame with angular velocities

        Returns:
            Dictionary mapping joints to velocity category percentages
        """
        logger.info("=" * 50)
        logger.info("VELOCITY CATEGORIES CALCULATION")
        logger.info("=" * 50)

        # Log what velocity columns are available
        logger.info(f"Velocity columns available: {list(velocity_df.columns)}")
        logger.info(f"Velocity thresholds: low<{self.velocity_low_max}°/s, high>{self.velocity_high_min}°/s")

        # Joints to analyze for velocity (arm joints primarily)
        arm_joints = [
            'left_elbow_angle',
            'right_elbow_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle'
        ]

        velocity_categories = {}

        for joint in arm_joints:
            if joint not in angles_df.columns:
                logger.debug(f"Joint {joint} not in angles_df, skipping")
                continue

            logger.info(f"\nProcessing joint: {joint}")

            # The standard velocity column name should be {joint}_velocity
            # This is what biomechanics.py now produces
            vel_col = f"{joint}_velocity"

            if vel_col not in velocity_df.columns:
                logger.warning(f"  ❌ Velocity column '{vel_col}' not found")
                logger.info(f"  Available columns: {list(velocity_df.columns)}")
                continue

            # Get velocities
            velocities = velocity_df[vel_col].dropna()

            if len(velocities) == 0:
                logger.warning(f"  ❌ No valid velocity data for {joint}")
                continue

            # Log velocity statistics
            logger.info(f"  ✅ Found {len(velocities)} velocity samples")
            logger.info(f"  Velocity stats - min: {velocities.min():.2f}°/s, "
                        f"max: {velocities.max():.2f}°/s, "
                        f"mean: {velocities.mean():.2f}°/s")

            # Use absolute velocities for categorization
            abs_velocities = velocities.abs()
            total = len(abs_velocities)

            # Categorize
            low_count = (abs_velocities < self.velocity_low_max).sum()
            high_count = (abs_velocities > self.velocity_high_min).sum()
            medium_count = total - low_count - high_count

            # Calculate percentages
            low_pct = round((low_count / total) * 100, 2)
            medium_pct = round((medium_count / total) * 100, 2)
            high_pct = round((high_count / total) * 100, 2)

            logger.info(f"  Counts - low: {low_count}, medium: {medium_count}, high: {high_count}")
            logger.info(f"  Percentages - low: {low_pct}%, medium: {medium_pct}%, high: {high_pct}%")

            # Verify percentages sum to 100
            total_pct = low_pct + medium_pct + high_pct
            if abs(total_pct - 100) > 0.1:
                logger.warning(f"  ⚠️ Percentages sum to {total_pct}%, adjusting...")
                # Normalize to 100
                scale = 100 / total_pct
                low_pct = round(low_pct * scale, 2)
                medium_pct = round(medium_pct * scale, 2)
                high_pct = round(high_pct * scale, 2)

            velocity_categories[joint] = {
                'low': low_pct,
                'medium': medium_pct,
                'high': high_pct
            }

        if not velocity_categories:
            logger.warning("❌ No velocity categories could be calculated!")
            # Check if we have any velocity data at all
            if not velocity_df.empty:
                logger.info("Velocity data exists but no matching joints found.")
                logger.info(f"Available velocity columns: {list(velocity_df.columns)}")
                logger.info(f"Expected format: [joint]_velocity (e.g., left_elbow_angle_velocity)")
        else:
            logger.info(f"\n✅ Successfully calculated velocity categories for {len(velocity_categories)} joints")

        return velocity_categories

    def _calculate_recovery_metrics(self,
                                    angles_df: pd.DataFrame,
                                    fps: float) -> Dict[str, Dict[str, float]]:
        """
        Calculate neutral posture recovery metrics.

        Identifies periods where joints return to neutral posture
        (<20° for arms, <20° for trunk) for at least 3 seconds.

        Args:
            angles_df: DataFrame with angle data
            fps: Frames per second

        Returns:
            Dictionary mapping joints to recovery metrics
        """
        # Joints to analyze for recovery
        recovery_joints = [
            'left_elbow_angle',
            'right_elbow_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle',
            'trunk_angle'
        ]

        recovery_metrics = {}
        min_duration_frames = int(self.recovery_min_duration * fps)

        logger.debug("=" * 40)
        logger.debug("Recovery Metrics Calculations:")
        logger.debug("=" * 40)
        logger.debug(f"Min duration: {self.recovery_min_duration}s ({min_duration_frames} frames)")

        for joint in recovery_joints:
            if joint not in angles_df.columns:
                continue

            angles = angles_df[joint].dropna()

            if len(angles) == 0:
                continue

            # Determine neutral threshold based on joint type
            if 'trunk' in joint:
                neutral_max = self.trunk_neutral_max
            else:
                neutral_max = self.arm_neutral_max

            # Find neutral periods
            is_neutral = (angles <= neutral_max).astype(int)

            # Find transitions (add 0 at boundaries to detect start/end)
            diff = np.diff(np.concatenate([[0], is_neutral.values, [0]]))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]

            # Calculate recovery periods
            recovery_periods = []

            for start, end in zip(starts, ends):
                duration_frames = end - start
                if duration_frames >= min_duration_frames:
                    recovery_periods.append(duration_frames / fps)  # Convert to seconds

            # Calculate metrics
            total_minutes = len(angles) / fps / 60.0

            if total_minutes > 0:
                freq_per_min = len(recovery_periods) / total_minutes
            else:
                freq_per_min = 0.0

            recovery_metrics[joint] = {
                'frequency_per_minute': round(freq_per_min, 2),
                'total_recovery_time': round(float(sum(recovery_periods)), 2),
                'avg_recovery_duration': round(float(np.mean(recovery_periods)), 2) if recovery_periods else 0.0,
                'num_recovery_periods': len(recovery_periods)
            }

            logger.debug(f"\n  {joint}:")
            logger.debug(f"    Neutral threshold: <{neutral_max}°")
            logger.debug(f"    Recovery periods: {recovery_metrics[joint]['num_recovery_periods']}")
            logger.debug(f"    Frequency: {recovery_metrics[joint]['frequency_per_minute']:.2f}/min")
            logger.debug(f"    Total time: {recovery_metrics[joint]['total_recovery_time']:.1f}s")

        return recovery_metrics

    def _calculate_percentiles(self, angles_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """
        Calculate angle percentiles including P10 for research.

        Args:
            angles_df: DataFrame with angle data

        Returns:
            Dictionary mapping joints to percentile values
        """
        # Joints to analyze
        percentile_joints = [
            'left_elbow_angle',
            'right_elbow_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle',
            'trunk_angle',
            'neck_angle',
            'left_knee_angle',
            'right_knee_angle'
        ]

        percentiles = {}
        percentile_values = [10, 50, 90]  # P10, P50, P90 for research

        logger.debug("=" * 40)
        logger.debug("Percentile Calculations:")
        logger.debug("=" * 40)

        for joint in percentile_joints:
            if joint not in angles_df.columns:
                continue

            angles = angles_df[joint].dropna()

            if len(angles) == 0:
                continue

            joint_percentiles = {}
            for p in percentile_values:
                value = float(np.percentile(angles, p))
                joint_percentiles[f'p{p}'] = round(value, 2)

            percentiles[joint] = joint_percentiles

            logger.debug(f"\n  {joint}:")
            logger.debug(f"    P10: {joint_percentiles['p10']:.1f}°")
            logger.debug(f"    P50: {joint_percentiles['p50']:.1f}°")
            logger.debug(f"    P90: {joint_percentiles['p90']:.1f}°")

        return percentiles

    def _check_action_levels(self, metrics: Dict[str, Any]) -> Dict[str, bool]:
        """
        Check if metrics exceed recommended action levels.

        Action levels from:
            Arvidsson et al. 2021 (arms)
            Lind et al. 2020 (trunk)

        Args:
            metrics: Dictionary of calculated metrics

        Returns:
            Dictionary of boolean flags for exceeded action levels
        """
        flags = {}
        logger.debug("=" * 40)
        logger.debug("Action Level Checks:")
        logger.debug("=" * 40)

        # Check arm elevation action levels
        arm_elevation = metrics.get('arm_elevation', {})
        for joint, thresholds in arm_elevation.items():
            # Arm >30° for >50% of workday
            if thresholds.get(30, 0) > self.action_levels['arm_30_exceed']:
                flags[f"{joint}_30_exceeded"] = True
                logger.info(f"  ⚠️ {joint}: >30° EXCEEDS action level "
                            f"({thresholds[30]:.1f}% > {self.action_levels['arm_30_exceed']}%)")
            else:
                logger.debug(f"  ✓ {joint}: >30° within limits ({thresholds.get(30, 0):.1f}%)")

            # Arm >60° for >10% of workday
            if thresholds.get(60, 0) > self.action_levels['arm_60_exceed']:
                flags[f"{joint}_60_exceeded"] = True
                logger.info(f"  ⚠️ {joint}: >60° EXCEEDS action level "
                            f"({thresholds[60]:.1f}% > {self.action_levels['arm_60_exceed']}%)")
            else:
                logger.debug(f"  ✓ {joint}: >60° within limits ({thresholds.get(60, 0):.1f}%)")

        # Check trunk flexion action level
        trunk_flexion = metrics.get('trunk_flexion', {})
        trunk_45 = trunk_flexion.get(45, 0)
        if trunk_45 > self.action_levels['trunk_45_exceed']:
            flags['trunk_45_exceeded'] = True
            logger.info(f"  ⚠️ Trunk: >45° EXCEEDS action level "
                        f"({trunk_45:.1f}% > {self.action_levels['trunk_45_exceed']}%)")
        else:
            logger.debug(f"  ✓ Trunk: >45° within limits ({trunk_45:.1f}%)")

        return flags

    def _prepare_exports(self, metrics: Dict[str, Any]) -> Dict[str, List[Dict]]:
        """
        Prepare data for CSV export (for statistics software).

        Args:
            metrics: Dictionary of calculated metrics

        Returns:
            Dictionary with export-ready data structures
        """
        exports = {}
        logger.debug("=" * 40)
        logger.debug("Preparing CSV Exports:")
        logger.debug("=" * 40)

        # Export arm elevation data
        if 'arm_elevation' in metrics and metrics['arm_elevation']:
            arm_data = []
            for joint, thresholds in metrics['arm_elevation'].items():
                row = {'joint': joint.replace('_angle', '')}
                for thresh, value in thresholds.items():
                    row[f'time_{thresh}'] = value
                arm_data.append(row)
            exports['arm_elevation'] = arm_data
            logger.debug(f"  ✓ Prepared arm elevation export ({len(arm_data)} rows)")

        # Export trunk flexion data
        if 'trunk_flexion' in metrics and metrics['trunk_flexion']:
            trunk_data = [{'joint': 'trunk', **metrics['trunk_flexion']}]
            exports['trunk_flexion'] = trunk_data
            logger.debug(f"  ✓ Prepared trunk flexion export")

        # Export velocity categories
        if 'velocity_categories' in metrics and metrics['velocity_categories']:
            vel_data = []
            for joint, categories in metrics['velocity_categories'].items():
                row = {'joint': joint.replace('_angle', '')}
                row.update(categories)
                vel_data.append(row)
            exports['velocity_categories'] = vel_data
            logger.debug(f"  ✓ Prepared velocity categories export ({len(vel_data)} rows)")

        # Export recovery metrics
        if 'recovery' in metrics and metrics['recovery']:
            recovery_data = []
            for joint, recovery in metrics['recovery'].items():
                row = {'joint': joint.replace('_angle', '')}
                row.update(recovery)
                recovery_data.append(row)
            exports['recovery'] = recovery_data
            logger.debug(f"  ✓ Prepared recovery metrics export ({len(recovery_data)} rows)")

        return exports

    def _get_fps(self, angles_df: pd.DataFrame, metadata: Optional[Dict] = None) -> float:
        """
        Get frames per second from metadata or estimate from timestamps.

        Args:
            angles_df: DataFrame with angle data
            metadata: Optional metadata dictionary

        Returns:
            Frames per second
        """
        # Try to get from metadata first
        if metadata and 'fps' in metadata:
            return metadata['fps']

        # Try to estimate from timestamps
        if 'timestamp' in angles_df.columns and len(angles_df) > 1:
            time_diff = angles_df['timestamp'].diff().median()
            if time_diff and time_diff > 0:
                return float(1.0 / time_diff)

        # Default to 30 fps
        return 30.0

    def _log_results_summary(self, results: Dict[str, Any]) -> None:
        """
        Log a summary of the analysis results.

        Args:
            results: Complete results dictionary
        """
        logger.info(f"\n{'=' * 60}")
        logger.info(f"📊 HIPE Analysis Summary")
        logger.info(f"{'=' * 60}")

        # Duration info
        duration = results['metadata']['duration_seconds']
        logger.info(f"Duration: {duration:.1f} seconds ({duration / 60:.1f} minutes)")

        # Arm elevation summary
        arm_metrics = results['metrics'].get('arm_elevation', {})
        if arm_metrics:
            logger.info(f"\nArm Elevation (time above):")
            for joint, thresholds in arm_metrics.items():
                logger.info(f"  {joint:30}: "
                            f">30°: {thresholds.get(30, 0):5.1f}%, "
                            f">60°: {thresholds.get(60, 0):5.1f}%, "
                            f">90°: {thresholds.get(90, 0):5.1f}%")

        # Trunk flexion summary
        trunk_metrics = results['metrics'].get('trunk_flexion', {})
        if trunk_metrics:
            logger.info(f"\nTrunk Flexion (time above):")
            logger.info(f"  >30°: {trunk_metrics.get(30, 0):5.1f}%, "
                        f">45°: {trunk_metrics.get(45, 0):5.1f}%, "
                        f">60°: {trunk_metrics.get(60, 0):5.1f}%, "
                        f">90°: {trunk_metrics.get(90, 0):5.1f}%")

        # Velocity categories summary
        vel_metrics = results['metrics'].get('velocity_categories', {})
        if vel_metrics:
            logger.info(f"\nVelocity Categories:")
            for joint, cats in vel_metrics.items():
                logger.info(f"  {joint:30}: "
                            f"low: {cats.get('low', 0):5.1f}%, "
                            f"medium: {cats.get('medium', 0):5.1f}%, "
                            f"high: {cats.get('high', 0):5.1f}%")
        else:
            logger.info(f"\nVelocity Categories: Not calculated (no velocity data)")

        # Action level flags
        flags = results.get('action_levels', {})
        if flags:
            logger.info(f"\n⚠️  Action Level Exceedances:")
            for flag, exceeded in flags.items():
                if exceeded:
                    logger.info(f"  • {flag}")
        else:
            logger.info(f"\n✓ All action levels within limits")

        logger.info(f"{'=' * 60}")

    def get_visualization_types(self) -> List[str]:
        """
        Get list of visualization types supported by HIPE.

        Returns:
            List of visualization identifiers
        """
        return [
            'arm_elevation_exposure',
            'trunk_flexion_exposure',
            'velocity_categories',
            'recovery_metrics',
            'action_level_flags',
            'percentile_analysis'
        ]

    def get_report_sections(self) -> List[str]:
        """
        Get list of report sections provided by HIPE.

        Returns:
            List of section identifiers
        """
        return [
            'arm_elevation',
            'trunk_flexion',
            'velocity_metrics',
            'recovery_metrics',
            'action_levels',
            'percentiles'
        ]