# src/frameworks/adapters/wergonomics_adapter.py
"""
Wergonomics Industry Framework Adapter
=======================================

Industry-focused ergonomic assessment aligned with Wergonics AB methodology
and Arvidsson et al. (2021) action levels. Provides practical risk assessment
and compliance checking for workplace ergonomics.

Key Differences from HIPE:
- Industry focus (action level compliance, risk zones, practical recommendations)
- HIPE focus (research metrics, variance analysis, academic reporting)
- Same underlying metrics, different interpretation and reporting

References:
    Arvidsson et al. (2021) - Action levels for prevention
    Wergonics AB - Commercial platform methodology
    Forsman et al. (2022) - Velocity conversion
"""

from typing import Dict, List, Optional, Any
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
    ACTION_LEVELS
)

logger = logging.getLogger(__name__)


class WergonomicsAdapter(BaseFramework):
    """
    Wergonomics Industry Framework Adapter.

    Provides industry-focused ergonomic assessment with action level compliance
    checking and practical risk zone classification.

    Example:
        >>> werg = WergonomicsAdapter()
        >>> werg.configure(config)
        >>> results = werg.analyze(angles_df, velocity_df)
        >>> print(results['action_levels'])
    """

    def __init__(self):
        """Initialize Wergonomics adapter with industry-focused defaults."""
        super().__init__()
        self._name = "WERGONOMICS"
        self._version = "1.0.0"

        # Required angles for Wergonomics analysis
        # FIXED: Use segment angles (gravity-based) instead of joint angles
        # These match IMU-based measurements from Wergonomics platform
        # NOTE: Column names in DataFrame have '_angle' suffix
        self._required_angles = [
            'left_arm_elevation_angle',  # Arm elevation from vertical (0°=down, 90°=horizontal)
            'right_arm_elevation_angle',  # Arm elevation from vertical
            'trunk_inclination_angle',  # Trunk inclination from vertical (±=forward/back)
        ]

        # Optional angles
        self._optional_angles = [
            'neck_inclination_angle',  # Neck inclination from vertical
            'left_knee_angle',  # Knee flexion (joint angle)
            'right_knee_angle'  # Knee flexion (joint angle)
        ]

        # Wergonomics thresholds (same as HIPE but industry interpretation)
        self.arm_thresholds = ARM_ELEVATION_THRESHOLDS  # [30, 60, 90]
        self.trunk_thresholds = TRUNK_FLEXION_THRESHOLDS  # [30, 45, 60, 90]
        self.arm_neutral_max = ARM_NEUTRAL_MAX  # 20°
        self.trunk_neutral_max = TRUNK_NEUTRAL_MAX  # 20°
        self.velocity_low_max = VELOCITY_LOW_MAX  # 2.5 °/s
        self.velocity_high_min = VELOCITY_HIGH_MIN  # 45 °/s
        self.action_levels = ACTION_LEVELS

        # Recovery period parameters
        self.recovery_min_duration = 3.0  # seconds

        # Industry-specific risk zones
        self.risk_zones = {
            'green': {'name': 'Acceptable', 'action': 'No action required'},
            'yellow': {'name': 'Caution', 'action': 'Monitor and review'},
            'orange': {'name': 'Warning', 'action': 'Investigate and plan changes'},
            'red': {'name': 'Critical', 'action': 'Immediate action required'}
        }

        logger.info(f"✅ Wergonomics Adapter initialized (v{self._version})")

    @property
    def requires_velocity(self) -> bool:
        """Wergonomics requires velocity data for complete assessment."""
        return True

    def _load_framework_config(self) -> None:
        """Load Wergonomics-specific configuration."""
        werg_config = self._config.get('wergonomics', {})

        # Override thresholds if provided
        if 'arm_elevation_thresholds' in werg_config:
            self.arm_thresholds = werg_config['arm_elevation_thresholds']

        if 'trunk_flexion_thresholds' in werg_config:
            self.trunk_thresholds = werg_config['trunk_flexion_thresholds']

        # Override velocity thresholds
        velocity_config = werg_config.get('velocity', {})
        if 'low_max' in velocity_config:
            self.velocity_low_max = velocity_config['low_max']
        if 'high_min' in velocity_config:
            self.velocity_high_min = velocity_config['high_min']

        # Override action levels
        if 'action_levels' in werg_config:
            self.action_levels.update(werg_config['action_levels'])

        # Override recovery duration
        if 'recovery_min_duration' in werg_config:
            self.recovery_min_duration = werg_config['recovery_min_duration']

        logger.debug("Wergonomics configuration loaded")

    def analyze(self,
                angles_df: pd.DataFrame,
                velocity_df: Optional[pd.DataFrame] = None,
                metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Run Wergonomics industry-focused analysis.

        Args:
            angles_df: DataFrame with angle time series
            velocity_df: Optional DataFrame with angular velocities
            metadata: Optional metadata (fps, calibration, etc.)

        Returns:
            Dictionary containing:
                - framework: Name of framework
                - version: Framework version
                - timestamp: ISO timestamp
                - metrics: Industry-focused metrics
                - action_levels: Compliance flags
                - risk_zones: Risk zone classification
                - recommendations: Practical recommendations
                - exports: Data for reporting
                - metadata: Analysis metadata
        """
        logger.info(f"\n{'=' * 60}")
        logger.info(f"🏭 Starting Wergonomics industry analysis...")
        logger.info(f"{'=' * 60}")

        # Validate required angles
        is_valid, missing = self.validate_angles(angles_df)
        if not is_valid:
            error_msg = f"Missing required angles: {missing}"
            logger.error(error_msg)
            return {
                'framework': self.name,
                'version': self.version,
                'timestamp': datetime.now().isoformat(),
                'error': error_msg,
                'metrics': {},
                'action_levels': {},
                'risk_zones': {},
                'recommendations': [],
                'exports': {},
                'metadata': {'error': error_msg}
            }

        # Get FPS
        fps = self._get_fps(angles_df, metadata)

        # Prepare results structure
        results = {
            'framework': self.name,
            'version': self.version,
            'timestamp': datetime.now().isoformat(),
            'metrics': {},
            'action_levels': {},
            'risk_zones': {},
            'recommendations': [],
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
                    'action_levels': self.action_levels
                }
            }
        }

        # 1. Calculate arm elevation metrics
        logger.info("📊 Calculating arm elevation exposure...")
        results['metrics']['arm_elevation'] = self._calculate_arm_elevation(angles_df)

        # 2. Calculate trunk flexion metrics
        logger.info("📊 Calculating trunk flexion exposure...")
        results['metrics']['trunk_flexion'] = self._calculate_trunk_flexion(angles_df)

        # 2b. Calculate neck inclination metrics
        logger.info("📊 Calculating neck inclination exposure...")
        results['metrics']['neck_inclination'] = self._calculate_neck_inclination(angles_df)

        # 3. Calculate velocity categories
        if velocity_df is not None and not velocity_df.empty:
            logger.info("📊 Calculating velocity categories...")
            results['metrics']['velocity_categories'] = self._calculate_velocity_categories(
                angles_df, velocity_df
            )
            logger.info("📊 Calculating velocity percentiles...")
            results['metrics']['velocity_percentiles'] = self._calculate_velocity_percentiles(velocity_df)
        else:
            logger.warning("⚠️ No velocity data - velocity analysis skipped")
            results['metrics']['velocity_categories'] = {}
            results['metrics']['velocity_percentiles'] = {}

        # 4. Calculate recovery metrics
        logger.info("📊 Calculating recovery periods...")
        results['metrics']['recovery'] = self._calculate_recovery_metrics(angles_df, fps)

        # 5. Calculate percentiles
        logger.info("📊 Calculating percentiles...")
        results['metrics']['percentiles'] = self._calculate_percentiles(angles_df)

        # 6. Check action level compliance
        logger.info("📊 Checking action level compliance...")
        results['action_levels'] = self._check_action_level_compliance(results['metrics'])

        # 7. Classify risk zones (industry-specific)
        logger.info("📊 Classifying risk zones...")
        results['risk_zones'] = self._classify_risk_zones(results['metrics'], results['action_levels'])

        # 8. Generate practical recommendations
        logger.info("📊 Generating recommendations...")
        results['recommendations'] = self._generate_recommendations(
            results['metrics'], results['action_levels'], results['risk_zones']
        )

        # 9. Prepare exports
        logger.info("📊 Preparing data exports...")
        results['exports'] = self._prepare_exports(results['metrics'])

        # Log summary
        self._log_results_summary(results)

        return results

    def _calculate_arm_elevation(self, angles_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate arm elevation exposure metrics using segment angles."""
        # FIXED: Use segment angles (gravity-based arm elevation)
        # These match IMU-based measurements: 0°=hanging down, 90°=horizontal, 180°=overhead
        # NOTE: DataFrame columns have '_angle' suffix
        arm_joints = [
            'left_arm_elevation_angle',
            'right_arm_elevation_angle'
        ]

        arm_elevation = {
            'cumulative': {},  # Time ABOVE thresholds (existing)
            'bins': {}  # Time IN ranges (NEW - sums to 100%)
        }

        for joint in arm_joints:
            if joint not in angles_df.columns:
                logger.warning(f"Missing segment angle: {joint}. Ensure segment angles are calculated.")
                continue

            angles = angles_df[joint].dropna()
            if len(angles) == 0:
                continue

            total_frames = len(angles)
            
            # Calculate cumulative thresholds (existing)
            cumulative_thresholds = {}
            for thresh in self.arm_thresholds:
                frames_above = (angles > thresh).sum()
                percentage = (frames_above / total_frames) * 100.0
                cumulative_thresholds[int(thresh)] = round(percentage, 2)
            
            arm_elevation['cumulative'][joint] = cumulative_thresholds
            
            # Calculate discrete bins (NEW - sums to 100%)
            sorted_thresholds = sorted(self.arm_thresholds)
            bins = {}
            
            # First bin: 0 to first threshold
            count = ((angles >= 0) & (angles < sorted_thresholds[0])).sum()
            bins[f"0-{int(sorted_thresholds[0])}"] = round((count / total_frames) * 100, 2)
            
            # Middle bins
            for i in range(len(sorted_thresholds) - 1):
                lower = sorted_thresholds[i]
                upper = sorted_thresholds[i + 1]
                count = ((angles >= lower) & (angles < upper)).sum()
                bins[f"{int(lower)}-{int(upper)}"] = round((count / total_frames) * 100, 2)
            
            # Last bin: last threshold to infinity
            count = (angles >= sorted_thresholds[-1]).sum()
            bins[f"{int(sorted_thresholds[-1])}+"] = round((count / total_frames) * 100, 2)
            
            arm_elevation['bins'][joint] = bins
            
            logger.debug(f"{joint} cumulative: {cumulative_thresholds}")
            logger.debug(f"{joint} bins: {bins}")

        return arm_elevation

    def _calculate_neck_inclination(self, angles_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate neck inclination exposure metrics using segment angle."""
        if 'neck_inclination_angle' not in angles_df.columns:
            logger.warning("Missing neck_inclination_angle. Ensure segment angles are calculated.")
            return {'cumulative': {}, 'bins': {}}

        neck_angles = angles_df['neck_inclination_angle'].dropna()
        if len(neck_angles) == 0:
            logger.warning("neck_inclination_angle column exists but has no valid data")
            return {'cumulative': {}, 'bins': {}}

        # Neck thresholds: [20, 30, 45, 60] degrees
        neck_thresholds = [20, 30, 45, 60]
        total_frames = len(neck_angles)
        
        # Calculate cumulative thresholds (existing)
        neck_inclination_cumulative = {}
        for thresh in neck_thresholds:
            frames_above = (neck_angles.abs() > thresh).sum()  # Use abs for forward/backward
            percentage = (frames_above / total_frames) * 100.0
            neck_inclination_cumulative[int(thresh)] = round(percentage, 2)
            logger.info(f"  >{thresh}°: {frames_above} frames ({percentage:.2f}%)")
        
        # Calculate discrete bins (NEW - sums to 100%)
        sorted_thresholds = sorted(neck_thresholds)
        neck_inclination_bins = {}
        abs_neck_angles = neck_angles.abs()
        
        # First bin: 0 to first threshold
        count = ((abs_neck_angles >= 0) & (abs_neck_angles < sorted_thresholds[0])).sum()
        neck_inclination_bins[f"0-{int(sorted_thresholds[0])}"] = round((count / total_frames) * 100, 2)
        
        # Middle bins
        for i in range(len(sorted_thresholds) - 1):
            lower = sorted_thresholds[i]
            upper = sorted_thresholds[i + 1]
            count = ((abs_neck_angles >= lower) & (abs_neck_angles < upper)).sum()
            neck_inclination_bins[f"{int(lower)}-{int(upper)}"] = round((count / total_frames) * 100, 2)
        
        # Last bin: last threshold to infinity
        count = (abs_neck_angles >= sorted_thresholds[-1]).sum()
        neck_inclination_bins[f"{int(sorted_thresholds[-1])}+"] = round((count / total_frames) * 100, 2)

        logger.debug(f"Neck inclination cumulative: {neck_inclination_cumulative}")
        logger.debug(f"Neck inclination bins: {neck_inclination_bins}")
        
        return {
            'cumulative': neck_inclination_cumulative,
            'bins': neck_inclination_bins
        }

    def _calculate_trunk_flexion(self, angles_df: pd.DataFrame) -> Dict[str, Any]:
        """Calculate trunk flexion exposure metrics using segment angle."""
        # FIXED: Use segment angle (gravity-based trunk inclination)
        # Positive = forward lean, Negative = backward lean, 0° = upright
        # NOTE: DataFrame column has '_angle' suffix
        if 'trunk_inclination_angle' not in angles_df.columns:
            logger.warning("Missing trunk_inclination_angle. Ensure segment angles are calculated.")
            return {'cumulative': {}, 'bins': {}}

        trunk_angles = angles_df['trunk_inclination_angle'].dropna()
        if len(trunk_angles) == 0:
            logger.warning("trunk_inclination_angle column exists but has no valid data")
            return {'cumulative': {}, 'bins': {}}

        # DEBUG: Log trunk angle statistics
        logger.info(f"\n{'=' * 60}")
        logger.info(f"TRUNK ANGLE DEBUG INFO")
        logger.info(f"{'=' * 60}")
        logger.info(f"Total frames: {len(trunk_angles)}")
        logger.info(f"Min: {trunk_angles.min():.2f}°")
        logger.info(f"Max: {trunk_angles.max():.2f}°")
        logger.info(f"Mean: {trunk_angles.mean():.2f}°")
        logger.info(f"Median: {trunk_angles.median():.2f}°")
        logger.info(f"Std: {trunk_angles.std():.2f}°")
        logger.info(
            f"Exactly 0°: {(trunk_angles == 0).sum()} frames ({(trunk_angles == 0).sum() / len(trunk_angles) * 100:.1f}%)")
        logger.info(
            f"Negative (backward): {(trunk_angles < 0).sum()} frames ({(trunk_angles < 0).sum() / len(trunk_angles) * 100:.1f}%)")
        logger.info(
            f"Positive (forward): {(trunk_angles > 0).sum()} frames ({(trunk_angles > 0).sum() / len(trunk_angles) * 100:.1f}%)")
        logger.info(f"Between -2° and +2°: {((trunk_angles >= -2) & (trunk_angles <= 2)).sum()} frames")
        logger.info(f"First 10 values: {trunk_angles.head(10).tolist()}")
        logger.info(f"{'=' * 60}\n")

        # For trunk, we only care about forward flexion (positive angles)
        # Filter out backward lean (negative angles) for threshold analysis
        trunk_forward = trunk_angles[trunk_angles >= 0]

        if len(trunk_forward) == 0:
            logger.warning("No forward trunk flexion detected (all angles negative or zero)")
            logger.warning(f"All {len(trunk_angles)} trunk angles are < 0° (backward lean)")
            return {'cumulative': {}, 'bins': {}}

        logger.info(
            f"Forward trunk angles: {len(trunk_forward)} frames ({len(trunk_forward) / len(trunk_angles) * 100:.1f}%)")

        total_frames = len(trunk_angles)  # Use total frames for percentage
        
        # Calculate cumulative thresholds (existing)
        trunk_flexion_cumulative = {}
        for thresh in self.trunk_thresholds:
            frames_above = (trunk_forward > thresh).sum()
            percentage = (frames_above / total_frames) * 100.0
            trunk_flexion_cumulative[int(thresh)] = round(percentage, 2)
            logger.info(f"  >{thresh}°: {frames_above} frames ({percentage:.2f}%)")
        
        # Calculate discrete bins (NEW - sums to 100%)
        sorted_thresholds = sorted(self.trunk_thresholds)
        trunk_flexion_bins = {}
        
        # First bin: 0 to first threshold
        count = ((trunk_angles >= 0) & (trunk_angles < sorted_thresholds[0])).sum()
        trunk_flexion_bins[f"0-{int(sorted_thresholds[0])}"] = round((count / total_frames) * 100, 2)
        
        # Middle bins
        for i in range(len(sorted_thresholds) - 1):
            lower = sorted_thresholds[i]
            upper = sorted_thresholds[i + 1]
            count = ((trunk_angles >= lower) & (trunk_angles < upper)).sum()
            trunk_flexion_bins[f"{int(lower)}-{int(upper)}"] = round((count / total_frames) * 100, 2)
        
        # Last bin: last threshold to infinity
        count = (trunk_angles >= sorted_thresholds[-1]).sum()
        trunk_flexion_bins[f"{int(sorted_thresholds[-1])}+"] = round((count / total_frames) * 100, 2)

        logger.debug(f"Trunk flexion cumulative: {trunk_flexion_cumulative}")
        logger.debug(f"Trunk flexion bins: {trunk_flexion_bins}")
        
        return {
            'cumulative': trunk_flexion_cumulative,
            'bins': trunk_flexion_bins
        }

    def _calculate_velocity_categories(self,
                                       angles_df: pd.DataFrame,
                                       velocity_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Categorize movement velocities using segment angles."""
        # FIXED: Use segment angle velocities
        # NOTE: DataFrame columns have '_angle' suffix
        arm_joints = [
            'left_arm_elevation_angle',
            'right_arm_elevation_angle',
            'neck_inclination_angle'
        ]

        velocity_categories = {}

        for joint in arm_joints:
            if joint not in angles_df.columns:
                continue

            vel_col = f"{joint}_velocity"
            if vel_col not in velocity_df.columns:
                logger.debug(f"No velocity column for {joint}")
                continue

            velocities = velocity_df[vel_col].dropna()
            if len(velocities) == 0:
                continue

            abs_velocities = velocities.abs()
            total = len(abs_velocities)

            low_count = (abs_velocities < self.velocity_low_max).sum()
            high_count = (abs_velocities > self.velocity_high_min).sum()
            medium_count = total - low_count - high_count

            velocity_categories[joint] = {
                'low': round((low_count / total) * 100, 2),
                'medium': round((medium_count / total) * 100, 2),
                'high': round((high_count / total) * 100, 2)
            }

        return velocity_categories

    def _calculate_recovery_metrics(self,
                                    angles_df: pd.DataFrame,
                                    fps: float) -> Dict[str, Dict[str, float]]:
        """Calculate neutral posture recovery metrics using segment angles."""
        # FIXED: Use segment angles for recovery analysis
        # NOTE: DataFrame columns have '_angle' suffix
        recovery_joints = [
            'left_arm_elevation_angle',
            'right_arm_elevation_angle',
            'trunk_inclination_angle'
        ]

        recovery_metrics = {}
        min_duration_frames = int(self.recovery_min_duration * fps)

        for joint in recovery_joints:
            if joint not in angles_df.columns:
                continue

            angles = angles_df[joint].dropna()
            if len(angles) == 0:
                continue

            # For trunk inclination, neutral is near 0° (upright)
            # For arm elevation, neutral is near 0° (hanging down)
            if 'trunk' in joint:
                # Trunk: neutral is -20° to +20° (upright with slight lean)
                is_neutral = (angles.abs() <= self.trunk_neutral_max).astype(int)
            else:
                # Arms: neutral is 0° to 20° (hanging down or slightly raised)
                is_neutral = (angles <= self.arm_neutral_max).astype(int)

            diff = np.diff(np.concatenate([[0], is_neutral.values, [0]]))
            starts = np.where(diff == 1)[0]
            ends = np.where(diff == -1)[0]

            recovery_periods = []
            for start, end in zip(starts, ends):
                duration_frames = end - start
                if duration_frames >= min_duration_frames:
                    recovery_periods.append(duration_frames / fps)

            total_minutes = len(angles) / fps / 60.0
            freq_per_min = len(recovery_periods) / total_minutes if total_minutes > 0 else 0.0

            recovery_metrics[joint] = {
                'frequency_per_minute': round(freq_per_min, 2),
                'total_recovery_time': round(float(sum(recovery_periods)), 2),
                'avg_recovery_duration': round(float(np.mean(recovery_periods)), 2) if recovery_periods else 0.0,
                'num_recovery_periods': len(recovery_periods)
            }

        return recovery_metrics

    def _calculate_percentiles(self, angles_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Calculate angle percentiles using segment angles."""
        # FIXED: Use segment angles for percentile analysis
        # NOTE: DataFrame columns have '_angle' suffix
        percentile_joints = [
            'left_arm_elevation_angle',
            'right_arm_elevation_angle',
            'trunk_inclination_angle',
            'neck_inclination_angle'
        ]

        percentiles = {}
        percentile_values = [10, 50, 90]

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

        return percentiles

    def _calculate_velocity_percentiles(self, velocity_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Calculate velocity percentiles (P50, P90) for movement speed analysis."""
        arm_joints = [
            'left_arm_elevation_angle',
            'right_arm_elevation_angle',
            'neck_inclination_angle'
        ]

        velocity_percentiles = {}
        percentile_values = [50, 90]

        for joint in arm_joints:
            vel_col = f"{joint}_velocity"
            if vel_col not in velocity_df.columns:
                continue

            velocities = velocity_df[vel_col].dropna()
            if len(velocities) == 0:
                continue

            abs_velocities = velocities.abs()
            joint_percentiles = {}
            for p in percentile_values:
                value = float(np.percentile(abs_velocities, p))
                joint_percentiles[f'p{p}'] = round(value, 2)

            velocity_percentiles[joint] = joint_percentiles

        return velocity_percentiles

    def _check_action_level_compliance(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Check compliance with action levels (industry focus)."""
        compliance = {
            'compliant': True,
            'violations': [],
            'warnings': [],
            'flags': {}
        }

        # Check arm elevation (handle new structure with cumulative/bins)
        arm_elevation = metrics.get('arm_elevation', {})
        arm_cumulative = arm_elevation.get('cumulative', arm_elevation)  # Backward compatible
        
        for joint, thresholds in arm_cumulative.items():
            if joint in ['cumulative', 'bins']:  # Skip metadata keys
                continue
            # Arm >30° for >50% of workday
            if thresholds.get(30, 0) > self.action_levels['arm_30_exceed']:
                compliance['compliant'] = False
                compliance['violations'].append(f"{joint}: >30° exceeds 50% limit")
                compliance['flags'][f"{joint}_30_exceeded"] = True

            # Arm >60° for >10% of workday
            if thresholds.get(60, 0) > self.action_levels['arm_60_exceed']:
                compliance['compliant'] = False
                compliance['violations'].append(f"{joint}: >60° exceeds 10% limit")
                compliance['flags'][f"{joint}_60_exceeded"] = True

        # Check trunk flexion (handle new structure)
        trunk_flexion = metrics.get('trunk_flexion', {})
        trunk_cumulative = trunk_flexion.get('cumulative', trunk_flexion)  # Backward compatible
        trunk_45 = trunk_cumulative.get(45, 0)
        
        if trunk_45 > self.action_levels['trunk_45_exceed']:
            compliance['compliant'] = False
            compliance['violations'].append(f"Trunk: >45° exceeds 12.5% limit")
            compliance['flags']['trunk_45_exceeded'] = True
        
        # Check neck inclination (handle new structure)
        neck_inclination = metrics.get('neck_inclination', {})
        neck_cumulative = neck_inclination.get('cumulative', neck_inclination)  # Backward compatible
        # No specific action level for neck, but log if extreme
        if neck_cumulative.get(45, 0) > 20:
            compliance['warnings'].append("Neck: >45° exceeds 20% (high exposure)")

        # Add warnings for approaching limits
        for joint, thresholds in arm_cumulative.items():
            if joint in ['cumulative', 'bins']:  # Skip metadata keys
                continue
            if 40 < thresholds.get(30, 0) <= 50:
                compliance['warnings'].append(f"{joint}: >30° approaching limit (40-50%)")
            if 8 < thresholds.get(60, 0) <= 10:
                compliance['warnings'].append(f"{joint}: >60° approaching limit (8-10%)")

        if 10 < trunk_45 <= 12.5:
            compliance['warnings'].append("Trunk: >45° approaching limit (10-12.5%)")

        return compliance

    def _classify_risk_zones(self,
                             metrics: Dict[str, Any],
                             action_levels: Dict[str, Any]) -> Dict[str, str]:
        """Classify body regions into risk zones (industry-specific)."""
        risk_zones = {}

        # Classify arms using segment angles (handle new structure)
        arm_elevation = metrics.get('arm_elevation', {})
        arm_cumulative = arm_elevation.get('cumulative', arm_elevation)  # Backward compatible
        
        for joint, thresholds in arm_cumulative.items():
            if joint in ['cumulative', 'bins']:  # Skip metadata keys
                continue
            # Critical: >60° for >10% of time
            if thresholds.get(60, 0) > 10:
                risk_zones[joint] = 'red'  # Critical
            # Warning: >30° for >50% of time
            elif thresholds.get(30, 0) > 50:
                risk_zones[joint] = 'orange'  # Warning
            # Caution: >30° for >40% of time
            elif thresholds.get(30, 0) > 40:
                risk_zones[joint] = 'yellow'  # Caution
            else:
                risk_zones[joint] = 'green'  # Acceptable

        # Classify trunk using segment angle (handle new structure)
        trunk_flexion = metrics.get('trunk_flexion', {})
        trunk_cumulative = trunk_flexion.get('cumulative', trunk_flexion)  # Backward compatible
        trunk_45 = trunk_cumulative.get(45, 0)
        
        if trunk_45 > 12.5:
            risk_zones['trunk_inclination_angle'] = 'red'
        elif trunk_45 > 10:
            risk_zones['trunk_inclination_angle'] = 'orange'
        elif trunk_45 > 8:
            risk_zones['trunk_inclination_angle'] = 'yellow'
        else:
            risk_zones['trunk_inclination_angle'] = 'green'

        return risk_zones

    def _generate_recommendations(self,
                                  metrics: Dict[str, Any],
                                  action_levels: Dict[str, Any],
                                  risk_zones: Dict[str, str]) -> List[str]:
        """Generate practical industry-focused recommendations."""
        recommendations = []

        # Critical violations first
        if not action_levels.get('compliant', True):
            recommendations.append(
                "⚠️ CRITICAL: Action level violations detected. Immediate workplace assessment required."
            )

        # Zone-specific recommendations
        for joint, zone in risk_zones.items():
            if zone == 'red':
                if 'arm' in joint or 'shoulder' in joint or 'elbow' in joint:
                    recommendations.append(
                        f"🔴 {joint}: CRITICAL - Redesign workstation to lower arm positions. "
                        "Consider adjustable work surfaces and tool positioning."
                    )
                elif 'trunk' in joint or 'inclination' in joint:
                    recommendations.append(
                        "🔴 Trunk: CRITICAL - Implement lift assists and review work methods. "
                        "Reduce forward bending through task redesign."
                    )

            elif zone == 'orange':
                if 'arm' in joint or 'shoulder' in joint or 'elbow' in joint:
                    recommendations.append(
                        f"🟠 {joint}: WARNING - Implement task rotation and provide arm supports. "
                        "Monitor exposure and plan ergonomic improvements."
                    )
                elif 'trunk' in joint or 'inclination' in joint:
                    recommendations.append(
                        "🟠 Trunk: WARNING - Review work height and provide adjustable equipment. "
                        "Consider task rotation to reduce exposure."
                    )

            elif zone == 'yellow':
                recommendations.append(
                    f"🟡 {joint}: CAUTION - Monitor exposure levels and raise worker awareness. "
                    "Consider preventive measures."
                )

        # Velocity-based recommendations
        velocity_cats = metrics.get('velocity_categories', {})
        for joint, cats in velocity_cats.items():
            if cats.get('high', 0) > 20:
                recommendations.append(
                    f"⚡ {joint}: High-speed movements detected ({cats['high']:.1f}%). "
                    "Review work pace and consider automation for repetitive tasks."
                )

        # Recovery recommendations
        recovery = metrics.get('recovery', {})
        for joint, rec_data in recovery.items():
            if rec_data.get('frequency_per_minute', 0) < 1:
                joint_name = joint.replace('_', ' ').title()
                recommendations.append(
                    f"⏸️ {joint_name}: Insufficient recovery periods. "
                    "Implement micro-breaks every 20-30 minutes."
                )

        # General recommendations
        recommendations.extend([
            "📋 Conduct regular workplace assessments using this tool",
            "👥 Provide ergonomic training to workers and supervisors",
            "🔄 Implement job rotation to vary physical demands",
            "📊 Monitor trends over time to evaluate interventions"
        ])

        return recommendations[:10]  # Limit to top 10

    def _prepare_exports(self, metrics: Dict[str, Any]) -> Dict[str, List[Dict]]:
        """Prepare data for export and reporting."""
        exports = {}

        # Export arm elevation (handle new structure)
        if 'arm_elevation' in metrics:
            arm_data = []
            arm_elevation = metrics['arm_elevation']
            arm_cumulative = arm_elevation.get('cumulative', arm_elevation)  # Backward compatible
            
            for joint, thresholds in arm_cumulative.items():
                if joint in ['cumulative', 'bins']:  # Skip metadata keys
                    continue
                # Clean joint name for export
                joint_clean = joint.replace('_elevation', '').replace('_', ' ').title()
                row = {'joint': joint_clean}
                for thresh, value in thresholds.items():
                    row[f'time_above_{thresh}'] = value
                arm_data.append(row)
            exports['arm_elevation'] = arm_data
            
            # Export arm bins if available
            if 'bins' in arm_elevation:
                arm_bins_data = []
                for joint, bins in arm_elevation['bins'].items():
                    joint_clean = joint.replace('_elevation', '').replace('_', ' ').title()
                    row = {'joint': joint_clean}
                    row.update(bins)
                    arm_bins_data.append(row)
                exports['arm_elevation_bins'] = arm_bins_data

        # Export trunk flexion (handle new structure)
        if 'trunk_flexion' in metrics:
            trunk_flexion = metrics['trunk_flexion']
            trunk_cumulative = trunk_flexion.get('cumulative', trunk_flexion)  # Backward compatible
            
            trunk_data = {'joint': 'Trunk'}
            for thresh, value in trunk_cumulative.items():
                trunk_data[f'time_above_{thresh}'] = value
            exports['trunk_flexion'] = [trunk_data]
            
            # Export trunk bins if available
            if 'bins' in trunk_flexion:
                trunk_bins_data = {'joint': 'Trunk'}
                trunk_bins_data.update(trunk_flexion['bins'])
                exports['trunk_flexion_bins'] = [trunk_bins_data]

        # Export neck inclination (handle new structure)
        if 'neck_inclination' in metrics:
            neck_inclination = metrics['neck_inclination']
            neck_cumulative = neck_inclination.get('cumulative', neck_inclination)  # Backward compatible
            
            neck_data = {'joint': 'Neck'}
            for thresh, value in neck_cumulative.items():
                neck_data[f'time_above_{thresh}'] = value
            exports['neck_inclination'] = [neck_data]
            
            # Export neck bins if available
            if 'bins' in neck_inclination:
                neck_bins_data = {'joint': 'Neck'}
                neck_bins_data.update(neck_inclination['bins'])
                exports['neck_inclination_bins'] = [neck_bins_data]

        # Export velocity categories
        if 'velocity_categories' in metrics:
            vel_data = []
            for joint, categories in metrics['velocity_categories'].items():
                joint_clean = joint.replace('_elevation', '').replace('_', ' ').title()
                row = {'joint': joint_clean}
                row.update(categories)
                vel_data.append(row)
            exports['velocity_categories'] = vel_data

        # Export velocity percentiles
        if 'velocity_percentiles' in metrics:
            vel_perc_data = []
            for joint, percentiles in metrics['velocity_percentiles'].items():
                joint_clean = joint.replace('_elevation', '').replace('_', ' ').title()
                row = {'joint': joint_clean}
                row.update(percentiles)
                vel_perc_data.append(row)
            exports['velocity_percentiles'] = vel_perc_data

        # Export recovery metrics
        if 'recovery' in metrics:
            recovery_data = []
            for joint, recovery in metrics['recovery'].items():
                joint_clean = joint.replace('_elevation', '').replace('_inclination', '').replace('_', ' ').title()
                row = {'joint': joint_clean}
                row.update(recovery)
                recovery_data.append(row)
            exports['recovery'] = recovery_data

        return exports

    def _get_fps(self, angles_df: pd.DataFrame, metadata: Optional[Dict] = None) -> float:
        """Get frames per second."""
        if metadata and 'fps' in metadata:
            return metadata['fps']

        if 'timestamp' in angles_df.columns and len(angles_df) > 1:
            time_diff = angles_df['timestamp'].diff().median()
            if time_diff and time_diff > 0:
                return float(1.0 / time_diff)

        return 30.0

    def _log_results_summary(self, results: Dict[str, Any]) -> None:
        """Log summary of analysis results."""
        logger.info(f"\n{'=' * 60}")
        logger.info(f"🏭 Wergonomics Analysis Summary")
        logger.info(f"{'=' * 60}")

        # Compliance status
        action_levels = results.get('action_levels', {})
        if action_levels.get('compliant', True):
            logger.info("✅ All action levels within compliance")
        else:
            logger.warning(f"⚠️ {len(action_levels.get('violations', []))} action level violations")
            for violation in action_levels.get('violations', []):
                logger.warning(f"  • {violation}")

        # Risk zones
        risk_zones = results.get('risk_zones', {})
        red_zones = [j for j, z in risk_zones.items() if z == 'red']
        if red_zones:
            logger.warning(f"🔴 Critical risk zones: {', '.join(red_zones)}")

        logger.info(f"{'=' * 60}")

    def get_visualization_types(self) -> List[str]:
        """Get visualization types for Wergonomics."""
        return [
            'action_level_compliance',
            'risk_zone_heatmap',
            'arm_elevation_exposure',
            'trunk_flexion_exposure',
            'velocity_categories',
            'recovery_metrics'
        ]

    def get_report_sections(self) -> List[str]:
        """Get report sections for Wergonomics."""
        return [
            'executive_summary',
            'compliance_status',
            'risk_zones',
            'arm_elevation',
            'trunk_flexion',
            'velocity_metrics',
            'recovery_metrics',
            'recommendations'
        ]
