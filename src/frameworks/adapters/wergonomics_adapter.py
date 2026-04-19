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
        self._required_angles = [
            'left_elbow_angle',
            'right_elbow_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle',
            'trunk_angle'
        ]
        
        # Optional angles
        self._optional_angles = [
            'neck_angle',
            'left_knee_angle',
            'right_knee_angle'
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
        logger.info(f"\n{'='*60}")
        logger.info(f"🏭 Starting Wergonomics industry analysis...")
        logger.info(f"{'='*60}")
        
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
        
        # 3. Calculate velocity categories
        if velocity_df is not None and not velocity_df.empty:
            logger.info("📊 Calculating velocity categories...")
            results['metrics']['velocity_categories'] = self._calculate_velocity_categories(
                angles_df, velocity_df
            )
        else:
            logger.warning("⚠️ No velocity data - velocity analysis skipped")
            results['metrics']['velocity_categories'] = {}
        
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
    
    def _calculate_arm_elevation(self, angles_df: pd.DataFrame) -> Dict[str, Dict[int, float]]:
        """Calculate arm elevation exposure metrics."""
        arm_joints = [
            'left_elbow_angle',
            'right_elbow_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle'
        ]
        
        arm_elevation = {}
        
        for joint in arm_joints:
            if joint not in angles_df.columns:
                continue
            
            angles = angles_df[joint].dropna()
            if len(angles) == 0:
                continue
            
            total_frames = len(angles)
            thresholds = {}
            
            for thresh in self.arm_thresholds:
                frames_above = (angles > thresh).sum()
                percentage = (frames_above / total_frames) * 100.0
                thresholds[int(thresh)] = round(percentage, 2)
            
            arm_elevation[joint] = thresholds
        
        return arm_elevation
    
    def _calculate_trunk_flexion(self, angles_df: pd.DataFrame) -> Dict[int, float]:
        """Calculate trunk flexion exposure metrics."""
        if 'trunk_angle' not in angles_df.columns:
            return {}
        
        trunk_angles = angles_df['trunk_angle'].dropna()
        if len(trunk_angles) == 0:
            return {}
        
        total_frames = len(trunk_angles)
        trunk_flexion = {}
        
        for thresh in self.trunk_thresholds:
            frames_above = (trunk_angles > thresh).sum()
            percentage = (frames_above / total_frames) * 100.0
            trunk_flexion[int(thresh)] = round(percentage, 2)
        
        return trunk_flexion
    
    def _calculate_velocity_categories(self,
                                       angles_df: pd.DataFrame,
                                       velocity_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Categorize movement velocities."""
        arm_joints = [
            'left_elbow_angle',
            'right_elbow_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle'
        ]
        
        velocity_categories = {}
        
        for joint in arm_joints:
            if joint not in angles_df.columns:
                continue
            
            vel_col = f"{joint}_velocity"
            if vel_col not in velocity_df.columns:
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
        """Calculate neutral posture recovery metrics."""
        recovery_joints = [
            'left_elbow_angle',
            'right_elbow_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle',
            'trunk_angle'
        ]
        
        recovery_metrics = {}
        min_duration_frames = int(self.recovery_min_duration * fps)
        
        for joint in recovery_joints:
            if joint not in angles_df.columns:
                continue
            
            angles = angles_df[joint].dropna()
            if len(angles) == 0:
                continue
            
            neutral_max = self.trunk_neutral_max if 'trunk' in joint else self.arm_neutral_max
            is_neutral = (angles <= neutral_max).astype(int)
            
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
        """Calculate angle percentiles."""
        percentile_joints = [
            'left_elbow_angle',
            'right_elbow_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle',
            'trunk_angle',
            'neck_angle'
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
    
    def _check_action_level_compliance(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """Check compliance with action levels (industry focus)."""
        compliance = {
            'compliant': True,
            'violations': [],
            'warnings': [],
            'flags': {}
        }
        
        # Check arm elevation
        arm_elevation = metrics.get('arm_elevation', {})
        for joint, thresholds in arm_elevation.items():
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
        
        # Check trunk flexion
        trunk_flexion = metrics.get('trunk_flexion', {})
        trunk_45 = trunk_flexion.get(45, 0)
        if trunk_45 > self.action_levels['trunk_45_exceed']:
            compliance['compliant'] = False
            compliance['violations'].append(f"Trunk: >45° exceeds 12.5% limit")
            compliance['flags']['trunk_45_exceeded'] = True
        
        # Add warnings for approaching limits
        for joint, thresholds in arm_elevation.items():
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
        
        # Classify arms
        arm_elevation = metrics.get('arm_elevation', {})
        for joint, thresholds in arm_elevation.items():
            if thresholds.get(60, 0) > 10:
                risk_zones[joint] = 'red'  # Critical
            elif thresholds.get(30, 0) > 50:
                risk_zones[joint] = 'orange'  # Warning
            elif thresholds.get(30, 0) > 40:
                risk_zones[joint] = 'yellow'  # Caution
            else:
                risk_zones[joint] = 'green'  # Acceptable
        
        # Classify trunk
        trunk_flexion = metrics.get('trunk_flexion', {})
        trunk_45 = trunk_flexion.get(45, 0)
        if trunk_45 > 12.5:
            risk_zones['trunk'] = 'red'
        elif trunk_45 > 10:
            risk_zones['trunk'] = 'orange'
        elif trunk_45 > 8:
            risk_zones['trunk'] = 'yellow'
        else:
            risk_zones['trunk'] = 'green'
        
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
                elif 'trunk' in joint:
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
                elif 'trunk' in joint:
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
                recommendations.append(
                    f"⏸️ {joint}: Insufficient recovery periods. "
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
        
        # Export arm elevation
        if 'arm_elevation' in metrics:
            arm_data = []
            for joint, thresholds in metrics['arm_elevation'].items():
                row = {'joint': joint.replace('_angle', '')}
                for thresh, value in thresholds.items():
                    row[f'time_{thresh}'] = value
                arm_data.append(row)
            exports['arm_elevation'] = arm_data
        
        # Export trunk flexion
        if 'trunk_flexion' in metrics:
            exports['trunk_flexion'] = [{'joint': 'trunk', **metrics['trunk_flexion']}]
        
        # Export velocity categories
        if 'velocity_categories' in metrics:
            vel_data = []
            for joint, categories in metrics['velocity_categories'].items():
                row = {'joint': joint.replace('_angle', '')}
                row.update(categories)
                vel_data.append(row)
            exports['velocity_categories'] = vel_data
        
        # Export recovery metrics
        if 'recovery' in metrics:
            recovery_data = []
            for joint, recovery in metrics['recovery'].items():
                row = {'joint': joint.replace('_angle', '')}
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
