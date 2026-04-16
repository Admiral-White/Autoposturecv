# src/frameworks/adapters/ramp_adapter.py
"""
RAMP Framework Adapter
=======================

Wraps the existing RAMPAssessor class to provide a standardized
interface for the framework architecture.
"""

from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from datetime import datetime
import logging

from ..base import BaseFramework
from src.ergonomics import RAMPAssessor
from src.constants import RAMP_THRESHOLDS, RAMP_RISK_MATRIX

logger = logging.getLogger(__name__)


class RAMPFrameworkAdapter(BaseFramework):
    """
    Adapter for existing RAMPAssessor.

    This class wraps the original RAMPAssessor without modifying it,
    providing a standardized interface for the framework architecture.
    """

    def __init__(self):
        """Initialize the RAMP adapter."""
        super().__init__()
        self._name = "RAMP"
        self._version = "1.0.0"
        self._assessor = None

        # Define required angles for RAMP
        self._required_angles = [
            'neck_angle',
            'trunk_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle',
            'left_elbow_angle',
            'right_elbow_angle',
            'left_wrist_angle',
            'right_wrist_angle',
            'left_hip_angle',
            'right_hip_angle',
            'left_knee_angle',
            'right_knee_angle',
            'left_ankle_angle',
            'right_ankle_angle'
        ]

        # RAMP thresholds (from constants)
        self.thresholds = RAMP_THRESHOLDS
        self.risk_matrix = RAMP_RISK_MATRIX

        logger.debug("RAMP Framework Adapter initialized")

    def _load_framework_config(self) -> None:
        """Load RAMP-specific configuration."""
        ramp_config = self._config.get('ramp', {})

        self.enable_duration_modifier = ramp_config.get('enable_duration_modifier', True)
        self.enable_frequency_modifier = ramp_config.get('enable_frequency_modifier', True)

        logger.debug(f"RAMP configured: duration_modifier={self.enable_duration_modifier}, "
                     f"frequency_modifier={self.enable_frequency_modifier}")

    def analyze(self,
                angles_df: pd.DataFrame,
                velocity_df: Optional[pd.DataFrame] = None,
                metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Run RAMP analysis using existing RAMPAssessor.

        Args:
            angles_df: DataFrame with angle time series
            velocity_df: Optional velocity data for frequency analysis
            metadata: Optional metadata (fps, etc.)

        Returns:
            Dictionary with RAMP results
        """
        logger.info("📊 Running RAMP analysis...")

        # Validate required angles
        is_valid, missing = self.validate_angles(angles_df)
        if not is_valid:
            error_msg = f"Missing required angles for RAMP: {missing}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Initialize assessor with config
        self._assessor = RAMPAssessor(self._config)

        # Get FPS for calculations
        fps = metadata.get('fps', 30) if metadata else 30
        total_frames = len(angles_df)

        # Run analysis on each frame
        scores = []
        detailed_scores = []
        risk_levels = []

        for idx, row in angles_df.iterrows():
            # Convert row to angles dictionary
            angles_dict = {}
            for col in angles_df.columns:
                if col.endswith('_angle') and pd.notna(row[col]):
                    angles_dict[col] = float(row[col])

            # Calculate duration factor (percentage of time in this posture)
            duration_factor = 1.0 / total_frames

            # Calculate frequency if velocity data available
            frequency_factor = self._calculate_frequency_at_frame(
                angles_df, velocity_df, idx, fps
            ) if velocity_df is not None else 1.0

            # Calculate RAMP score using existing method
            try:
                ramp_result = self._assessor.calculate_ramp_score(
                    angles=angles_dict,
                    duration_factor=duration_factor,
                    frequency_factor=frequency_factor
                )

                scores.append(ramp_result['ramp_score'])
                detailed_scores.append(ramp_result)
                risk_levels.append(ramp_result['risk_level']['name'])

            except Exception as e:
                logger.warning(f"Error calculating RAMP for frame {idx}: {e}")
                scores.append(np.nan)
                detailed_scores.append({'error': str(e)})
                risk_levels.append('unknown')

        # Convert to numpy array for statistics
        scores_array = np.array(scores)
        valid_scores = scores_array[~np.isnan(scores_array)]

        # Compile results
        results = {
            'framework': self.name,
            'version': self.version,
            'timestamp': datetime.now().isoformat(),
            'metrics': {
                'scores': scores,
                'mean_score': float(np.mean(valid_scores)) if len(valid_scores) > 0 else 0,
                'median_score': float(np.median(valid_scores)) if len(valid_scores) > 0 else 0,
                'max_score': float(np.max(valid_scores)) if len(valid_scores) > 0 else 0,
                'min_score': float(np.min(valid_scores)) if len(valid_scores) > 0 else 0,
                'std_score': float(np.std(valid_scores)) if len(valid_scores) > 0 else 0,
                'p90_score': float(np.percentile(valid_scores, 90)) if len(valid_scores) > 0 else 0,
                'p95_score': float(np.percentile(valid_scores, 95)) if len(valid_scores) > 0 else 0
            },
            'detailed_scores': detailed_scores[:100],  # Limit for JSON size
            'risk_levels': risk_levels,
            'metadata': {
                'total_frames': len(angles_df),
                'valid_frames': len(valid_scores),
                'fps': fps,
                'duration_modifier_enabled': self.enable_duration_modifier,
                'frequency_modifier_enabled': self.enable_frequency_modifier
            }
        }

        # Calculate time by risk level
        results['time_by_risk_level'] = self._calculate_time_by_risk(scores_array)

        # Calculate score distribution
        results['score_distribution'] = self._calculate_score_distribution(scores_array)

        logger.info(f"✅ RAMP analysis complete. Mean score: {results['metrics']['mean_score']:.2f}")

        return results

    def _calculate_frequency_at_frame(self,
                                      angles_df: pd.DataFrame,
                                      velocity_df: pd.DataFrame,
                                      frame_idx: int,
                                      fps: float) -> float:
        """
        Calculate movement frequency around a specific frame.

        Args:
            angles_df: Angle data
            velocity_df: Velocity data
            frame_idx: Current frame index
            fps: Frames per second

        Returns:
            Frequency in movements per minute
        """
        # Look at window around frame (30 seconds worth)
        window_frames = int(30 * fps)
        start_idx = max(0, frame_idx - window_frames // 2)
        end_idx = min(len(angles_df), frame_idx + window_frames // 2)

        window_df = angles_df.iloc[start_idx:end_idx]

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

    def _calculate_time_by_risk(self, scores: np.ndarray) -> Dict[str, float]:
        """Calculate time spent in each risk category."""
        valid_scores = scores[~np.isnan(scores)]
        total = len(valid_scores)

        if total == 0:
            return {
                'acceptable': 0.0,
                'low_risk': 0.0,
                'medium_risk': 0.0,
                'high_risk': 0.0,
                'very_high_risk': 0.0,
                'action_required': 0.0,
                'urgent_action': 0.0
            }

        # Map scores to risk levels
        acceptable = np.sum(valid_scores == 1) / total
        low_risk = np.sum(valid_scores == 2) / total
        medium_risk = np.sum(valid_scores == 3) / total
        high_risk = np.sum(valid_scores == 4) / total
        very_high_risk = np.sum(valid_scores == 5) / total

        return {
            'acceptable': float(acceptable),
            'low_risk': float(low_risk),
            'medium_risk': float(medium_risk),
            'high_risk': float(high_risk),
            'very_high_risk': float(very_high_risk),
            'action_required': float(medium_risk + high_risk + very_high_risk),
            'urgent_action': float(high_risk + very_high_risk)
        }

    def _calculate_score_distribution(self, scores: np.ndarray) -> Dict[str, Dict]:
        """Calculate distribution of RAMP scores."""
        valid_scores = scores[~np.isnan(scores)]
        distribution = {}

        for score in range(1, 6):
            count = np.sum(valid_scores == score)
            proportion = count / len(valid_scores) if len(valid_scores) > 0 else 0
            level_key = f'level_{score}'
            distribution[level_key] = {
                'score': score,
                'count': int(count),
                'proportion': float(proportion),
                'percentage': float(proportion * 100),
                'name': self.risk_matrix.get(level_key, {}).get('name', f'Level {score}')
            }

        return distribution

    def get_visualization_types(self) -> List[str]:
        """Get RAMP-specific visualization types."""
        return [
            'ramp_distribution',
            'ramp_timeseries',
            'ramp_risk_categories'
        ]

    def get_report_sections(self) -> List[str]:
        """Get RAMP report sections."""
        return [
            'ramp_scores',
            'ramp_risk_distribution',
            'ramp_action_required'
        ]