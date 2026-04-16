# src/frameworks/adapters/reba_adapter.py
"""
REBA Framework Adapter
=======================

Wraps the existing REBAAssessor class to provide a standardized
interface for the framework architecture.
"""

from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from datetime import datetime
import logging

from ..base import BaseFramework
from src.ergonomics import REBAAssessor
from src.constants import REBA_SCORING

logger = logging.getLogger(__name__)


class REBAFrameworkAdapter(BaseFramework):
    """
    Adapter for existing REBAAssessor.

    This class wraps the original REBAAssessor without modifying it,
    providing a standardized interface for the framework architecture.
    """

    def __init__(self):
        """Initialize the REBA adapter."""
        super().__init__()
        self._name = "REBA"
        self._version = "1.0.0"
        self._assessor = None

        # Define required angles for REBA
        self._required_angles = [
            'neck_angle',
            'trunk_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle',
            'left_elbow_angle',
            'right_elbow_angle',
            'left_wrist_angle',
            'right_wrist_angle',
            'left_knee_angle',
            'right_knee_angle'
        ]

        # REBA scoring tables (from constants)
        self.scoring = REBA_SCORING

        logger.debug("REBA Framework Adapter initialized")

    def _load_framework_config(self) -> None:
        """Load REBA-specific configuration."""
        reba_config = self._config.get('reba', {})

        self.coupling_score = reba_config.get('coupling', {}).get('default', 0)
        self.load_score = reba_config.get('load', {}).get('default', 0)
        self.activity_score = reba_config.get('activity', {}).get('default', 0)

        logger.debug(f"REBA configured: coupling={self.coupling_score}, "
                     f"load={self.load_score}, activity={self.activity_score}")

    def analyze(self,
                angles_df: pd.DataFrame,
                velocity_df: Optional[pd.DataFrame] = None,
                metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Run REBA analysis using existing REBAAssessor.

        Args:
            angles_df: DataFrame with angle time series
            velocity_df: Not used by REBA (included for interface consistency)
            metadata: Optional metadata

        Returns:
            Dictionary with REBA results
        """
        logger.info("📊 Running REBA analysis...")

        # Validate required angles
        is_valid, missing = self.validate_angles(angles_df)
        if not is_valid:
            error_msg = f"Missing required angles for REBA: {missing}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Initialize assessor with config
        self._assessor = REBAAssessor(self._config)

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

            # Calculate REBA score using existing method
            try:
                score = self._assessor.calculate_reba_score(
                    angles=angles_dict,
                    coupling_score=self.coupling_score,
                    load_score=self.load_score,
                    activity_score=self.activity_score
                )

                # Get detailed scores
                detailed = {
                    'group_a': self._assessor._calculate_group_a_score(angles_dict),
                    'group_b': self._assessor._calculate_group_b_score(angles_dict),
                    'total': score
                }

                scores.append(score)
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

            except Exception as e:
                logger.warning(f"Error calculating REBA for frame {idx}: {e}")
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
            'detailed_scores': detailed_scores,
            'risk_levels': risk_levels,
            'metadata': {
                'total_frames': len(angles_df),
                'valid_frames': len(valid_scores),
                'coupling_score': self.coupling_score,
                'load_score': self.load_score,
                'activity_score': self.activity_score
            }
        }

        # Calculate risk level distribution
        results['risk_distribution'] = self._calculate_risk_distribution(risk_levels)

        # Calculate action levels
        results['action_levels'] = self._calculate_action_levels(scores_array)

        logger.info(f"✅ REBA analysis complete. Mean score: {results['metrics']['mean_score']:.2f}")

        return results

    def _calculate_risk_distribution(self, risk_levels: List[str]) -> Dict[str, Dict]:
        """Calculate distribution of risk levels."""
        distribution = {}
        total = len(risk_levels)

        for level in ['negligible', 'low', 'medium', 'high', 'very_high', 'unknown']:
            count = risk_levels.count(level)
            proportion = count / total if total > 0 else 0
            distribution[level] = {
                'count': count,
                'proportion': float(proportion),
                'percentage': float(proportion * 100)
            }

        return distribution

    def _calculate_action_levels(self, scores: np.ndarray) -> Dict[str, Dict]:
        """Calculate REBA action levels."""
        valid_scores = scores[~np.isnan(scores)]

        action_levels = {
            'level_0': {'min': 1, 'max': 1, 'action': 'No action required'},
            'level_1': {'min': 2, 'max': 3, 'action': 'Change may be needed'},
            'level_2': {'min': 4, 'max': 7, 'action': 'Further investigation, change soon'},
            'level_3': {'min': 8, 'max': 10, 'action': 'Investigate and implement change'},
            'level_4': {'min': 11, 'max': 15, 'action': 'Implement change now'}
        }

        distribution = {}
        for level, info in action_levels.items():
            count = np.sum((valid_scores >= info['min']) & (valid_scores <= info['max']))
            proportion = count / len(valid_scores) if len(valid_scores) > 0 else 0
            distribution[level] = {
                'count': int(count),
                'proportion': float(proportion),
                'percentage': float(proportion * 100),
                'action': info['action']
            }

        return distribution

    def get_visualization_types(self) -> List[str]:
        """Get REBA-specific visualization types."""
        return [
            'reba_distribution',
            'reba_timeseries',
            'reba_action_levels'
        ]

    def get_report_sections(self) -> List[str]:
        """Get REBA report sections."""
        return [
            'reba_scores',
            'reba_risk_distribution',
            'reba_action_levels'
        ]