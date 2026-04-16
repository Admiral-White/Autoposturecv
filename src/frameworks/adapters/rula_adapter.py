# src/frameworks/adapters/rula_adapter.py
"""
RULA Framework Adapter
=======================

Wraps the existing RULAAssessor class to provide a standardized
interface for the framework architecture. No changes to original code.
"""

from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
from datetime import datetime
import logging

from ..base import BaseFramework
from src.ergonomics import RULAAssessor
from src.constants import RULA_SCORING

logger = logging.getLogger(__name__)


class RULAFrameworkAdapter(BaseFramework):
    """
    Adapter for existing RULAAssessor.

    This class wraps the original RULAAssessor without modifying it,
    providing a standardized interface for the framework architecture.
    """

    def __init__(self):
        """Initialize the RULA adapter."""
        super().__init__()
        self._name = "RULA"
        self._version = "1.0.0"
        self._assessor = None

        # Define required angles for RULA
        self._required_angles = [
            'neck_angle',
            'trunk_angle',
            'left_shoulder_abduction_angle',
            'right_shoulder_abduction_angle',
            'left_elbow_angle',
            'right_elbow_angle',
            'left_wrist_angle',
            'right_wrist_angle'
        ]

        # RULA scoring tables (from constants)
        self.scoring = RULA_SCORING

        logger.debug("RULA Framework Adapter initialized")

    def _load_framework_config(self) -> None:
        """Load RULA-specific configuration."""
        rula_config = self._config.get('rula', {})

        # Load force/muscle use settings
        self.force_load_score = rula_config.get('force_load', {}).get('default', 0)
        self.muscle_use_score = rula_config.get('muscle_use', {}).get('default', 0)

        logger.debug(f"RULA configured with force_load={self.force_load_score}, "
                     f"muscle_use={self.muscle_use_score}")

    def analyze(self,
                angles_df: pd.DataFrame,
                velocity_df: Optional[pd.DataFrame] = None,
                metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Run RULA analysis using existing RULAAssessor.

        Args:
            angles_df: DataFrame with angle time series
            velocity_df: Not used by RULA (included for interface consistency)
            metadata: Optional metadata (fps, etc.)

        Returns:
            Dictionary with RULA results
        """
        logger.info("📊 Running RULA analysis...")

        # Validate required angles
        is_valid, missing = self.validate_angles(angles_df)
        if not is_valid:
            error_msg = f"Missing required angles for RULA: {missing}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        # Initialize assessor with config
        self._assessor = RULAAssessor(self._config)

        # Run analysis on each frame
        scores = []
        detailed_scores = []

        for idx, row in angles_df.iterrows():
            # Convert row to angles dictionary
            angles_dict = {}
            for col in angles_df.columns:
                if col.endswith('_angle') and pd.notna(row[col]):
                    angles_dict[col] = float(row[col])

            # Calculate RULA score using existing method
            try:
                score = self._assessor.calculate_rula_score(
                    angles=angles_dict,
                    force_score=self.force_load_score,
                    muscle_use_score=self.muscle_use_score
                )

                # Get detailed scores
                detailed = {
                    'table_a': self._assessor._calculate_table_a_score(angles_dict),
                    'table_b': self._assessor._calculate_table_b_score(angles_dict),
                    'total': score
                }

                scores.append(score)
                detailed_scores.append(detailed)

            except Exception as e:
                logger.warning(f"Error calculating RULA for frame {idx}: {e}")
                scores.append(np.nan)
                detailed_scores.append({'error': str(e)})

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
            'metadata': {
                'total_frames': len(angles_df),
                'valid_frames': len(valid_scores),
                'force_load_score': self.force_load_score,
                'muscle_use_score': self.muscle_use_score
            }
        }

        # Calculate time in risk categories
        results['metrics']['time_acceptable'] = float(np.sum(scores_array <= 3) / len(scores_array))
        results['metrics']['time_investigation'] = float(
            np.sum((scores_array > 3) & (scores_array <= 5)) / len(scores_array))
        results['metrics']['time_changes_needed'] = float(np.sum(scores_array > 5) / len(scores_array))

        # Score distribution
        results['metrics']['score_distribution'] = self._calculate_distribution(scores_array)

        logger.info(f"✅ RULA analysis complete. Mean score: {results['metrics']['mean_score']:.2f}")

        return results

    def _calculate_distribution(self, scores: np.ndarray) -> Dict[str, Dict]:
        """Calculate distribution of RULA scores."""
        distribution = {}
        valid_scores = scores[~np.isnan(scores)]

        for score in range(1, 8):
            count = np.sum(valid_scores == score)
            proportion = count / len(valid_scores) if len(valid_scores) > 0 else 0
            distribution[str(score)] = {
                'count': int(count),
                'proportion': float(proportion),
                'percentage': float(proportion * 100)
            }

        return distribution

    def get_visualization_types(self) -> List[str]:
        """Get RULA-specific visualization types."""
        return [
            'rula_distribution',
            'rula_timeseries',
            'rula_risk_categories'
        ]

    def get_report_sections(self) -> List[str]:
        """Get RULA report sections."""
        return [
            'rula_scores',
            'rula_distribution',
            'rula_risk_analysis'
        ]