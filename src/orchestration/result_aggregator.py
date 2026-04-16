# src/orchestration/result_aggregator.py
"""
Result Aggregator
==================

Combines results from multiple frameworks into a unified structure
for reporting and analysis.
"""

from typing import Dict, List, Any, Optional
import pandas as pd
import numpy as np
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class ResultAggregator:
    """
    Aggregates results from multiple frameworks.

    This class combines results from different frameworks into a unified
    structure, handles conflicts, and provides summary statistics.
    """

    def __init__(self):
        """Initialize the result aggregator."""
        self.results = {}
        self.metadata = {}
        logger.debug("ResultAggregator initialized")

    def add_framework_result(self, framework_name: str, result: Dict[str, Any]) -> None:
        """
        Add results from a single framework.

        Args:
            framework_name: Name of the framework
            result: Framework results dictionary
        """
        self.results[framework_name] = result
        logger.debug(f"Added results from {framework_name}")

    def aggregate(self) -> Dict[str, Any]:
        """
        Aggregate all framework results into a single structure.

        Returns:
            Combined results dictionary
        """
        combined = {
            'timestamp': datetime.now().isoformat(),
            'frameworks': self.results,
            'summary': self._generate_summary(),
            'comparisons': self._generate_comparisons()
        }

        return combined

    def _generate_summary(self) -> Dict[str, Any]:
        """Generate summary statistics across frameworks."""
        summary = {
            'frameworks_used': list(self.results.keys()),
            'total_frameworks': len(self.results)
        }

        # Add framework-specific summaries
        for fw_name, fw_result in self.results.items():
            if fw_name == 'HIPE':
                summary['hipe'] = self._summarize_hipe(fw_result)
            elif fw_name == 'RULA':
                summary['rula'] = self._summarize_rula(fw_result)
            elif fw_name == 'REBA':
                summary['reba'] = self._summarize_reba(fw_result)
            elif fw_name == 'RAMP':
                summary['ramp'] = self._summarize_ramp(fw_result)

        return summary

    def _summarize_hipe(self, result: Dict) -> Dict[str, Any]:
        """Extract HIPE summary."""
        metrics = result.get('metrics', {})
        action_levels = result.get('action_levels', {})

        return {
            'arm_time_above_60': self._get_avg_arm_time(metrics, 60),
            'arm_time_above_90': self._get_avg_arm_time(metrics, 90),
            'trunk_time_above_45': metrics.get('trunk_flexion', {}).get(45, 0),
            'action_levels_exceeded': sum(1 for v in action_levels.values() if v),
            'has_warnings': any(action_levels.values())
        }

    def _summarize_rula(self, result: Dict) -> Dict[str, Any]:
        """Extract RULA summary."""
        metrics = result.get('metrics', {})
        return {
            'mean_score': metrics.get('mean_score', 0),
            'max_score': metrics.get('max_score', 0),
            'time_changes_needed': metrics.get('time_changes_needed', 0),
            'risk_level': 'high' if metrics.get('mean_score', 0) > 5 else 'medium' if metrics.get('mean_score',
                                                                                                  0) > 3 else 'low'
        }

    def _summarize_reba(self, result: Dict) -> Dict[str, Any]:
        """Extract REBA summary."""
        metrics = result.get('metrics', {})
        return {
            'mean_score': metrics.get('mean_score', 0),
            'max_score': metrics.get('max_score', 0),
            'action_level': self._get_reba_action_level(metrics.get('mean_score', 0))
        }

    def _summarize_ramp(self, result: Dict) -> Dict[str, Any]:
        """Extract RAMP summary."""
        metrics = result.get('metrics', {})
        time_by_risk = result.get('time_by_risk_level', {})

        return {
            'mean_score': metrics.get('mean_score', 0),
            'urgent_action_time': time_by_risk.get('urgent_action', 0),
            'primary_risk': self._get_primary_risk(time_by_risk)
        }

    def _get_avg_arm_time(self, metrics: Dict, threshold: int) -> float:
        """Get average arm time above threshold across all arm joints."""
        arm_data = metrics.get('arm_elevation', {})
        if not arm_data:
            return 0.0

        times = []
        for joint_data in arm_data.values():
            if threshold in joint_data:
                times.append(joint_data[threshold])

        return float(np.mean(times)) if times else 0.0

    def _get_reba_action_level(self, score: float) -> str:
        """Get REBA action level description."""
        if score <= 3:
            return "Negligible/Low"
        elif score <= 7:
            return "Medium"
        elif score <= 10:
            return "High"
        else:
            return "Very High"

    def _get_primary_risk(self, time_by_risk: Dict) -> str:
        """Get primary risk level based on time spent."""
        risk_levels = ['very_high_risk', 'high_risk', 'medium_risk', 'low_risk', 'acceptable']

        for level in risk_levels:
            if time_by_risk.get(level, 0) > 0.3:  # >30% time
                return level.replace('_', ' ').title()

        return 'Acceptable'

    def _generate_comparisons(self) -> Dict[str, Any]:
        """Generate cross-framework comparisons."""
        comparisons = {}

        # Compare if multiple frameworks available
        if len(self.results) >= 2:
            comparisons['frameworks_agree'] = self._check_agreement()
            comparisons['primary_concern'] = self._identify_primary_concern()

        return comparisons

    def _check_agreement(self) -> bool:
        """Check if frameworks agree on risk level."""
        risk_levels = []

        if 'RULA' in self.results:
            rula_score = self.results['RULA'].get('metrics', {}).get('mean_score', 0)
            risk_levels.append('high' if rula_score > 5 else 'medium' if rula_score > 3 else 'low')

        if 'REBA' in self.results:
            reba_score = self.results['REBA'].get('metrics', {}).get('mean_score', 0)
            risk_levels.append('high' if reba_score > 8 else 'medium' if reba_score > 4 else 'low')

        if 'RAMP' in self.results:
            ramp_score = self.results['RAMP'].get('metrics', {}).get('mean_score', 0)
            risk_levels.append('high' if ramp_score > 3.5 else 'medium' if ramp_score > 2.5 else 'low')

        # Check if all risk levels are the same
        return len(set(risk_levels)) == 1 if risk_levels else True

    def _identify_primary_concern(self) -> str:
        """Identify the primary ergonomic concern across frameworks."""
        concerns = []

        # HIPE concerns
        if 'HIPE' in self.results:
            hipe = self.results['HIPE']
            action_levels = hipe.get('action_levels', {})

            for flag, exceeded in action_levels.items():
                if exceeded:
                    if '60_exceeded' in flag:
                        concerns.append('High arm elevation')
                    elif 'trunk_45_exceeded' in flag:
                        concerns.append('Trunk flexion')

        # RULA concerns
        if 'RULA' in self.results:
            rula = self.results['RULA'].get('metrics', {})
            if rula.get('mean_score', 0) > 5:
                concerns.append('Upper limb posture')

        # REBA concerns
        if 'REBA' in self.results:
            reba = self.results['REBA'].get('metrics', {})
            if reba.get('mean_score', 0) > 8:
                concerns.append('Whole body posture')

        # RAMP concerns
        if 'RAMP' in self.results:
            ramp = self.results['RAMP']
            if ramp.get('time_by_risk_level', {}).get('urgent_action', 0) > 0.1:
                concerns.append('Manual handling')

        if not concerns:
            return 'No significant concerns'

        # Return most frequent concern
        from collections import Counter
        concern_counts = Counter(concerns)
        return concern_counts.most_common(1)[0][0]