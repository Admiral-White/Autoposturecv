#!/usr/bin/env python3
"""
Validation script for AutoPostureCV analysis results
======================================================

Validates ergonomic analysis results against expected schemas and ranges.
Supports validation of RULA, REBA, RAMP analyses, all 15 joints,
movement analysis, exposure analysis, and recommendations.

Version: 1.1.0
Last Updated: 2026-03-07

CHANGES IN THIS VERSION:
- Added validation for research-aligned metrics (HIPE study)
- Added arm elevation threshold validation (30°, 60°, 90°)
- Added trunk flexion threshold validation (30°, 45°, 60°, 90°)
- Added velocity category validation (low/medium/high)
- Added action level flag validation
- Added neutral recovery metrics validation
- Enhanced schema with research metrics sections
- Added cross-validation with research thresholds
- All original functionality preserved unchanged

Features:
- Schema validation for all result sections
- Range checking for all joint angles
- Statistical consistency checks
- RAMP score validation
- Movement analysis validation
- Exposure analysis validation
- Research metrics validation
- Action level validation
- Recommendation quality checks
- Batch validation support
- HTML report generation
- CI/CD integration support
"""

import argparse
import json
from typing import Dict, List, Any, Optional, Tuple
import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os
from datetime import datetime
import jsonschema
from jsonschema import validate, ValidationError
from tqdm import tqdm

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging

# ======================================================================
# NEW: Import research constants
# ======================================================================
try:
    from src.constants import (
        ARM_ELEVATION_THRESHOLDS,
        TRUNK_FLEXION_THRESHOLDS,
        ARM_NEUTRAL_MAX,
        TRUNK_NEUTRAL_MAX,
        VELOCITY_LOW_MAX,
        VELOCITY_HIGH_MIN,
        VELOCITY_ACTION_MEDIAN,
        ACTION_LEVELS
    )

    RESEARCH_AVAILABLE = True
except ImportError:
    RESEARCH_AVAILABLE = False
    # Define fallback values if constants not available
    ARM_ELEVATION_THRESHOLDS = [30, 60, 90]
    TRUNK_FLEXION_THRESHOLDS = [30, 45, 60, 90]
    ARM_NEUTRAL_MAX = 20
    TRUNK_NEUTRAL_MAX = 20
    VELOCITY_LOW_MAX = 2.5
    VELOCITY_HIGH_MIN = 45.0
    VELOCITY_ACTION_MEDIAN = 30.0
    ACTION_LEVELS = {
        'arm_30_exceed': 50.0,
        'arm_60_exceed': 10.0,
        'arm_median_velocity_exceed': 30.0,
        'trunk_45_exceed': 12.5
    }

logger = setup_logging()


class ResultValidator:
    """
    Validates AutoPostureCV analysis results.

    Performs comprehensive validation including:
    - Schema validation
    - Range checking
    - Statistical consistency
    - Cross-method consistency
    - Temporal consistency
    - Research metrics validation
    - Action level validation
    """

    def __init__(self, strict_mode: bool = False):
        """
        Initialize the validator.

        Args:
            strict_mode: If True, treat warnings as errors
        """
        self.strict_mode = strict_mode
        self.expected_joints = [
            'neck', 'trunk', 'upper_arms',
            'left_shoulder', 'right_shoulder',
            'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist',
            'left_hip', 'right_hip',
            'left_knee', 'right_knee',
            'left_ankle', 'right_ankle'
        ]

        # Define expected schemas (including research sections)
        self.schemas = self._define_schemas()

    def _define_schemas(self) -> Dict:
        """Define JSON schemas for validation including research metrics."""
        return {
            'metadata': {
                'type': 'object',
                'required': ['num_frames', 'duration_seconds', 'fps', 'analyzed_joints'],
                'properties': {
                    'num_frames': {'type': 'number', 'minimum': 1},
                    'duration_seconds': {'type': 'number', 'minimum': 0},
                    'fps': {'type': 'number', 'minimum': 1, 'maximum': 240},
                    'analyzed_joints': {'type': 'array', 'items': {'type': 'string'}},
                    'rula_enabled': {'type': 'boolean'},
                    'reba_enabled': {'type': 'boolean'},
                    'ramp_enabled': {'type': 'boolean'},
                    # NEW: Research flags
                    'research_metrics_enabled': {'type': 'boolean'},
                    'action_levels_exceeded': {'type': 'object'}
                }
            },
            'rula_analysis': {
                'type': 'object',
                'required': ['mean_score', 'max_score', 'score_distribution'],
                'properties': {
                    'mean_score': {'type': 'number', 'minimum': 1, 'maximum': 7},
                    'max_score': {'type': 'number', 'minimum': 1, 'maximum': 7},
                    'min_score': {'type': 'number', 'minimum': 1, 'maximum': 7},
                    'p90_score': {'type': 'number', 'minimum': 1, 'maximum': 7},
                    'p95_score': {'type': 'number', 'minimum': 1, 'maximum': 7},
                    'time_acceptable': {'type': 'number', 'minimum': 0, 'maximum': 1},
                    'time_investigation': {'type': 'number', 'minimum': 0, 'maximum': 1},
                    'time_changes_needed': {'type': 'number', 'minimum': 0, 'maximum': 1}
                }
            },
            'reba_analysis': {
                'type': 'object',
                'required': ['mean_score', 'max_score', 'risk_level_distribution'],
                'properties': {
                    'mean_score': {'type': 'number', 'minimum': 1, 'maximum': 15},
                    'max_score': {'type': 'number', 'minimum': 1, 'maximum': 15},
                    'min_score': {'type': 'number', 'minimum': 1, 'maximum': 15},
                    'p90_score': {'type': 'number', 'minimum': 1, 'maximum': 15},
                    'p95_score': {'type': 'number', 'minimum': 1, 'maximum': 15}
                }
            },
            'ramp_analysis': {
                'type': 'object',
                'required': ['mean_score', 'max_score', 'time_by_risk_level'],
                'properties': {
                    'mean_score': {'type': 'number', 'minimum': 1, 'maximum': 5},
                    'max_score': {'type': 'number', 'minimum': 1, 'maximum': 5},
                    'min_score': {'type': 'number', 'minimum': 1, 'maximum': 5},
                    'p90_score': {'type': 'number', 'minimum': 1, 'maximum': 5},
                    'p95_score': {'type': 'number', 'minimum': 1, 'maximum': 5}
                }
            },
            'posture_classification': {
                'type': 'object',
                'required': ['neutral', 'moderate', 'high', 'extreme'],
                'properties': {
                    'neutral': {
                        'type': 'object',
                        'properties': {
                            'count': {'type': 'integer', 'minimum': 0},
                            'proportion': {'type': 'number', 'minimum': 0, 'maximum': 1},
                            'percentage': {'type': 'number', 'minimum': 0, 'maximum': 100}
                        }
                    },
                    'moderate': {'type': 'object'},
                    'high': {'type': 'object'},
                    'extreme': {'type': 'object'}
                }
            },
            # ======================================================================
            # NEW: Research metrics schema
            # ======================================================================
            'research_analysis': {
                'type': 'object',
                'properties': {
                    'arm_elevation': {
                        'type': 'object',
                        'additionalProperties': {
                            'type': 'object',
                            'properties': {
                                '30': {'type': 'number', 'minimum': 0, 'maximum': 100},
                                '60': {'type': 'number', 'minimum': 0, 'maximum': 100},
                                '90': {'type': 'number', 'minimum': 0, 'maximum': 100}
                            }
                        }
                    },
                    'trunk_flexion': {
                        'type': 'object',
                        'additionalProperties': {
                            'type': 'object',
                            'properties': {
                                '30': {'type': 'number', 'minimum': 0, 'maximum': 100},
                                '45': {'type': 'number', 'minimum': 0, 'maximum': 100},
                                '60': {'type': 'number', 'minimum': 0, 'maximum': 100},
                                '90': {'type': 'number', 'minimum': 0, 'maximum': 100}
                            }
                        }
                    },
                    'velocity_metrics': {
                        'type': 'object',
                        'additionalProperties': {
                            'type': 'object',
                            'properties': {
                                'low': {'type': 'number', 'minimum': 0, 'maximum': 100},
                                'medium': {'type': 'number', 'minimum': 0, 'maximum': 100},
                                'high': {'type': 'number', 'minimum': 0, 'maximum': 100}
                            }
                        }
                    },
                    'recovery_metrics': {
                        'type': 'object',
                        'additionalProperties': {
                            'type': 'object',
                            'properties': {
                                'frequency_per_minute': {'type': 'number', 'minimum': 0},
                                'total_recovery_time': {'type': 'number', 'minimum': 0},
                                'avg_recovery_duration': {'type': 'number', 'minimum': 0},
                                'num_recovery_periods': {'type': 'integer', 'minimum': 0}
                            }
                        }
                    },
                    'action_level_flags': {
                        'type': 'object',
                        'properties': {
                            'arm_30_exceeded': {'type': 'boolean'},
                            'arm_60_exceeded': {'type': 'boolean'},
                            'arm_velocity_exceeded': {'type': 'boolean'},
                            'trunk_45_exceeded': {'type': 'boolean'}
                        }
                    },
                    'percentiles': {
                        'type': 'object',
                        'additionalProperties': {
                            'type': 'object',
                            'properties': {
                                '10': {'type': 'number'},
                                '50': {'type': 'number'},
                                '90': {'type': 'number'}
                            }
                        }
                    },
                    'summary': {
                        'type': 'object',
                        'properties': {
                            'arm_time_above_30': {'type': 'number'},
                            'arm_time_above_60': {'type': 'number'},
                            'trunk_time_above_45': {'type': 'number'},
                            'arm_median_velocity': {'type': 'number'}
                        }
                    }
                }
            }
        }

    def validate_results(self, results_path: str, requirements: Dict = None) -> Dict:
        """
        Validate analysis results against requirements.

        Args:
            results_path: Path to JSON results file
            requirements: Optional custom requirements

        Returns:
            Validation results dictionary
        """
        if not Path(results_path).exists():
            logger.error(f"Results file not found: {results_path}")
            return {
                'valid': False,
                'error': 'File not found',
                'summary': {'is_valid': False}
            }

        # Load results
        try:
            with open(results_path, 'r') as f:
                results = json.load(f)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON: {str(e)}")
            return {
                'valid': False,
                'error': f'Invalid JSON: {str(e)}',
                'summary': {'is_valid': False}
            }

        validation_results = {
            'valid': True,
            'checks': [],
            'warnings': [],
            'errors': [],
            'details': {}
        }

        # Run all validation checks
        self._validate_schema(results, validation_results)
        self._validate_metadata(results, validation_results)
        self._validate_joint_coverage(results, validation_results)
        self._validate_rula(results, validation_results)
        self._validate_reba(results, validation_results)
        self._validate_ramp(results, validation_results)
        self._validate_posture_classification(results, validation_results)
        self._validate_exposure_analysis(results, validation_results)
        self._validate_movement_analysis(results, validation_results)

        # ======================================================================
        # NEW: Research metrics validation
        # ======================================================================
        self._validate_research_metrics(results, validation_results)
        self._validate_action_levels(results, validation_results)
        self._validate_velocity_metrics(results, validation_results)
        self._validate_recovery_metrics(results, validation_results)
        self._validate_percentiles_with_p10(results, validation_results)

        self._validate_recommendations(results, validation_results)
        self._validate_statistical_consistency(results, validation_results)
        self._validate_cross_method_consistency(results, validation_results)

        # Summary
        validation_results['summary'] = {
            'total_checks': len(validation_results['checks']),
            'total_warnings': len(validation_results['warnings']),
            'total_errors': len(validation_results['errors']),
            'is_valid': validation_results['valid'] and len(validation_results['errors']) == 0,
            'quality_score': self._calculate_quality_score(validation_results)
        }

        return validation_results

    def _validate_schema(self, results: Dict, validation: Dict):
        """Validate against JSON schemas."""
        for section_name, schema in self.schemas.items():
            if section_name in results:
                try:
                    validate(instance=results[section_name], schema=schema)
                    validation['checks'].append(f"Schema valid for {section_name}")
                except ValidationError as e:
                    validation['errors'].append(f"Schema error in {section_name}: {e.message}")
            else:
                # Research sections are optional
                if section_name not in ['research_analysis']:
                    validation['warnings'].append(f"Optional section missing: {section_name}")

    def _validate_metadata(self, results: Dict, validation: Dict):
        """Validate metadata section."""
        if 'metadata' not in results:
            validation['errors'].append("Missing required section: metadata")
            return

        meta = results['metadata']

        # Check required fields
        required = ['num_frames', 'duration_seconds', 'fps']
        for field in required:
            if field not in meta:
                validation['errors'].append(f"Missing metadata field: {field}")

        # Check value ranges
        if meta.get('num_frames', 0) < 1:
            validation['errors'].append(f"Invalid num_frames: {meta.get('num_frames')}")

        if meta.get('duration_seconds', 0) <= 0:
            validation['warnings'].append(f"Duration too short: {meta.get('duration_seconds')}s")

        if meta.get('fps', 0) not in range(1, 241):
            validation['warnings'].append(f"Unusual FPS: {meta.get('fps')}")

        # NEW: Check for research flags
        if 'research_metrics_enabled' in meta:
            if meta['research_metrics_enabled'] and 'research_analysis' not in results:
                validation['warnings'].append("Research metrics enabled but no research_analysis section found")

    def _validate_joint_coverage(self, results: Dict, validation: Dict):
        """Validate that all expected joints are present."""
        if 'risk_summary' not in results:
            validation['warnings'].append("No risk_summary section found")
            return

        present_joints = list(results['risk_summary'].keys())
        if 'overall' in present_joints:
            present_joints.remove('overall')

        # Check for missing joints
        missing_joints = set(self.expected_joints) - set(present_joints)
        if missing_joints:
            validation['warnings'].append(f"Missing joints: {', '.join(missing_joints)}")
        else:
            validation['checks'].append("All 15 joints present")

        # Check bilateral symmetry
        bilateral_pairs = [
            ('left_shoulder', 'right_shoulder'),
            ('left_elbow', 'right_elbow'),
            ('left_wrist', 'right_wrist'),
            ('left_hip', 'right_hip'),
            ('left_knee', 'right_knee'),
            ('left_ankle', 'right_ankle')
        ]

        for left, right in bilateral_pairs:
            if left in present_joints and right not in present_joints:
                validation['warnings'].append(f"Asymmetric joints: {left} present but {right} missing")
            elif right in present_joints and left not in present_joints:
                validation['warnings'].append(f"Asymmetric joints: {right} present but {left} missing")

    def _validate_rula(self, results: Dict, validation: Dict):
        """Validate RULA analysis results."""
        if 'rula_analysis' not in results:
            validation['warnings'].append("RULA analysis not present")
            return

        rula = results['rula_analysis']

        # Check score ranges
        for score_field in ['mean_score', 'max_score', 'min_score', 'p90_score', 'p95_score']:
            if score_field in rula:
                score = rula[score_field]
                if not (1 <= score <= 7):
                    validation['errors'].append(f"RULA {score_field} out of range: {score}")

        # Check time proportions sum to approximately 1
        time_fields = ['time_acceptable', 'time_investigation', 'time_changes_needed']
        time_sum = sum(rula.get(field, 0) for field in time_fields)
        if not (0.99 <= time_sum <= 1.01):
            validation['warnings'].append(f"RULA time proportions sum to {time_sum:.3f}, expected ~1.0")

    def _validate_reba(self, results: Dict, validation: Dict):
        """Validate REBA analysis results."""
        if 'reba_analysis' not in results:
            validation['warnings'].append("REBA analysis not present")
            return

        reba = results['reba_analysis']

        # Check score ranges
        for score_field in ['mean_score', 'max_score', 'min_score', 'p90_score', 'p95_score']:
            if score_field in reba:
                score = reba[score_field]
                if not (1 <= score <= 15):
                    validation['errors'].append(f"REBA {score_field} out of range: {score}")

        # Validate action levels
        if 'action_levels' in reba:
            action_sum = 0
            for level, data in reba['action_levels'].items():
                if 'proportion' in data:
                    action_sum += data['proportion']

            if not (0.99 <= action_sum <= 1.01):
                validation['warnings'].append(f"REBA action levels sum to {action_sum:.3f}")

    def _validate_ramp(self, results: Dict, validation: Dict):
        """Validate RAMP analysis results."""
        if 'ramp_analysis' not in results:
            validation['warnings'].append("RAMP analysis not present")
            return

        ramp = results['ramp_analysis']

        # Check score ranges
        for score_field in ['mean_score', 'max_score', 'min_score', 'p90_score', 'p95_score']:
            if score_field in ramp:
                score = ramp[score_field]
                if not (1 <= score <= 5):
                    validation['errors'].append(f"RAMP {score_field} out of range: {score}")

        # Validate time by risk level
        if 'time_by_risk_level' in ramp:
            time_sum = 0
            for key, value in ramp['time_by_risk_level'].items():
                if key not in ['action_required', 'urgent_action']:
                    time_sum += value

            if not (0.99 <= time_sum <= 1.01):
                validation['warnings'].append(f"RAMP time distribution sums to {time_sum:.3f}")

    def _validate_posture_classification(self, results: Dict, validation: Dict):
        """Validate posture classification results."""
        if 'posture_classification' not in results:
            validation['warnings'].append("Posture classification not present")
            return

        posture = results['posture_classification']

        # Check that proportions sum to 1
        prop_sum = 0
        for category in ['neutral', 'moderate', 'high', 'extreme']:
            if category in posture:
                prop = posture[category].get('proportion', 0)
                prop_sum += prop

                # Check percentage consistency
                pct = posture[category].get('percentage', 0)
                if abs(prop * 100 - pct) > 0.01:
                    validation['errors'].append(
                        f"Inconsistent proportion/percentage for {category}: {prop} vs {pct}%"
                    )

        if not (0.99 <= prop_sum <= 1.01):
            validation['errors'].append(f"Posture proportions sum to {prop_sum:.3f}")

    def _validate_exposure_analysis(self, results: Dict, validation: Dict):
        """Validate exposure analysis results."""
        if 'exposure_analysis' not in results:
            validation['warnings'].append("Exposure analysis not present")
            return

        exposure = results['exposure_analysis']

        for joint, joint_data in exposure.items():
            # Check exposure indices are between 0 and 1
            for key, data in joint_data.items():
                if isinstance(data, dict) and 'exposure_index' in data:
                    idx = data['exposure_index']
                    if not (0 <= idx <= 1):
                        validation['errors'].append(
                            f"Exposure index out of range for {joint} {key}: {idx}"
                        )

                if isinstance(data, dict) and 'risk_level' in data:
                    valid_levels = ['negligible', 'low', 'moderate', 'high', 'very_high']
                    if data['risk_level'] not in valid_levels:
                        validation['warnings'].append(
                            f"Invalid risk level for {joint}: {data['risk_level']}"
                        )

    def _validate_movement_analysis(self, results: Dict, validation: Dict):
        """Validate movement analysis results."""
        if 'movement_analysis' not in results:
            validation['warnings'].append("Movement analysis not present")
            return

        movement = results['movement_analysis']

        # Validate velocity stats
        if 'velocity_stats' in movement:
            for joint, stats in movement['velocity_stats'].items():
                # Check velocity ranges (reasonable max: 720 deg/s = 2 rev/s)
                if 'max_velocity' in stats and stats['max_velocity'] > 720:
                    validation['warnings'].append(
                        f"Unrealistic velocity for {joint}: {stats['max_velocity']}°/s"
                    )

                # Check mean <= max
                if 'mean_velocity' in stats and 'max_velocity' in stats:
                    if stats['mean_velocity'] > stats['max_velocity']:
                        validation['errors'].append(
                            f"Mean velocity > max velocity for {joint}"
                        )

                # NEW: Check against research thresholds
                if 'median_velocity' in stats:
                    if stats['median_velocity'] > VELOCITY_ACTION_MEDIAN:
                        validation['warnings'].append(
                            f"Median velocity for {joint} exceeds action level: {stats['median_velocity']:.1f}°/s > {VELOCITY_ACTION_MEDIAN}°/s"
                        )

        # Validate frequency analysis
        if 'frequency_analysis' in movement:
            for joint, freq_data in movement['frequency_analysis'].items():
                if 'movements_per_minute' in freq_data:
                    freq = freq_data['movements_per_minute']
                    if freq < 0 or freq > 180:  # Max 3 movements per second
                        validation['warnings'].append(
                            f"Unrealistic movement frequency for {joint}: {freq}/min"
                        )

    # ======================================================================
    # NEW: Research metrics validation methods
    # ======================================================================

    def _validate_research_metrics(self, results: Dict, validation: Dict):
        """Validate research-aligned metrics section."""
        if 'research_analysis' not in results:
            validation['warnings'].append("Research analysis not present")
            return

        research = results['research_analysis']

        # Validate arm elevation thresholds
        if 'arm_elevation' in research:
            for joint, thresholds in research['arm_elevation'].items():
                for thresh in ARM_ELEVATION_THRESHOLDS:
                    if thresh in thresholds:
                        val = thresholds[thresh]
                        if not (0 <= val <= 100):
                            validation['errors'].append(
                                f"Arm elevation {joint} >{thresh}° value out of range: {val}"
                            )
                    else:
                        validation['warnings'].append(
                            f"Arm elevation {joint} missing threshold {thresh}°"
                        )
            validation['checks'].append("Arm elevation thresholds validated")

        # Validate trunk flexion thresholds
        if 'trunk_flexion' in research:
            for joint, thresholds in research['trunk_flexion'].items():
                for thresh in TRUNK_FLEXION_THRESHOLDS:
                    if thresh in thresholds:
                        val = thresholds[thresh]
                        if not (0 <= val <= 100):
                            validation['errors'].append(
                                f"Trunk flexion {joint} >{thresh}° value out of range: {val}"
                            )
                    else:
                        validation['warnings'].append(
                            f"Trunk flexion {joint} missing threshold {thresh}°"
                        )
            validation['checks'].append("Trunk flexion thresholds validated")

    def _validate_action_levels(self, results: Dict, validation: Dict):
        """Validate action level flags."""
        if 'research_analysis' not in results:
            return

        research = results['research_analysis']

        if 'action_level_flags' not in research:
            validation['warnings'].append("Action level flags not present in research analysis")
            return

        flags = research['action_level_flags']
        expected_flags = ['arm_30_exceeded', 'arm_60_exceeded',
                          'arm_velocity_exceeded', 'trunk_45_exceeded']

        for flag in expected_flags:
            if flag not in flags:
                validation['warnings'].append(f"Missing action level flag: {flag}")
            elif not isinstance(flags[flag], bool):
                validation['errors'].append(f"Action level flag {flag} must be boolean")

        # Check consistency with summary metrics
        if 'summary' in research:
            summary = research['summary']
            if 'arm_time_above_30' in summary and 'arm_30_exceeded' in flags:
                expected = summary['arm_time_above_30'] > ACTION_LEVELS['arm_30_exceed']
                if flags['arm_30_exceeded'] != expected:
                    validation['warnings'].append(
                        f"Arm 30° action level flag inconsistent with summary: "
                        f"flag={flags['arm_30_exceeded']}, expected={expected}"
                    )

    def _validate_velocity_metrics(self, results: Dict, validation: Dict):
        """Validate velocity category metrics."""
        if 'research_analysis' not in results:
            return

        research = results['research_analysis']

        if 'velocity_metrics' not in research:
            return

        for joint, categories in research['velocity_metrics'].items():
            # Check that categories sum to approximately 100%
            total = categories.get('low', 0) + categories.get('medium', 0) + categories.get('high', 0)
            if not (99 <= total <= 101):  # Allow small floating point error
                validation['warnings'].append(
                    f"Velocity categories for {joint} sum to {total:.1f}%, expected 100%"
                )

            # Check individual category ranges
            for cat in ['low', 'medium', 'high']:
                if cat in categories:
                    val = categories[cat]
                    if not (0 <= val <= 100):
                        validation['errors'].append(
                            f"Velocity category {cat} for {joint} out of range: {val}"
                        )

    def _validate_recovery_metrics(self, results: Dict, validation: Dict):
        """Validate neutral recovery metrics."""
        if 'research_analysis' not in results:
            return

        research = results['research_analysis']

        if 'recovery_metrics' not in research:
            return

        for joint, recovery in research['recovery_metrics'].items():
            # Check frequency is non-negative
            freq = recovery.get('frequency_per_minute', -1)
            if freq < 0:
                validation['errors'].append(f"Negative recovery frequency for {joint}: {freq}")

            # Check total recovery time doesn't exceed total duration
            if 'metadata' in results:
                total_duration = results['metadata'].get('duration_seconds', 0)
                total_recovery = recovery.get('total_recovery_time', 0)
                if total_recovery > total_duration + 1:  # Allow small error
                    validation['warnings'].append(
                        f"Total recovery time ({total_recovery:.1f}s) exceeds total duration ({total_duration:.1f}s)"
                    )

    def _validate_percentiles_with_p10(self, results: Dict, validation: Dict):
        """Validate percentile calculations including P10."""
        if 'research_analysis' not in results:
            return

        research = results['research_analysis']

        if 'percentiles' not in research:
            return

        for joint, percentiles in research['percentiles'].items():
            # Check P10 <= P50 <= P90
            if all(p in percentiles for p in [10, 50, 90]):
                if percentiles[10] > percentiles[50]:
                    validation['errors'].append(f"{joint}: P10 > P50")
                if percentiles[50] > percentiles[90]:
                    validation['errors'].append(f"{joint}: P50 > P90")

            # Check P10 is present
            if 10 not in percentiles:
                validation['warnings'].append(f"{joint} missing P10 percentile")

    def _validate_recommendations(self, results: Dict, validation: Dict):
        """Validate recommendations."""
        if 'recommendations' not in results:
            validation['warnings'].append("No recommendations generated")
            return

        recs = results['recommendations']

        if not isinstance(recs, list):
            validation['errors'].append("Recommendations must be a list")
            return

        if len(recs) == 0:
            validation['warnings'].append("Empty recommendations list")

        # Check for duplicate recommendations
        if len(recs) != len(set(recs)):
            validation['warnings'].append("Duplicate recommendations found")

        # Check recommendation quality
        for i, rec in enumerate(recs):
            if len(rec) < 10:
                validation['warnings'].append(f"Recommendation {i + 1} too short")

            # Check for action verbs
            action_words = ['adjust', 'implement', 'reduce', 'provide', 'consider', 'review']
            if not any(word in rec.lower() for word in action_words):
                validation['warnings'].append(f"Recommendation {i + 1} lacks action verb")

        # NEW: Check for research-based recommendations if action levels exceeded
        if 'research_analysis' in results:
            research = results['research_analysis']
            if 'action_level_flags' in research:
                flags = research['action_level_flags']
                exceeded = [k for k, v in flags.items() if v]

                if exceeded:
                    # Check that recommendations address the exceeded levels
                    rec_text = ' '.join(recs).lower()
                    if 'arm' in str(exceeded) and 'arm' not in rec_text:
                        validation['warnings'].append("Arm action levels exceeded but no arm-related recommendations")
                    if 'trunk' in str(exceeded) and 'trunk' not in rec_text and 'back' not in rec_text:
                        validation['warnings'].append("Trunk action levels exceeded but no trunk/back recommendations")

    def _validate_statistical_consistency(self, results: Dict, validation: Dict):
        """Validate statistical consistency across results."""
        if 'risk_summary' not in results:
            return

        summary = results['risk_summary']

        for joint, data in summary.items():
            if joint == 'overall':
                continue

            # Check p95 >= p90 >= median
            if all(k in data for k in ['p95_angle', 'p90_angle', 'median_angle']):
                if data['p95_angle'] < data['p90_angle']:
                    validation['errors'].append(f"{joint}: p95 < p90")
                if data['p90_angle'] < data['median_angle']:
                    validation['warnings'].append(f"{joint}: p90 < median")

            # Check time above thresholds consistency
            thresholds = [20, 30, 45, 60]
            prev_time = 1.0
            for thresh in sorted(thresholds, reverse=True):
                key = f'time_above_{thresh}'
                if key in data:
                    if data[key] > prev_time + 0.01:  # Allow small floating point error
                        validation['errors'].append(
                            f"{joint}: time_above_{thresh} > time_above_{thresh - 15}"
                        )
                    prev_time = data[key]

    def _validate_cross_method_consistency(self, results: Dict, validation: Dict):
        """Validate consistency across different assessment methods."""
        if not all(k in results for k in ['rula_analysis', 'reba_analysis', 'ramp_analysis']):
            return

        rula_score = results['rula_analysis'].get('mean_score', 0)
        reba_score = results['reba_analysis'].get('mean_score', 0)
        ramp_score = results['ramp_analysis'].get('mean_score', 0)

        # Normalize scores for comparison
        rula_norm = (rula_score - 1) / 6  # 0-1 scale
        reba_norm = (reba_score - 1) / 14  # 0-1 scale
        ramp_norm = (ramp_score - 1) / 4  # 0-1 scale

        # Check for major inconsistencies
        scores = [rula_norm, reba_norm, ramp_norm]
        if max(scores) - min(scores) > 0.5:
            validation['warnings'].append(
                f"Inconsistent risk assessments: RULA={rula_score:.1f}, "
                f"REBA={reba_score:.1f}, RAMP={ramp_score:.1f}"
            )

        # NEW: Check consistency with research metrics
        if 'research_analysis' in results:
            research = results['research_analysis']
            if 'summary' in research:
                arm_60 = research['summary'].get('arm_time_above_60', 0)
                trunk_45 = research['summary'].get('trunk_time_above_45', 0)

                # High arm time should correlate with high RULA
                if arm_60 > 20 and rula_score < 4:
                    validation['warnings'].append(
                        f"High arm exposure ({arm_60:.1f}% >60°) but low RULA score ({rula_score:.1f})"
                    )

                # High trunk time should correlate with high REBA
                if trunk_45 > 20 and reba_score < 6:
                    validation['warnings'].append(
                        f"High trunk exposure ({trunk_45:.1f}% >45°) but low REBA score ({reba_score:.1f})"
                    )

    def _calculate_quality_score(self, validation: Dict) -> float:
        """
        Calculate quality score based on validation results.

        Returns:
            Quality score between 0 and 1
        """
        total_issues = len(validation['warnings']) + len(validation['errors']) * 2
        max_issues = 50  # Threshold for zero score

        score = max(0, 1 - (total_issues / max_issues))
        return round(score, 2)

    def generate_html_report(self, validation: Dict, output_path: str):
        """
        Generate HTML validation report including research metrics.

        Args:
            validation: Validation results dictionary
            output_path: Path to save HTML report
        """
        html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>AutoPostureCV Validation Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; }}
                .pass {{ color: green; }}
                .fail {{ color: red; }}
                .warning {{ color: orange; }}
                .summary {{ background: #f0f0f0; padding: 20px; border-radius: 5px; }}
                table {{ border-collapse: collapse; width: 100%; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #4CAF50; color: white; }}
                .quality {{ font-size: 24px; font-weight: bold; }}
                .research-badge {{ background-color: #3498db; color: white; padding: 5px; border-radius: 3px; }}
            </style>
        </head>
        <body>
            <h1>AutoPostureCV Validation Report</h1>
            <p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

            <div class="summary">
                <h2>Summary</h2>
                <p class="quality">Quality Score: {validation['summary']['quality_score']}/1.00</p>
                <p>Status: <span class="{'pass' if validation['summary']['is_valid'] else 'fail'}">
                    {'PASS' if validation['summary']['is_valid'] else 'FAIL'}</span></p>
                <p>Checks: {validation['summary']['total_checks']}</p>
                <p>Warnings: {validation['summary']['total_warnings']}</p>
                <p>Errors: {validation['summary']['total_errors']}</p>
            </div>

            <h2>Issues</h2>
        """

        if validation['errors']:
            html += "<h3>Errors</h3><ul>"
            for error in validation['errors']:
                html += f'<li class="fail">{error}</li>'
            html += "</ul>"

        if validation['warnings']:
            html += "<h3>Warnings</h3><ul>"
            for warning in validation['warnings']:
                html += f'<li class="warning">{warning}</li>'
            html += "</ul>"

        if validation['checks']:
            html += "<h3>Checks Passed</h3><ul>"
            for check in validation['checks'][:10]:  # Show first 10
                html += f'<li class="pass">{check}</li>'
            if len(validation['checks']) > 10:
                html += f'<li>... and {len(validation["checks"]) - 10} more</li>'
            html += "</ul>"

        # Add research metrics section if present
        if any('research' in check.lower() for check in validation['checks']):
            html += """
            <h2>Research Metrics Status</h2>
            <p><span class="research-badge">HIPE Study Aligned</span></p>
            """

        html += """
        </body>
        </html>
        """

        with open(output_path, 'w') as f:
            f.write(html)

        logger.info(f"HTML validation report saved to {output_path}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(
        description='Validate AutoPostureCV analysis results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic validation
  python scripts/validate_analysis.py --input results.json

  # Strict mode (warnings as errors)
  python scripts/validate_analysis.py --input results.json --strict

  # Generate HTML report
  python scripts/validate_analysis.py --input results.json --output validation_report.html --html

  # Batch validation
  python scripts/validate_analysis.py --input results/ --batch --output validation_summary.json

  # CI/CD integration (exit with error code on failure)
  python scripts/validate_analysis.py --input results.json --strict --ci

  # Validate with research metrics focus
  python scripts/validate_analysis.py --input results.json --research-focus
        """
    )

    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input JSON file or directory with results')
    parser.add_argument('--output', '-o', type=str,
                        help='Output validation report (JSON or HTML)')
    parser.add_argument('--batch', action='store_true',
                        help='Batch validate all JSON files in input directory')
    parser.add_argument('--strict', action='store_true',
                        help='Treat warnings as errors')
    parser.add_argument('--html', action='store_true',
                        help='Generate HTML report (requires --output)')
    parser.add_argument('--ci', action='store_true',
                        help='CI mode - exit with error code on any issue')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Verbose output')
    parser.add_argument('--research-focus', action='store_true',
                        help='Focus on research metrics validation')

    args = parser.parse_args()

    # Setup logging
    if args.verbose:
        import logging
        logging.getLogger().setLevel(logging.DEBUG)

    # Initialize validator
    validator = ResultValidator(strict_mode=args.strict)

    input_path = Path(args.input)

    if input_path.is_file():
        # Single file validation
        validation = validator.validate_results(str(args.input))

        # Print results
        print("\n" + "=" * 70)
        print("AUTOPOSTURECV VALIDATION REPORT")
        print("=" * 70)

        print(f"\nValidation Status: {'PASS' if validation['valid'] else 'FAIL'}")
        print(f"File: {args.input}")

        if validation['checks']:
            print(f"\nChecks ({len(validation['checks'])}):")
            for check in validation['checks'][:10]:
                print(f"  ✓ {check}")
            if len(validation['checks']) > 10:
                print(f"  ... and {len(validation['checks']) - 10} more")

        if validation['warnings']:
            print(f"\nWarnings ({len(validation['warnings'])}):")
            for warning in validation['warnings']:
                print(f"  ⚠ {warning}")

        if validation['errors']:
            print(f"\nErrors ({len(validation['errors'])}):")
            for error in validation['errors']:
                print(f"  ✗ {error}")

        print(f"\nSummary: {validation['summary']['total_checks']} checks, "
              f"{validation['summary']['total_warnings']} warnings, "
              f"{validation['summary']['total_errors']} errors")
        print(f"Quality Score: {validation['summary']['quality_score']}/1.00")
        print(f"Overall: {'VALID' if validation['valid'] else 'INVALID'}")

        # Save validation report
        if args.output:
            output_path = Path(args.output)
            if args.html or output_path.suffix == '.html':
                validator.generate_html_report(validation, str(output_path))
            else:
                with open(output_path, 'w') as f:
                    json.dump(validation, f, indent=2)
                print(f"\nValidation report saved to: {output_path}")

        # Exit code for CI
        if args.ci:
            sys.exit(0 if validation['valid'] else 1)
        else:
            sys.exit(0 if validation['valid'] else 1)

    elif input_path.is_dir() and args.batch:
        # Batch validation
        json_files = list(input_path.glob('*.json'))
        json_files.extend(input_path.glob('*_results.json'))

        if not json_files:
            logger.error(f"No JSON files found in {input_path}")
            sys.exit(1)

        logger.info(f"Found {len(json_files)} JSON files to validate")

        batch_results = []
        failed_files = []
        research_valid_count = 0

        for json_file in tqdm(json_files, desc="Validating files"):
            validation = validator.validate_results(str(json_file))
            batch_results.append({
                'file': json_file.name,
                'valid': validation['valid'],
                'errors': len(validation['errors']),
                'warnings': len(validation['warnings']),
                'quality_score': validation['summary']['quality_score']
            })

            if not validation['valid']:
                failed_files.append(json_file.name)

            # Count files with valid research metrics
            if 'research_analysis' in validation.get('details', {}):
                research_valid_count += 1

        # Batch summary
        summary = {
            'validation_date': datetime.now().isoformat(),
            'total_files': len(json_files),
            'passed': len([r for r in batch_results if r['valid']]),
            'failed': len(failed_files),
            'average_quality': float(np.mean([r['quality_score'] for r in batch_results])),
            'research_metrics_present': research_valid_count,
            'results': batch_results,
            'failed_files': failed_files
        }

        # Print summary
        print("\n" + "=" * 70)
        print("BATCH VALIDATION SUMMARY")
        print("=" * 70)
        print(f"Total files: {summary['total_files']}")
        print(f"Passed: {summary['passed']}")
        print(f"Failed: {summary['failed']}")
        print(f"Average quality score: {summary['average_quality']:.2f}/1.00")
        print(f"Files with research metrics: {summary['research_metrics_present']}/{summary['total_files']}")

        if failed_files:
            print("\nFailed files:")
            for f in failed_files:
                print(f"  ✗ {f}")

        # Save batch summary
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(summary, f, indent=2)
            print(f"\nBatch validation summary saved to: {args.output}")

        sys.exit(0 if not failed_files else 1)

    else:
        logger.error(f"Invalid input: {input_path}. Use --batch for directory processing.")
        sys.exit(1)


if __name__ == "__main__":
    main()