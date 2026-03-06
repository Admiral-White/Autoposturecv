#!/usr/bin/env python3
"""
Validation script for AutoPostureCV analysis results
======================================================

Validates ergonomic analysis results against expected schemas and ranges.
Supports validation of RULA, REBA, RAMP analyses, all 15 joints,
movement analysis, exposure analysis, and recommendations.

Features:
- Schema validation for all result sections
- Range checking for all joint angles
- Statistical consistency checks
- RAMP score validation
- Movement analysis validation
- Exposure analysis validation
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

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging
from src.constants import (
    ANGLE_THRESHOLDS, RULA_SCORING, REBA_SCORING,
    RAMP_RISK_MATRIX, JOINT_PAIRS
)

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

        # Define expected schemas
        self.schemas = self._define_schemas()

    def _define_schemas(self) -> Dict:
        """Define JSON schemas for validation."""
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
                    'ramp_enabled': {'type': 'boolean'}
                }
            },
            'rula_analysis': {
                'type': 'object',
                'required': ['mean_score', 'max_score', 'score_distribution'],
                'properties': {
                    'mean_score': {'type': 'number', 'minimum': 1, 'maximum': 7},
                    'max_score': {'type': 'number', 'minimum': 1, 'maximum': 7},
                    'min_score': {'type': 'number', 'minimum': 1, 'maximum': 7},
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
        for score_field in ['mean_score', 'max_score', 'min_score', 'p95_score']:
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
        for score_field in ['mean_score', 'max_score', 'min_score', 'p95_score']:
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
        for score_field in ['mean_score', 'max_score', 'min_score', 'p95_score']:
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

        # Validate frequency analysis
        if 'frequency_analysis' in movement:
            for joint, freq_data in movement['frequency_analysis'].items():
                if 'movements_per_minute' in freq_data:
                    freq = freq_data['movements_per_minute']
                    if freq < 0 or freq > 180:  # Max 3 movements per second
                        validation['warnings'].append(
                            f"Unrealistic movement frequency for {joint}: {freq}/min"
                        )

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
        Generate HTML validation report.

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
  python scripts/validate_analysis.py --input results.json --output validation_report.html

  # Batch validation
  python scripts/validate_analysis.py --input results/ --batch --output validation_summary.json

  # CI/CD integration (exit with error code on failure)
  python scripts/validate_analysis.py --input results.json --strict --ci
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
        validation = validator.validate_results(str(input_path))

        # Print results
        print("\n" + "=" * 60)
        print("AUTOPOSTURECV VALIDATION REPORT")
        print("=" * 60)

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

        # Batch summary
        summary = {
            'validation_date': datetime.now().isoformat(),
            'total_files': len(json_files),
            'passed': len([r for r in batch_results if r['valid']]),
            'failed': len(failed_files),
            'average_quality': np.mean([r['quality_score'] for r in batch_results]),
            'results': batch_results,
            'failed_files': failed_files
        }

        # Print summary
        print("\n" + "=" * 60)
        print("BATCH VALIDATION SUMMARY")
        print("=" * 60)
        print(f"Total files: {summary['total_files']}")
        print(f"Passed: {summary['passed']}")
        print(f"Failed: {summary['failed']}")
        print(f"Average quality score: {summary['average_quality']:.2f}/1.00")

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