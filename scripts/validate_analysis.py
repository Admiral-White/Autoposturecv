#!/usr/bin/env python3
"""
Validation script for AutoPostureCV analysis results
"""

import argparse
import json
from typing import Dict

import pandas as pd
import numpy as np
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging

logger = setup_logging()


def validate_results(results_path: str, requirements: Dict = None) -> Dict:
    """Validate analysis results against requirements"""
    if not Path(results_path).exists():
        logger.error(f"Results file not found: {results_path}")
        return {'valid': False, 'error': 'File not found'}

    try:
        with open(results_path, 'r') as f:
            results = json.load(f)
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON: {str(e)}")
        return {'valid': False, 'error': f'Invalid JSON: {str(e)}'}

    validation_results = {
        'valid': True,
        'checks': [],
        'warnings': [],
        'errors': []
    }

    # Check required sections
    required_sections = ['metadata', 'rula_analysis', 'reba_analysis', 'posture_classification']
    for section in required_sections:
        if section not in results:
            validation_results['valid'] = False
            validation_results['errors'].append(f"Missing required section: {section}")
        else:
            validation_results['checks'].append(f"Section '{section}' present")

    # Check metadata
    if 'metadata' in results:
        metadata = results['metadata']
        required_metadata = ['video_file', 'task_type', 'total_frames', 'analysis_timestamp']
        for field in required_metadata:
            if field not in metadata:
                validation_results['warnings'].append(f"Missing metadata field: {field}")

    # Check RULA analysis
    if 'rula_analysis' in results:
        rula = results['rula_analysis']
        rula_checks = ['mean_score', 'max_score', 'time_changes_needed']
        for check in rula_checks:
            if check not in rula:
                validation_results['warnings'].append(f"RULA missing field: {check}")
            else:
                value = rula[check]
                if check == 'mean_score' and not (1 <= value <= 7):
                    validation_results['warnings'].append(f"RULA mean_score out of range: {value}")

    # Check REBA analysis
    if 'reba_analysis' in results:
        reba = results['reba_analysis']
        if 'mean_score' in reba and not (1 <= reba['mean_score'] <= 12):
            validation_results['warnings'].append(f"REBA mean_score out of range: {reba['mean_score']}")

    # Check percentile constraints
    if 'biomechanics' in results and 'percentiles' in results['biomechanics']:
        percentiles = results['biomechanics']['percentiles']
        key_angles = ['neck_angle', 'trunk_angle', 'upper_arms_angle']

        for angle in key_angles:
            percentile_key = f'{angle}_percentiles'
            if percentile_key in percentiles:
                p_data = percentiles[percentile_key]
                if 'p50' in p_data and 'p90' in p_data:
                    p50 = p_data['p50']
                    p90 = p_data['p90']

                    # Check that p90 >= p50
                    if p90 < p50:
                        validation_results['errors'].append(
                            f"Percentile error: {angle} p90 ({p90}) < p50 ({p50})"
                        )

                    # Check reasonable ranges
                    if p90 > 180:
                        validation_results['warnings'].append(
                            f"Unrealistic angle: {angle} p90 = {p90}°"
                        )

    # Check time proportions
    if 'biomechanics' in results and 'time_proportions' in results['biomechanics']:
        time_props = results['biomechanics']['time_proportions']

        for joint, data in time_props.items():
            if 'time_proportions' in data:
                total_percentage = 0
                for threshold, t_data in data['time_proportions'].items():
                    percentage = t_data.get('percentage', 0)
                    total_percentage += percentage

                    # Check percentage range
                    if not (0 <= percentage <= 100):
                        validation_results['errors'].append(
                            f"Invalid percentage: {joint} {threshold} = {percentage}%"
                        )

                # Total percentages can exceed 100% because thresholds are independent
                # But check for extreme values
                if total_percentage > 300:
                    validation_results['warnings'].append(
                        f"High total time percentages: {joint} = {total_percentage:.1f}%"
                    )

    # Check movement characteristics
    if 'biomechanics' in results and 'movement_characteristics' in results['biomechanics']:
        movement = results['biomechanics']['movement_characteristics']

        for joint, stats in movement.items():
            if 'p90_speed' in stats and 'p50_speed' in stats:
                p50 = stats['p50_speed']
                p90 = stats['p90_speed']

                if p90 < p50:
                    validation_results['warnings'].append(
                        f"Movement speed: {joint} p90 ({p90}) < p50 ({p50})"
                    )

                # Check for unrealistic speeds
                if p90 > 360:  # More than 1 revolution per second
                    validation_results['warnings'].append(
                        f"Unrealistic movement speed: {joint} p90 = {p90}°/s"
                    )

    # Summary
    validation_results['summary'] = {
        'total_checks': len(validation_results['checks']),
        'total_warnings': len(validation_results['warnings']),
        'total_errors': len(validation_results['errors']),
        'is_valid': validation_results['valid'] and len(validation_results['errors']) == 0
    }

    return validation_results


def main():
    parser = argparse.ArgumentParser(description='Validate AutoPostureCV analysis results')
    parser.add_argument('--input', type=str, required=True,
                        help='Input JSON file with analysis results')
    parser.add_argument('--output', type=str,
                        help='Output validation report (JSON)')
    parser.add_argument('--strict', action='store_true',
                        help='Treat warnings as errors')

    args = parser.parse_args()

    # Validate results
    validation = validate_results(args.input)

    # Print results
    print("\n" + "=" * 60)
    print("AUTOPOSTURECV VALIDATION REPORT")
    print("=" * 60)

    print(f"\nValidation Status: {'PASS' if validation['valid'] else 'FAIL'}")
    print(f"File: {args.input}")

    if validation['checks']:
        print(f"\nChecks ({len(validation['checks'])}):")
        for check in validation['checks']:
            print(f"  ✓ {check}")

    if validation['warnings']:
        print(f"\nWarnings ({len(validation['warnings'])}):")
        for warning in validation['warnings']:
            print(f"  ⚠ {warning}")

    if validation['errors']:
        print(f"\nErrors ({len(validation['errors'])}):")
        for error in validation['errors']:
            print(f"  ✗ {error}")

    # Check strict mode
    if args.strict and validation['warnings']:
        validation['valid'] = False
        print("\nStrict mode: Warnings treated as errors")

    print(f"\nSummary: {validation['summary']['total_checks']} checks, "
          f"{validation['summary']['total_warnings']} warnings, "
          f"{validation['summary']['total_errors']} errors")
    print(f"Overall: {'VALID' if validation['valid'] else 'INVALID'}")

    # Save validation report
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(validation, f, indent=2)
        print(f"\nValidation report saved to: {args.output}")

    # Exit code based on validation
    sys.exit(0 if validation['valid'] else 1)


if __name__ == "__main__":
    main()