#!/usr/bin/env python3
"""
Ergonomics analysis script for AutoPostureCV with percentiles and time proportions
"""

import argparse
import json
import pandas as pd
from pathlib import Path
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ergonomics import ErgonomicAnalyzer
from src.utils import load_config, setup_logging, save_results


def main():
    parser = argparse.ArgumentParser(
        description='Perform ergonomic analysis with percentiles and time proportions'
    )
    parser.add_argument('--input', type=str, required=True,
                        help='Input CSV file with angle data')
    parser.add_argument('--output', type=str, required=True,
                        help='Output JSON file for analysis results')
    parser.add_argument('--config', type=str, default='config/default.yaml',
                        help='Configuration file path')
    parser.add_argument('--task', type=str, default='general',
                        help='Task type for analysis')
    parser.add_argument('--thresholds', type=str, default='config/thresholds.yaml',
                        help='Threshold configuration file')

    args = parser.parse_args()
    logger = setup_logging()

    # Load configurations
    config = load_config(args.config)
    thresholds = load_config(args.thresholds)
    config['thresholds'] = thresholds.get('thresholds', {})

    # Load angle data
    df = pd.read_csv(args.input)
    logger.info(f"Loaded angle data with {len(df)} frames for task: {args.task}")

    # Initialize analyzer
    analyzer = ErgonomicAnalyzer(config.get('analysis', {}))

    # Perform analysis
    results = analyzer.analyze_postures(df)

    # Add metadata
    results['metadata'] = {
        'task': args.task,
        'total_frames': len(df),
        'duration_seconds': len(df) / config.get('system', {}).get('fps', 30),
        'analysis_timestamp': pd.Timestamp.now().isoformat()
    }

    # Save results
    save_results(results, args.output, 'json')

    # Print key findings
    print("\n" + "=" * 60)
    print("ERGONOMIC ANALYSIS SUMMARY")
    print("=" * 60)

    if 'percentiles' in results:
        print("\nPERCENTILES (50th and 90th):")
        for joint, percentiles in results['percentiles'].items():
            if 'p50' in percentiles and 'p90' in percentiles:
                print(f"  {joint.replace('_', ' ').title():20s}: "
                      f"P50 = {percentiles['p50']:.1f}°, "
                      f"P90 = {percentiles['p90']:.1f}°")

    if 'time_proportions' in results:
        print("\nTIME PROPORTIONS (percentage of time > threshold):")
        for joint, thresholds_data in results['time_proportions'].items():
            print(f"\n  {joint.replace('_', ' ').title()}:")
            for threshold, data in thresholds_data.items():
                print(f"    {threshold}: {data['percentage']:.1f}%")

    if 'risk_assessment' in results:
        print("\nRISK ASSESSMENT:")
        if 'rula' in results['risk_assessment']:
            rula = results['risk_assessment']['rula']
            print(f"  RULA: Mean = {rula.get('mean_score', 0):.2f}, "
                  f"High Risk Time = {rula.get('time_high_risk', 0) * 100:.1f}%")

    print("\n" + "=" * 60)
    logger.info(f"Analysis completed. Results saved to {args.output}")


if __name__ == "__main__":
    main()