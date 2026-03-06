#!/usr/bin/env python
"""
Script 04: Analyze Ergonomics from Angle Data
Calculates RULA, REBA, and RAMP scores from joint angles.
"""

import os
import sys
import argparse
import json
import logging
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.ergonomics import ErgonomicAnalyzer
from src.utils import setup_logging, load_config
from src.reporter import PDFGenerator

logger = setup_logging()


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Analyze ergonomics from joint angle data'
    )

    parser.add_argument(
        '--input', '-i',
        type=str,
        required=True,
        help='Input CSV file with angle data'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='./results',
        help='Output directory for results'
    )

    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/default.yaml',
        help='Configuration file'
    )

    parser.add_argument(
        '--video-name',
        type=str,
        help='Original video name (for report)'
    )

    parser.add_argument(
        '--generate-report',
        action='store_true',
        help='Generate PDF report'
    )

    parser.add_argument(
        '--save-detailed',
        action='store_true',
        help='Save detailed scores per frame'
    )

    parser.add_argument(
        '--rula-only',
        action='store_true',
        help='Run only RULA analysis'
    )

    parser.add_argument(
        '--reba-only',
        action='store_true',
        help='Run only REBA analysis'
    )

    parser.add_argument(
        '--ramp-only',
        action='store_true',
        help='Run only RAMP analysis'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output'
    )

    return parser.parse_args()


def load_angle_data(filepath: str) -> pd.DataFrame:
    """
    Load angle data from CSV file.

    Args:
        filepath: Path to CSV file

    Returns:
        DataFrame with angle data
    """
    logger.info(f"Loading angle data from {filepath}")

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Input file not found: {filepath}")

    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} frames with columns: {list(df.columns)}")

    return df


def configure_analyzer(config_path: str, args) -> ErgonomicAnalyzer:
    """
    Configure the ergonomic analyzer based on arguments.

    Args:
        config_path: Path to configuration file
        args: Command line arguments

    Returns:
        Configured ErgonomicAnalyzer
    """
    # Load base configuration
    config = load_config(config_path)

    # Override with command line arguments
    if 'analysis' not in config:
        config['analysis'] = {}

    if args.rula_only:
        config['analysis']['rula_enabled'] = True
        config['analysis']['reba_enabled'] = False
        config['analysis']['ramp_enabled'] = False
        logger.info("Running RULA-only analysis")
    elif args.reba_only:
        config['analysis']['rula_enabled'] = False
        config['analysis']['reba_enabled'] = True
        config['analysis']['ramp_enabled'] = False
        logger.info("Running REBA-only analysis")
    elif args.ramp_only:
        config['analysis']['rula_enabled'] = False
        config['analysis']['reba_enabled'] = False
        config['analysis']['ramp_enabled'] = True
        logger.info("Running RAMP-only analysis")

    if args.verbose:
        config['logging']['level'] = 'DEBUG'

    return ErgonomicAnalyzer(config)


def save_results(results: Dict, output_dir: str, base_name: str, args):
    """
    Save analysis results to files.

    Args:
        results: Analysis results dictionary
        output_dir: Output directory
        base_name: Base name for output files
        args: Command line arguments
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Save main results as JSON
    json_path = os.path.join(output_dir, f"{base_name}_ergonomics_results.json")

    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, pd.Timestamp):
            return obj.isoformat()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    with open(json_path, 'w') as f:
        json.dump(results, f, default=convert_to_serializable, indent=2)

    logger.info(f"Results saved to {json_path}")

    # Save summary as text file
    summary_path = os.path.join(output_dir, f"{base_name}_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("ERGONOMIC ANALYSIS SUMMARY\n")
        f.write("=" * 60 + "\n\n")

        # Metadata
        if 'metadata' in results:
            meta = results['metadata']
            f.write(f"Frames analyzed: {meta.get('num_frames', 0)}\n")
            f.write(f"Duration: {meta.get('duration_seconds', 0):.2f} seconds\n")
            f.write(f"Joints analyzed: {', '.join(meta.get('analyzed_joints', []))}\n\n")

        # Overall risk
        if 'overall_risk_score' in results:
            f.write(f"Overall Risk Score: {results['overall_risk_score']:.3f}\n\n")

        # RULA
        if 'rula_analysis' in results:
            rula = results['rula_analysis']
            f.write("RULA ANALYSIS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Mean Score: {rula.get('mean_score', 0):.2f}/7\n")
            f.write(f"Max Score: {rula.get('max_score', 0)}/7\n")
            f.write(f"Time Acceptable: {rula.get('time_acceptable', 0) * 100:.1f}%\n")
            f.write(f"Time Investigation: {rula.get('time_investigation', 0) * 100:.1f}%\n")
            f.write(f"Time Changes Needed: {rula.get('time_changes_needed', 0) * 100:.1f}%\n\n")

        # REBA
        if 'reba_analysis' in results:
            reba = results['reba_analysis']
            f.write("REBA ANALYSIS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Mean Score: {reba.get('mean_score', 0):.2f}/15\n")
            f.write(f"Max Score: {reba.get('max_score', 0)}/15\n\n")

        # RAMP
        if 'ramp_analysis' in results:
            ramp = results['ramp_analysis']
            f.write("RAMP ANALYSIS\n")
            f.write("-" * 40 + "\n")
            f.write(f"Mean Score: {ramp.get('mean_score', 0):.2f}/5\n")
            f.write(f"Max Score: {ramp.get('max_score', 0)}/5\n\n")

        # Top recommendations
        if 'recommendations' in results:
            f.write("TOP RECOMMENDATIONS\n")
            f.write("-" * 40 + "\n")
            for i, rec in enumerate(results['recommendations'][:5], 1):
                f.write(f"{i}. {rec}\n")

    logger.info(f"Summary saved to {summary_path}")

    # Save detailed scores if requested
    if args.save_detailed:
        detailed_path = os.path.join(output_dir, f"{base_name}_detailed_scores.csv")

        # Create DataFrame from detailed scores
        detailed_data = {}

        if 'rula_analysis' in results and 'detailed_scores' in results['rula_analysis']:
            rula_detailed = results['rula_analysis']['detailed_scores']
            detailed_data['rula_score'] = [d['total'] for d in rula_detailed]
            detailed_data['rula_table_a'] = [d['table_a'] for d in rula_detailed]
            detailed_data['rula_table_b'] = [d['table_b'] for d in rula_detailed]

        if 'reba_analysis' in results and 'detailed_scores' in results['reba_analysis']:
            reba_detailed = results['reba_analysis']['detailed_scores']
            detailed_data['reba_score'] = [d['total'] for d in reba_detailed]
            detailed_data['reba_group_a'] = [d['group_a'] for d in reba_detailed]
            detailed_data['reba_group_b'] = [d['group_b'] for d in reba_detailed]

        if 'ramp_analysis' in results and 'detailed_scores' in results['ramp_analysis']:
            ramp_detailed = results['ramp_analysis']['detailed_scores']
            detailed_data['ramp_score'] = [d['ramp_score'] for d in ramp_detailed]

        if detailed_data:
            detailed_df = pd.DataFrame(detailed_data)
            detailed_df.to_csv(detailed_path, index=False)
            logger.info(f"Detailed scores saved to {detailed_path}")


def generate_pdf_report(results: Dict, output_dir: str, base_name: str,
                        video_name: Optional[str], config: Dict):
    """
    Generate PDF report from results.

    Args:
        results: Analysis results
        output_dir: Output directory
        base_name: Base name for output file
        video_name: Original video name
        config: Configuration dictionary
    """
    try:
        pdf_gen = PDFGenerator(config)
        pdf_path = pdf_gen.generate_report(
            results=results,
            output_path=output_dir,
            video_name=video_name or base_name
        )
        logger.info(f"PDF report generated: {pdf_path}")
    except Exception as e:
        logger.error(f"Failed to generate PDF report: {e}")


def main():
    """Main execution function."""
    args = parse_arguments()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Load configuration
        config = load_config(args.config)

        # Load angle data
        df = load_angle_data(args.input)

        # Create output directory
        os.makedirs(args.output, exist_ok=True)

        # Get base name for output files
        base_name = os.path.splitext(os.path.basename(args.input))[0]

        # Configure and run analyzer
        analyzer = configure_analyzer(args.config, args)

        logger.info("Starting ergonomic analysis...")
        results = analyzer.analyze_angles_data(df)

        # Save results
        save_results(results, args.output, base_name, args)

        # Generate PDF report if requested
        if args.generate_report:
            generate_pdf_report(
                results, args.output, base_name,
                args.video_name, config
            )

        # Print quick summary to console
        print("\n" + "=" * 50)
        print("ANALYSIS COMPLETE")
        print("=" * 50)

        if 'overall_risk_score' in results:
            print(f"Overall Risk Score: {results['overall_risk_score']:.3f}")

        if 'rula_analysis' in results:
            print(f"RULA Mean Score: {results['rula_analysis'].get('mean_score', 0):.2f}/7")

        if 'reba_analysis' in results:
            print(f"REBA Mean Score: {results['reba_analysis'].get('mean_score', 0):.2f}/15")

        if 'ramp_analysis' in results:
            print(f"RAMP Mean Score: {results['ramp_analysis'].get('mean_score', 0):.2f}/5")

        print(f"\nResults saved to: {args.output}")
        print("=" * 50)

    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()