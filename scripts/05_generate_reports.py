#!/usr/bin/env python
"""
Script 05: Generate Reports from Analysis Results
Creates PDF reports and visualizations from ergonomic analysis.
"""

import os
import sys
import argparse
import logging
from typing import Dict

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.reporter import PDFGenerator
from src.ramp_integration import RAMPReporter
from src.visualizer import ResultVisualizer
from src.utils import setup_logging, load_config

logger = setup_logging()


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate reports from analysis results'
    )

    parser.add_argument(
        '--results', '-r',
        type=str,
        required=True,
        help='JSON file with analysis results'
    )

    parser.add_argument(
        '--angles', '-a',
        type=str,
        help='CSV file with angle data (optional)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='./reports',
        help='Output directory for reports'
    )

    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/default.yaml',
        help='Configuration file'
    )

    parser.add_argument(
        '--report-type',
        type=str,
        choices=['standard', 'ramp', 'both'],
        default='both',
        help='Type of report to generate'
    )

    parser.add_argument(
        '--generate-plots',
        action='store_true',
        help='Generate visualization plots'
    )

    parser.add_argument(
        '--plot-types',
        nargs='+',
        choices=['percentile', 'time_proportion', 'movement_speed',
                 'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                 'posture_classification', 'combined_summary', 'all'],
        default=['all'],
        help='Types of plots to generate'
    )

    return parser.parse_args()


def load_results(filepath: str) -> Dict:
    """Load analysis results from JSON file."""
    import json
    with open(filepath, 'r') as f:
        return json.load(f)


def load_angle_data(filepath: str):
    """Load angle data from CSV file."""
    if not filepath:
        return None
    import pandas as pd
    return pd.read_csv(filepath)


def main():
    """Main execution function."""
    args = parse_arguments()

    try:
        # Load configuration
        config = load_config(args.config)

        # Load results
        results = load_results(args.results)

        # Load angle data
        angles_df = load_angle_data(args.angles)

        # Create output directory
        os.makedirs(args.output, exist_ok=True)

        # Generate standard PDF report
        if args.report_type in ['standard', 'both']:
            logger.info("Generating standard PDF report...")
            pdf_gen = PDFGenerator(config)
            pdf_path = pdf_gen.generate_report(
                results=results,
                output_path=args.output,
                video_name=os.path.basename(args.results)
            )
            logger.info(f"Standard report saved to {pdf_path}")

        # Generate RAMP report
        if args.report_type in ['ramp', 'both']:
            logger.info("Generating RAMP stakeholder report...")
            ramp_reporter = RAMPReporter(config)
            ramp_path = ramp_reporter.generate_ramp_report(
                results=results,
                angles_df=angles_df,
                output_path=args.output
            )
            logger.info(f"RAMP report saved to {ramp_path}")

        # Generate visualizations
        if args.generate_plots:
            logger.info("Generating visualizations...")
            visualizer = ResultVisualizer(config)

            plot_types = args.plot_types
            if 'all' in plot_types:
                plot_types = ['percentile', 'time_proportion', 'movement_speed',
                              'risk_assessment', 'exposure_heatmap',
                              'posture_classification', 'combined_summary']

            for plot_type in plot_types:
                try:
                    if plot_type == 'percentile':
                        visualizer.plot_percentile_analysis(results, args.output)
                    elif plot_type == 'time_proportion':
                        visualizer.plot_time_proportions(results, args.output)
                    elif plot_type == 'movement_speed':
                        visualizer.plot_movement_speeds(results, args.output)
                    elif plot_type == 'risk_assessment':
                        visualizer.plot_risk_assessment(results, args.output)
                    elif plot_type == 'joint_timeseries' and angles_df is not None:
                        visualizer.plot_joint_timeseries(angles_df, save_path=args.output)
                    elif plot_type == 'exposure_heatmap':
                        visualizer.plot_exposure_heatmap(results, args.output)
                    elif plot_type == 'posture_classification':
                        visualizer.plot_posture_classification(results, args.output)
                    elif plot_type == 'combined_summary':
                        visualizer.create_summary_plots(results, args.output)
                except Exception as e:
                    logger.error(f"Failed to generate {plot_type} plot: {e}")

        logger.info("Report generation complete!")

    except Exception as e:
        logger.error(f"Report generation failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()