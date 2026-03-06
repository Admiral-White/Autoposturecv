#!/usr/bin/env python
"""
Script 06: Visualize Ergonomic Results
Creates comprehensive visualizations from analysis results.
"""

import os
import sys
import argparse
import json
import logging
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.visualizer import ResultVisualizer
from src.utils import setup_logging, load_config

logger = setup_logging()


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Visualize ergonomic analysis results'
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
        help='CSV file with angle data (optional, for time series)'
    )

    parser.add_argument(
        '--output', '-o',
        type=str,
        default='./figures',
        help='Output directory for figures'
    )

    parser.add_argument(
        '--config', '-c',
        type=str,
        default='config/default.yaml',
        help='Configuration file'
    )

    parser.add_argument(
        '--plot-types',
        type=str,
        nargs='+',
        choices=['percentile', 'time_proportion', 'movement_speed',
                 'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                 'posture_classification', 'combined_summary', 'all'],
        default=['all'],
        help='Types of plots to generate'
    )

    parser.add_argument(
        '--joints',
        type=str,
        nargs='+',
        help='Specific joints to visualize (default: all)'
    )

    parser.add_argument(
        '--dpi',
        type=int,
        default=100,
        help='DPI for output images'
    )

    parser.add_argument(
        '--format',
        type=str,
        choices=['png', 'pdf', 'svg', 'jpg'],
        default='png',
        help='Output image format'
    )

    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Show interactive plots'
    )

    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output'
    )

    return parser.parse_args()


def load_results(filepath: str) -> Dict:
    """
    Load analysis results from JSON file.

    Args:
        filepath: Path to JSON file

    Returns:
        Results dictionary
    """
    logger.info(f"Loading results from {filepath}")

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Results file not found: {filepath}")

    with open(filepath, 'r') as f:
        results = json.load(f)

    logger.info(f"Loaded results for {results.get('metadata', {}).get('num_frames', 0)} frames")

    return results


def load_angle_data(filepath: Optional[str]) -> Optional[pd.DataFrame]:
    """
    Load angle data from CSV file.

    Args:
        filepath: Path to CSV file

    Returns:
        DataFrame with angle data or None
    """
    if not filepath:
        return None

    if not os.path.exists(filepath):
        logger.warning(f"Angle file not found: {filepath}")
        return None

    logger.info(f"Loading angle data from {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} frames with {len(df.columns)} columns")

    return df


def create_visualizations(visualizer: ResultVisualizer, results: Dict,
                          angles_df: Optional[pd.DataFrame], args):
    """
    Create visualizations based on arguments.

    Args:
        visualizer: ResultVisualizer instance
        results: Analysis results
        angles_df: Angle data DataFrame
        args: Command line arguments
    """
    plot_types = args.plot_types
    if 'all' in plot_types:
        plot_types = ['percentile', 'time_proportion', 'movement_speed',
                      'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                      'posture_classification', 'combined_summary']

    # Filter joints if specified
    joints = args.joints

    for plot_type in plot_types:
        try:
            logger.info(f"Generating {plot_type} plot...")

            if plot_type == 'percentile':
                visualizer.plot_percentile_analysis(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )

            elif plot_type == 'time_proportion':
                visualizer.plot_time_proportions(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )

            elif plot_type == 'movement_speed':
                visualizer.plot_movement_speeds(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )

            elif plot_type == 'risk_assessment':
                visualizer.plot_risk_assessment(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )

            elif plot_type == 'joint_timeseries':
                if angles_df is not None:
                    visualizer.plot_joint_timeseries(
                        angles_df, joints=joints,
                        save_path=args.output, show=args.interactive,
                        dpi=args.dpi, format=args.format
                    )
                else:
                    logger.warning("Cannot plot joint timeseries without angle data")

            elif plot_type == 'exposure_heatmap':
                visualizer.plot_exposure_heatmap(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )

            elif plot_type == 'posture_classification':
                visualizer.plot_posture_classification(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )

            elif plot_type == 'combined_summary':
                visualizer.create_summary_plots(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )

        except Exception as e:
            logger.error(f"Failed to generate {plot_type} plot: {e}")


def main():
    """Main execution function."""
    args = parse_arguments()

    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    try:
        # Load configuration
        config = load_config(args.config)

        # Load results
        results = load_results(args.results)

        # Load angle data (optional)
        angles_df = load_angle_data(args.angles)

        # Create output directory
        os.makedirs(args.output, exist_ok=True)

        # Initialize visualizer
        visualizer = ResultVisualizer(config)

        # Create visualizations
        create_visualizations(visualizer, results, angles_df, args)

        logger.info(f"All visualizations saved to {args.output}")

        if args.interactive:
            plt.show()

    except Exception as e:
        logger.error(f"Visualization failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()