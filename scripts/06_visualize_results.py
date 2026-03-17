#!/usr/bin/env python
"""
Script 06: Visualize Ergonomic Results
Creates comprehensive visualizations from analysis results.

Version: 1.1.0
Last Updated: 2026-03-07

CHANGES IN THIS VERSION:
- Added research metrics visualization options
- Added arm elevation exposure plots
- Added trunk flexion exposure plots
- Added velocity category distribution plots
- Added recovery metrics visualization
- Added action level flag plots
- Enhanced summary plots with research metrics
- Added research-specific plot types
- All original functionality preserved unchanged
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

# ======================================================================
# NEW: Import research constants
# ======================================================================
try:
    from src.constants import (
        ARM_ELEVATION_THRESHOLDS,
        TRUNK_FLEXION_THRESHOLDS,
        VELOCITY_LOW_MAX,
        VELOCITY_HIGH_MIN,
        VELOCITY_ACTION_MEDIAN,
        ACTION_LEVELS
    )

    RESEARCH_AVAILABLE = True
except ImportError:
    RESEARCH_AVAILABLE = False
    ARM_ELEVATION_THRESHOLDS = [30, 60, 90]
    TRUNK_FLEXION_THRESHOLDS = [30, 45, 60, 90]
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


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Visualize ergonomic analysis results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic visualization
  python scripts/06_visualize_results.py --results results.json --output figures/

  # With angle data for time series
  python scripts/06_visualize_results.py --results results.json --angles angles.csv --output figures/

  # NEW: Generate research-specific visualizations
  python scripts/06_visualize_results.py --results results.json --output figures/ --research-plots

  # NEW: Generate all research metrics plots
  python scripts/06_visualize_results.py --results results.json --plot-types research_metrics all

  # Generate specific plot types for specific joints
  python scripts/06_visualize_results.py --results results.json --angles angles.csv --plot-types percentile joint_timeseries --joints neck trunk

  # NEW: Generate action level flag visualization
  python scripts/06_visualize_results.py --results results.json --plot-types action_level_flags --highlight-exceedances

  # High-quality publication-ready figures
  python scripts/06_visualize_results.py --results results.json --dpi 300 --format pdf --plot-types all
        """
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

    # ======================================================================
    # NEW: Research plot options
    # ======================================================================
    parser.add_argument(
        '--research-plots',
        action='store_true',
        help='Generate research-specific visualizations'
    )

    parser.add_argument(
        '--highlight-exceedances',
        action='store_true',
        help='Highlight action level exceedances in plots'
    )

    parser.add_argument(
        '--include-action-levels',
        action='store_true',
        help='Include action level lines in plots'
    )

    parser.add_argument(
        '--plot-types',
        type=str,
        nargs='+',
        choices=['percentile', 'time_proportion', 'movement_speed',
                 'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                 'posture_classification', 'combined_summary',
                 # NEW: Research plot types
                 'arm_elevation', 'trunk_flexion', 'velocity_categories',
                 'recovery_metrics', 'action_level_flags', 'research_metrics',
                 'all'],
        default=['all'],
        help='Types of plots to generate (including research-specific)'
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


# ======================================================================
# NEW: Research-specific visualization functions
# ======================================================================

def check_research_methods(visualizer: ResultVisualizer) -> Dict[str, bool]:
    """
    Check which research visualization methods are available.

    Args:
        visualizer: ResultVisualizer instance

    Returns:
        Dictionary with method availability
    """
    methods = {
        'arm_elevation': hasattr(visualizer, 'plot_arm_elevation_exposure'),
        'trunk_flexion': hasattr(visualizer, 'plot_trunk_flexion_exposure'),
        'velocity_categories': hasattr(visualizer, 'plot_velocity_categories'),
        'recovery_metrics': hasattr(visualizer, 'plot_recovery_metrics'),
        'action_level_flags': hasattr(visualizer, 'plot_action_level_flags')
    }
    return methods


def create_research_visualizations(visualizer: ResultVisualizer, results: Dict,
                                   args) -> List[str]:
    """
    Create research-specific visualizations.

    Args:
        visualizer: ResultVisualizer instance
        results: Analysis results
        args: Command line arguments

    Returns:
        List of generated plot types
    """
    generated = []
    methods = check_research_methods(visualizer)

    # Determine which research plots to generate
    if args.research_plots or 'research_metrics' in args.plot_types:
        research_plots = ['arm_elevation', 'trunk_flexion', 'velocity_categories',
                          'recovery_metrics', 'action_level_flags']
    else:
        research_plots = [p for p in args.plot_types
                          if p in methods and p != 'research_metrics' and p != 'all']

    for plot_type in research_plots:
        try:
            logger.info(f"Generating research plot: {plot_type}")

            if plot_type == 'arm_elevation' and methods['arm_elevation']:
                visualizer.plot_arm_elevation_exposure(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )
                generated.append(plot_type)

            elif plot_type == 'trunk_flexion' and methods['trunk_flexion']:
                visualizer.plot_trunk_flexion_exposure(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )
                generated.append(plot_type)

            elif plot_type == 'velocity_categories' and methods['velocity_categories']:
                visualizer.plot_velocity_categories(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )
                generated.append(plot_type)

            elif plot_type == 'recovery_metrics' and methods['recovery_metrics']:
                visualizer.plot_recovery_metrics(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )
                generated.append(plot_type)

            elif plot_type == 'action_level_flags' and methods['action_level_flags']:
                visualizer.plot_action_level_flags(
                    results, save_path=args.output,
                    show=args.interactive, dpi=args.dpi,
                    format=args.format
                )
                generated.append(plot_type)

        except Exception as e:
            logger.error(f"Failed to generate {plot_type} plot: {e}")

    return generated


def enhance_standard_plots(visualizer: ResultVisualizer, results: Dict,
                           angles_df: Optional[pd.DataFrame], args):
    """
    Generate enhanced versions of standard plots with research metrics.

    Args:
        visualizer: ResultVisualizer instance
        results: Analysis results
        angles_df: Angle data DataFrame
        args: Command line arguments
    """
    # For standard plots, we'll use the enhanced versions that already
    # include research metrics (modified in visualizer.py)

    plot_types = args.plot_types
    if 'all' in plot_types:
        plot_types = ['percentile', 'time_proportion', 'movement_speed',
                      'risk_assessment', 'joint_timeseries', 'exposure_heatmap',
                      'posture_classification', 'combined_summary']

    # Filter joints if specified
    joints = args.joints

    for plot_type in plot_types:
        if plot_type in ['arm_elevation', 'trunk_flexion', 'velocity_categories',
                         'recovery_metrics', 'action_level_flags', 'research_metrics']:
            continue  # Skip research plots (handled separately)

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


def print_research_summary(results: Dict, args):
    """
    Print summary of research metrics to console.

    Args:
        results: Analysis results
        args: Command line arguments
    """
    if 'research_analysis' not in results:
        return

    research = results['research_analysis']

    print("\n" + "=" * 60)
    print("RESEARCH METRICS SUMMARY")
    print("=" * 60)

    # Action level flags
    if 'action_level_flags' in research:
        flags = research['action_level_flags']
        exceeded = [k for k, v in flags.items() if v]
        if exceeded:
            print("\n⚠️ ACTION LEVELS EXCEEDED:")
            for flag in exceeded:
                desc = flag.replace('_', ' ').title()
                if flag == 'arm_30_exceeded':
                    desc = f"Arm >30° (>{ACTION_LEVELS['arm_30_exceed']}%)"
                elif flag == 'arm_60_exceeded':
                    desc = f"Arm >60° (>{ACTION_LEVELS['arm_60_exceed']}%)"
                elif flag == 'arm_velocity_exceeded':
                    desc = f"Arm velocity (>{VELOCITY_ACTION_MEDIAN}°/s)"
                elif flag == 'trunk_45_exceeded':
                    desc = f"Trunk >45° (>{ACTION_LEVELS['trunk_45_exceed']}%)"
                print(f"  • {desc}")
        else:
            print("\n✓ All action levels within limits")

    # Arm elevation summary
    if 'arm_elevation' in research:
        print("\nArm Elevation (time above):")
        for joint, thresholds in research['arm_elevation'].items():
            print(f"  {joint}: >30°: {thresholds.get(30, 0):.1f}%, "
                  f">60°: {thresholds.get(60, 0):.1f}%")

    # Trunk flexion summary
    if 'trunk_flexion' in research:
        print("\nTrunk Flexion (time above):")
        for joint, thresholds in research['trunk_flexion'].items():
            print(f"  {joint}: >45°: {thresholds.get(45, 0):.1f}%")

    print("=" * 60)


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

        # Check for research methods
        methods = check_research_methods(visualizer)
        if args.research_plots or 'research_metrics' in args.plot_types:
            logger.info(f"Research visualization methods available: "
                        f"{sum(methods.values())}/{len(methods)}")

        # Generate research-specific visualizations
        research_generated = []
        if args.research_plots or any(p in args.plot_types for p in
                                      ['arm_elevation', 'trunk_flexion', 'velocity_categories',
                                       'recovery_metrics', 'action_level_flags', 'research_metrics']):
            research_generated = create_research_visualizations(visualizer, results, args)

        # Generate standard visualizations
        enhance_standard_plots(visualizer, results, angles_df, args)

        # Print research summary if requested
        if args.research_plots or args.verbose:
            print_research_summary(results, args)

        logger.info(f"All visualizations saved to {args.output}")

        # Summary of generated plots
        plot_count = len([p for p in args.plot_types if p != 'all'])
        if research_generated:
            logger.info(f"Generated {len(research_generated)} research-specific plots")

        if args.interactive:
            plt.show()

        # Final console output
        print("\n" + "=" * 60)
        print("VISUALIZATION COMPLETE")
        print("=" * 60)
        print(f"Output directory: {args.output}")
        if research_generated:
            print(f"Research plots generated: {', '.join(research_generated)}")
        print(f"Plot format: {args.format} @ {args.dpi} DPI")
        print("=" * 60)

    except Exception as e:
        logger.error(f"Visualization failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()